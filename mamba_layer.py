"""Uncertainty-interpolated omics-switch selective state-space layers."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


class UncertaintyInterpolatedSSM(nn.Module):
    """Interpolate target-omics and MISS dynamics using token reliability."""

    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        n_omics=3,
        interpolation_mode="full",
        omics_switch=True,
        boundary_gate=True,
    ):
        super().__init__()
        if interpolation_mode not in {
            "full", "bc_only", "delta_only", "none"
        }:
            raise ValueError(
                f"Unsupported interpolation mode: {interpolation_mode}"
            )
        self.interpolation_mode = interpolation_mode
        self.omics_switch = omics_switch
        self.use_boundary_gate = boundary_gate
        self.n_omics = n_omics
        self.miss_id = n_omics
        self.n_modes = n_omics + 1 if omics_switch else 2
        self.miss_parameter_mode = n_omics if omics_switch else 1
        self.d_inner = int(expand * d_model)
        self.d_state = d_state
        self.dt_rank = math.ceil(d_model / 16)
        projection_dim = self.dt_rank + 2 * d_state

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.activation = nn.SiLU()

        self.W_x_proj = nn.Parameter(
            torch.randn(self.n_modes, self.d_inner, projection_dim) * 0.02
        )
        self.W_dt_proj = nn.Parameter(
            torch.randn(self.n_modes, self.d_inner, self.dt_rank) * 0.02
        )
        self.b_dt_proj = nn.Parameter(
            torch.zeros(self.n_modes, self.d_inner)
        )

        dt_init_std = self.dt_rank ** -0.5
        for mode in range(self.n_modes):
            nn.init.uniform_(
                self.W_dt_proj[mode], -dt_init_std, dt_init_std
            )
            dt_init = torch.exp(
                torch.rand(self.d_inner)
                * (math.log(0.1) - math.log(0.001))
                + math.log(0.001)
            ).clamp(min=1e-4)
            inverse_dt = dt_init + torch.log(-torch.expm1(-dt_init))
            with torch.no_grad():
                self.b_dt_proj[mode].copy_(inverse_dt)

        state_base = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32),
            "n -> d n",
            d=self.d_inner,
        )
        self.A_log = nn.Parameter(torch.log(state_base))
        self.A_scale_log = nn.Parameter(
            torch.zeros(self.n_modes, self.d_inner)
        )
        self.D = nn.Parameter(torch.ones(self.n_modes, self.d_inner))

        self.miss_write_gate = nn.Parameter(torch.tensor(-5.0))
        self.miss_direct_gate = nn.Parameter(torch.tensor(-5.0))

        boundary_hidden = max(4, d_model // 16)
        self.boundary_gate = nn.Sequential(
            nn.Linear(d_model, boundary_hidden),
            nn.GELU(),
            nn.Linear(boundary_hidden, 1),
            nn.Sigmoid(),
        )

    def _project_mode(self, values, mode):
        projection = values @ self.W_x_proj[mode].to(values.dtype)
        dt_low_rank = projection[:, : self.dt_rank]
        state_start = self.dt_rank
        state_end = state_start + self.d_state
        B_value = projection[:, state_start:state_end]
        C_value = projection[:, state_end:]
        delta = (
            dt_low_rank @ self.W_dt_proj[mode].to(values.dtype).T
            + self.b_dt_proj[mode].to(values.dtype)
        )
        return delta, B_value, C_value

    def forward(self, hidden_states, target_omics_ids, reliability):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        reliability = reliability.float().clamp(0.0, 1.0)
        batch_size, sequence_length, _ = hidden_states.shape
        device = hidden_states.device

        projected = rearrange(
            self.in_proj.weight
            @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=sequence_length,
        )
        values, residual_gate = projected.chunk(2, dim=1)
        values = self.activation(
            self.conv1d(values)[:, :, :sequence_length]
        )
        flat_values = rearrange(values, "b d l -> (b l) d")
        flat_ids = target_omics_ids.reshape(-1)
        flat_reliability = reliability.reshape(-1, 1)

        delta_flat = torch.zeros(
            batch_size * sequence_length,
            self.d_inner,
            device=device,
            dtype=torch.float32,
        )
        B_flat = torch.zeros(
            batch_size * sequence_length,
            self.d_state,
            device=device,
            dtype=torch.float32,
        )
        C_flat = torch.zeros_like(B_flat)
        D_flat = torch.zeros(
            batch_size * sequence_length,
            self.d_inner,
            device=device,
            dtype=torch.float32,
        )

        miss_mode = self.miss_parameter_mode
        miss_write_scale = torch.sigmoid(self.miss_write_gate)
        miss_direct_scale = torch.sigmoid(self.miss_direct_gate)

        for omics_id in range(self.n_omics):
            token_mask = flat_ids == omics_id
            if not token_mask.any():
                continue

            token_values = flat_values[token_mask]
            token_reliability = flat_reliability[token_mask]
            parameter_mode = omics_id if self.omics_switch else 0
            if self.interpolation_mode == "none":
                token_reliability = torch.ones_like(token_reliability)

            delta_omics, B_omics, C_omics = self._project_mode(
                token_values, parameter_mode
            )
            delta_miss, B_miss, C_miss = self._project_mode(
                token_values, miss_mode
            )
            B_miss = B_miss * miss_write_scale

            omics_scale = torch.exp(
                self.A_scale_log[parameter_mode].float()
            )
            miss_scale = torch.exp(
                self.A_scale_log[miss_mode].float()
            )
            if self.interpolation_mode in {"full", "delta_only"}:
                effective_delta = (
                    token_reliability
                    * F.softplus(delta_omics.float())
                    * omics_scale
                    + (1.0 - token_reliability)
                    * F.softplus(delta_miss.float())
                    * miss_scale
                )
            else:
                effective_delta = (
                    F.softplus(delta_omics.float()) * omics_scale
                )

            if self.interpolation_mode in {"full", "bc_only"}:
                effective_B = (
                    token_reliability * B_omics.float()
                    + (1.0 - token_reliability) * B_miss.float()
                )
                effective_C = (
                    token_reliability * C_omics.float()
                    + (1.0 - token_reliability) * C_miss.float()
                )
            else:
                effective_B = B_omics.float()
                effective_C = C_omics.float()

            if self.interpolation_mode == "full":
                effective_D = (
                    token_reliability * self.D[parameter_mode].float()
                    + (1.0 - token_reliability)
                    * self.D[miss_mode].float()
                    * miss_direct_scale
                )
            else:
                effective_D = self.D[parameter_mode].float().expand(
                    token_values.shape[0], -1
                )

            delta_flat[token_mask] = effective_delta
            B_flat[token_mask] = effective_B
            C_flat[token_mask] = effective_C
            D_flat[token_mask] = effective_D

        delta = rearrange(
            delta_flat,
            "(b l) d -> b d l",
            b=batch_size,
            l=sequence_length,
        )
        B_scan = rearrange(
            B_flat,
            "(b l) n -> b n l",
            b=batch_size,
            l=sequence_length,
        ).contiguous()
        C_scan = rearrange(
            C_flat,
            "(b l) n -> b n l",
            b=batch_size,
            l=sequence_length,
        ).contiguous()
        D_token = rearrange(
            D_flat,
            "(b l) d -> b d l",
            b=batch_size,
            l=sequence_length,
        )

        state_matrix = -torch.exp(self.A_log.float())
        state_output = selective_scan_fn(
            values.float(),
            delta,
            state_matrix,
            B_scan,
            C_scan,
            D=None,
            z=None,
            delta_bias=None,
            delta_softplus=False,
        )
        output = (
            state_output + D_token * values.float()
        ) * F.silu(residual_gate.float())
        output = rearrange(output, "b d l -> b l d")
        output = self.out_proj(output)

        if not self.use_boundary_gate:
            return output.to(input_dtype)

        boundary_mask = torch.zeros_like(
            target_omics_ids, dtype=torch.bool
        )
        if sequence_length > 1:
            boundary_mask[:, 1:] = (
                target_omics_ids[:, 1:]
                != target_omics_ids[:, :-1]
            )
        boundary_weight = self.boundary_gate(output)
        boundary_weight = torch.where(
            boundary_mask.unsqueeze(-1),
            boundary_weight,
            torch.ones_like(boundary_weight),
        )
        return (output * boundary_weight).to(input_dtype)


class UncertaintyInterpolatedMambaBlock(nn.Module):
    """Residual Mamba block with uncertainty-interpolated SSM dynamics."""

    def __init__(
        self,
        d_model,
        d_state=16,
        n_omics=3,
        d_conv=4,
        expand=2,
        dropout=0.3,
        interpolation_mode="full",
        omics_switch=True,
        boundary_gate=True,
    ):
        super().__init__()
        self.n_omics = n_omics
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mode_bias = nn.Parameter(
            torch.zeros(n_omics + 1, d_model)
        )
        self.ssm = UncertaintyInterpolatedSSM(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            n_omics=n_omics,
            interpolation_mode=interpolation_mode,
            omics_switch=omics_switch,
            boundary_gate=boundary_gate,
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * expand),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expand, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, hidden_states, target_omics_ids, reliability):
        normalized = self.norm1(hidden_states)
        target_bias = self.mode_bias[target_omics_ids]
        miss_bias = self.mode_bias[self.n_omics].view(1, 1, -1)
        interpolated_bias = (
            reliability.unsqueeze(-1) * target_bias
            + (1.0 - reliability.unsqueeze(-1)) * miss_bias
        )
        state_update = self.ssm(
            normalized + interpolated_bias,
            target_omics_ids,
            reliability,
        )
        hidden_states = hidden_states + state_update
        return hidden_states + self.ffn(self.norm2(hidden_states))

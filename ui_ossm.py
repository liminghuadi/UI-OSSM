"""Uncertainty-Interpolated Omics-Switch State Space Model."""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .mamba_layer import UncertaintyInterpolatedMambaBlock
    from .backbone_layers import AlternativeSequenceBlock
except ImportError:
    from mamba_layer import UncertaintyInterpolatedMambaBlock
    from backbone_layers import AlternativeSequenceBlock


class ResidualMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, dropout):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dims[0])
        self.layers = nn.ModuleList()
        self.skip_projections = nn.ModuleList()
        for input_width, output_width in zip(
            hidden_dims[:-1], hidden_dims[1:]
        ):
            self.layers.append(
                nn.Sequential(
                    nn.LayerNorm(input_width),
                    nn.Linear(input_width, output_width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )
            self.skip_projections.append(
                nn.Linear(input_width, output_width)
                if input_width != output_width
                else nn.Identity()
            )
        self.output_norm = nn.LayerNorm(hidden_dims[-1])
        self.output_projection = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, inputs):
        hidden = F.gelu(self.input_projection(inputs))
        for layer, skip in zip(self.layers, self.skip_projections):
            hidden = skip(hidden) + layer(hidden)
        return self.output_projection(self.output_norm(hidden))


def build_classifier(input_dim, n_subtypes, architecture, dropout):
    if architecture == "res_mlp":
        return ResidualMLP(
            input_dim, [512, 256, 128], n_subtypes, dropout
        )
    if architecture == "light":
        return nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_subtypes),
        )
    if architecture == "linear":
        return nn.Linear(input_dim, n_subtypes)
    raise ValueError(f"Unsupported classifier architecture: {architecture}")


class DistributionDecoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        hidden_dim = max(16, d_model // 2)
        self.network = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.constant_(self.network[-1].bias[1], -2.0)

    def forward(self, hidden_states):
        parameters = self.network(hidden_states)
        mean = torch.sigmoid(parameters[..., :1])
        log_variance = parameters[..., 1:2].clamp(-6.0, 2.0)
        return mean, log_variance


class PointDecoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        hidden_dim = max(16, d_model // 2)
        self.network = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, hidden_states):
        return torch.sigmoid(self.network(hidden_states))


class GatedResidualClassificationFusion(nn.Module):
    def __init__(self, d_model, n_omics, n_subtypes, dropout):
        super().__init__()
        latent_dim = d_model * n_omics
        latent_hidden = max(64, d_model)
        gate_hidden = max(16, n_omics * 4)
        self.ssm_classifier = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_hidden, n_subtypes),
        )
        self.gate = nn.Sequential(
            nn.Linear(n_omics * 2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, n_subtypes),
        )
        nn.init.constant_(self.gate[-1].bias, -2.0)

    def forward(
        self,
        raw_logits,
        pooled_ssm,
        availability,
        reliability_summary,
    ):
        ssm_logits = self.ssm_classifier(pooled_ssm)
        condition = torch.cat(
            [availability.float(), reliability_summary], dim=1
        )
        fusion_gate = torch.sigmoid(self.gate(condition))
        logits = raw_logits + fusion_gate * ssm_logits
        return logits, ssm_logits, fusion_gate


class UncertaintyInterpolatedOmicsSSM(nn.Module):
    """Joint probabilistic imputation and subtype classification model."""

    def __init__(
        self,
        n_omics=3,
        feat_counts=None,
        d_model=64,
        context_layers=1,
        refinement_layers=1,
        n_subtypes=5,
        d_state=16,
        dropout=0.5,
        cls_arch="res_mlp",
        reliability_temperature=0.25,
        minimum_reliability=0.02,
        detach_reliability=True,
        interpolation_mode="full",
        omics_switch=True,
        boundary_gate=True,
        missing_token_mode="learnable",
        use_refinement=True,
        classification_fusion="none",
        scan_order="fixed",
        uncertainty_target="refined",
        cross_omics_context=False,
        disable_refinement_ssm_interpolation=False,
        backbone="ssm",
        backbone_ffn_dim=128,
        mixer_token_dim=8,
        attention_heads=4,
    ):
        super().__init__()
        if backbone not in {"ssm", "mlp_mixer", "transformer"}:
            raise ValueError(f"Unsupported backbone: {backbone}")
        if backbone != "ssm" and disable_refinement_ssm_interpolation:
            raise ValueError("SSM interpolation ablation requires the SSM backbone")
        if missing_token_mode not in {"learnable", "zero"}:
            raise ValueError(
                f"Unsupported missing token mode: {missing_token_mode}"
            )
        if classification_fusion not in {"none", "gated_residual"}:
            raise ValueError(
                "classification_fusion must be 'none' or "
                "'gated_residual'"
            )
        if scan_order not in {"fixed", "observed_first"}:
            raise ValueError(
                "scan_order must be 'fixed' or 'observed_first'"
            )
        if uncertainty_target not in {"preliminary", "refined"}:
            raise ValueError(
                "uncertainty_target must be 'preliminary' or 'refined'"
            )
        self.n_omics = n_omics
        self.backbone = backbone
        self.miss_id = n_omics
        self.feat_counts = feat_counts or [1000, 503, 1000]
        self.d_model = d_model
        self.reliability_temperature = reliability_temperature
        self.minimum_reliability = minimum_reliability
        self.detach_reliability = detach_reliability
        self.interpolation_mode = interpolation_mode
        self.omics_switch = omics_switch
        self.boundary_gate = boundary_gate
        self.missing_token_mode = missing_token_mode
        self.use_refinement = use_refinement
        self.classification_fusion = classification_fusion
        self.scan_order = scan_order
        self.uncertainty_target = uncertainty_target
        self.cross_omics_context = cross_omics_context
        self.disable_refinement_ssm_interpolation = (
            disable_refinement_ssm_interpolation
        )

        self.value_projection = nn.Linear(1, d_model)
        self.mode_embedding = nn.Embedding(n_omics + 1, d_model)
        self.feature_identity_embedding = nn.Embedding(
            max(self.feat_counts) + 1, d_model
        )
        self.miss_values = nn.ParameterList(
            [
                nn.Parameter(torch.randn(1, count, 1) * 0.02)
                for count in self.feat_counts
            ]
        )

        self.context_blocks = nn.ModuleList(
            [
                UncertaintyInterpolatedMambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    n_omics=n_omics,
                    dropout=dropout,
                    interpolation_mode="full",
                    omics_switch=omics_switch,
                    boundary_gate=boundary_gate,
                )
                if backbone == "ssm" else AlternativeSequenceBlock(
                    backbone, d_model, sum(self.feat_counts), n_omics,
                    dropout, backbone_ffn_dim, mixer_token_dim, attention_heads,
                )
                for _ in range(context_layers)
            ]
        )
        self.distribution_decoders = nn.ModuleList(
            [DistributionDecoder(d_model) for _ in range(n_omics)]
        )
        if cross_omics_context:
            self.observed_omics_encoders = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(count),
                        nn.Linear(count, d_model),
                        nn.GELU(),
                        nn.Linear(d_model, d_model),
                    )
                    for count in self.feat_counts
                ]
            )
            self.missing_context_projections = nn.ModuleList(
                [nn.Linear(d_model, d_model) for _ in range(n_omics)]
            )
        else:
            self.observed_omics_encoders = None
            self.missing_context_projections = None

        self.context_bridge = (
            nn.Linear(d_model, d_model, bias=False)
            if use_refinement
            else None
        )
        self.refinement_blocks = nn.ModuleList(
            [
                UncertaintyInterpolatedMambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    n_omics=n_omics,
                    dropout=dropout,
                    interpolation_mode=(
                        "none" if disable_refinement_ssm_interpolation
                        else interpolation_mode
                    ),
                    omics_switch=omics_switch,
                    boundary_gate=boundary_gate,
                )
                if backbone == "ssm" else AlternativeSequenceBlock(
                    backbone, d_model, sum(self.feat_counts), n_omics,
                    dropout, backbone_ffn_dim, mixer_token_dim, attention_heads,
                )
                for _ in range(refinement_layers if use_refinement else 0)
            ]
        )
        self.point_decoders = nn.ModuleList(
            [
                PointDecoder(d_model)
                for _ in range(n_omics if use_refinement else 0)
            ]
        )
        self.classifier = build_classifier(
            sum(self.feat_counts), n_subtypes, cls_arch, dropout
        )
        self.classification_fusion_layer = (
            GatedResidualClassificationFusion(
                d_model=d_model,
                n_omics=n_omics,
                n_subtypes=n_subtypes,
                dropout=dropout,
            )
            if classification_fusion == "gated_residual"
            else None
        )

        self.register_buffer(
            "target_omics_ids", self._build_target_omics_ids()
        )
        self.register_buffer(
            "feature_identity_ids", self._build_feature_identity_ids()
        )
        self._initialize_weights()

    def _build_target_omics_ids(self):
        ids = []
        for omics_id, count in enumerate(self.feat_counts):
            ids.extend([omics_id] * count)
        return torch.tensor(ids, dtype=torch.long)

    def _build_feature_identity_ids(self):
        ids = []
        for count in self.feat_counts:
            ids.extend(range(count))
        return torch.tensor(ids, dtype=torch.long)

    def _prepare_permutations(self, feature_permutations, device):
        if feature_permutations is None:
            feature_permutations = [
                torch.arange(count, device=device)
                for count in self.feat_counts
            ]
        if len(feature_permutations) != self.n_omics:
            raise ValueError(
                "feature_permutations must contain one permutation "
                "for each omics type"
            )

        permutations = []
        inverse_permutations = []
        for omics_id, (permutation, count) in enumerate(
            zip(feature_permutations, self.feat_counts)
        ):
            permutation = torch.as_tensor(
                permutation, dtype=torch.long, device=device
            )
            if permutation.ndim != 1 or permutation.numel() != count:
                raise ValueError(
                    f"Omics {omics_id} permutation must have shape "
                    f"({count},)"
                )
            if not torch.equal(
                torch.sort(permutation).values,
                torch.arange(count, device=device),
            ):
                raise ValueError(
                    f"Omics {omics_id} permutation is not a bijection"
                )
            permutations.append(permutation)
            inverse_permutations.append(torch.argsort(permutation))
        return permutations, inverse_permutations

    def _prepare_scan_permutation(self, hard_reliability):
        if self.scan_order == "fixed":
            return None, None
        permutation = torch.argsort(
            hard_reliability, dim=1, descending=True, stable=True
        )
        return permutation, torch.argsort(permutation, dim=1)

    def _run_scanned_blocks(
        self,
        blocks,
        hidden_states,
        target_ids,
        reliability,
        scan_permutation,
        inverse_scan_permutation,
    ):
        if scan_permutation is not None:
            hidden_states = hidden_states.gather(
                1,
                scan_permutation.unsqueeze(-1).expand(
                    -1, -1, hidden_states.shape[-1]
                ),
            )
            target_ids = target_ids.gather(1, scan_permutation)
            reliability = reliability.gather(1, scan_permutation)
        for block in blocks:
            hidden_states = block(hidden_states, target_ids, reliability)
        if inverse_scan_permutation is not None:
            hidden_states = hidden_states.gather(
                1,
                inverse_scan_permutation.unsqueeze(-1).expand(
                    -1, -1, hidden_states.shape[-1]
                ),
            )
        return hidden_states

    def _initialize_weights(self):
        protected_names = {
            "A_log",
            "A_scale_log",
            "D",
            "W_x_proj",
            "W_dt_proj",
            "b_dt_proj",
            "miss_write_gate",
            "miss_direct_gate",
        }
        for name, parameter in self.named_parameters():
            if parameter.dim() <= 1:
                continue
            if any(part in name for part in protected_names):
                continue
            if name.endswith("network.2.weight"):
                continue
            nn.init.xavier_uniform_(parameter)

    def _availability_tokens(self, availability):
        token_masks = []
        for omics_id, count in enumerate(self.feat_counts):
            token_masks.append(
                availability[:, omics_id]
                .view(-1, 1)
                .expand(-1, count)
            )
        return torch.cat(token_masks, dim=1).float()

    def _embed(self, values, target_ids, feature_ids, reliability):
        target_embedding = self.mode_embedding(target_ids)
        miss_embedding = self.mode_embedding.weight[self.miss_id].view(
            1, 1, -1
        )
        mode_embedding = (
            reliability.unsqueeze(-1) * target_embedding
            + (1.0 - reliability.unsqueeze(-1)) * miss_embedding
        )
        return (
            self.value_projection(values)
            + mode_embedding
            + self.feature_identity_embedding(feature_ids)
        )

    def _split_hidden(self, hidden_states):
        outputs = []
        offset = 0
        for count in self.feat_counts:
            outputs.append(hidden_states[:, offset : offset + count])
            offset += count
        return outputs

    def _missing_values(
        self, omics_id, permutation, batch_size, device, dtype
    ):
        if self.missing_token_mode == "zero":
            return torch.zeros(
                batch_size,
                self.feat_counts[omics_id],
                1,
                device=device,
                dtype=dtype,
            )
        return self.miss_values[omics_id][
            :, permutation
        ].expand(batch_size, -1, -1)

    def _masked_losses(
        self,
        omics_list,
        availability,
        preliminary_means,
        refined_means,
        log_variances,
        target_availability=None,
    ):
        device = omics_list[0].device
        imputation_loss = torch.zeros((), device=device)
        uncertainty_loss = torch.zeros((), device=device)
        missing_modalities = 0

        for omics_id in range(self.n_omics):
            missing_samples = ~availability[:, omics_id]
            if target_availability is not None:
                missing_samples = (
                    missing_samples & target_availability[:, omics_id]
                )
            if not missing_samples.any():
                continue

            target = omics_list[omics_id][missing_samples]
            preliminary = preliminary_means[omics_id][missing_samples]
            refined = refined_means[omics_id][missing_samples]
            log_variance = log_variances[omics_id][missing_samples]

            preliminary_mse = F.mse_loss(preliminary, target)
            refined_mse = F.mse_loss(refined, target)
            uncertainty_mean = (
                preliminary
                if self.uncertainty_target == "preliminary"
                else refined
            )
            squared_error = (uncertainty_mean - target).pow(2)
            gaussian_nll = 0.5 * (
                squared_error * torch.exp(-log_variance)
                + log_variance
            ).mean()

            imputation_loss = imputation_loss + 0.5 * (
                preliminary_mse + refined_mse
            )
            uncertainty_loss = uncertainty_loss + gaussian_nll
            missing_modalities += 1

        if missing_modalities:
            imputation_loss = imputation_loss / missing_modalities
            uncertainty_loss = uncertainty_loss / missing_modalities
        return imputation_loss, uncertainty_loss

    def forward(
        self,
        omics_list,
        availability,
        labels=None,
        feature_permutations=None,
        target_availability=None,
    ):
        batch_size = omics_list[0].shape[0]
        device = omics_list[0].device
        permutations, inverse_permutations = self._prepare_permutations(
            feature_permutations, device
        )
        permuted_omics = [
            omics[:, permutation]
            for omics, permutation in zip(omics_list, permutations)
        ]
        target_ids = self.target_omics_ids.to(device).unsqueeze(0).expand(
            batch_size, -1
        )
        feature_ids = torch.cat(permutations).unsqueeze(0).expand(
            batch_size, -1
        )
        hard_reliability = self._availability_tokens(availability)
        scan_permutation, inverse_scan_permutation = (
            self._prepare_scan_permutation(hard_reliability)
        )

        initial_values = []
        for omics_id in range(self.n_omics):
            observed = availability[:, omics_id].view(
                batch_size, 1, 1
            ).float()
            miss_value = self._missing_values(
                omics_id,
                permutations[omics_id],
                batch_size,
                device,
                permuted_omics[omics_id].dtype,
            )
            initial_values.append(
                observed * permuted_omics[omics_id]
                + (1.0 - observed) * miss_value
            )
        initial_sequence = torch.cat(initial_values, dim=1)

        context = self._embed(
            initial_sequence,
            target_ids,
            feature_ids,
            hard_reliability,
        )
        context = self._run_scanned_blocks(
            self.context_blocks,
            context,
            target_ids,
            hard_reliability,
            scan_permutation,
            inverse_scan_permutation,
        )

        context_parts = self._split_hidden(context)
        missing_context = None
        if self.cross_omics_context:
            observed_summaries = torch.stack(
                [
                    encoder(omics.squeeze(-1))
                    for encoder, omics in zip(
                        self.observed_omics_encoders, omics_list
                    )
                ],
                dim=1,
            )
            observed_weights = availability.unsqueeze(-1).to(
                observed_summaries.dtype
            )
            pooled_observed = (
                (observed_summaries * observed_weights).sum(dim=1)
                / observed_weights.sum(dim=1).clamp_min(1)
            )
            missing_context = [
                projection(pooled_observed).unsqueeze(1)
                * (~availability[:, omics_id]).view(batch_size, 1, 1)
                for omics_id, projection in enumerate(
                    self.missing_context_projections
                )
            ]
            context_parts = [
                hidden_part + injection
                for hidden_part, injection in zip(
                    context_parts, missing_context
                )
            ]
            context = torch.cat(context_parts, dim=1)
        preliminary_means = []
        log_variances = []
        predicted_reliabilities = []
        for omics_id, hidden_part in enumerate(context_parts):
            mean, log_variance = self.distribution_decoders[omics_id](
                hidden_part
            )
            variance = torch.exp(log_variance)
            reliability = torch.exp(
                -variance / self.reliability_temperature
            ).clamp(self.minimum_reliability, 1.0)
            preliminary_means.append(mean)
            log_variances.append(log_variance)
            predicted_reliabilities.append(reliability)

        refinement_values = []
        reliability_parts = []
        for omics_id in range(self.n_omics):
            observed = availability[:, omics_id].view(
                batch_size, 1, 1
            ).float()
            miss_value = self._missing_values(
                omics_id,
                permutations[omics_id],
                batch_size,
                device,
                permuted_omics[omics_id].dtype,
            )
            reliability = predicted_reliabilities[omics_id]
            if self.detach_reliability:
                reliability = reliability.detach()
            seed_reliability = reliability
            if self.interpolation_mode == "none":
                seed_reliability = torch.ones_like(reliability)
            effective_reliability = (
                observed + (1.0 - observed) * seed_reliability
            )
            imputed_seed = (
                seed_reliability * preliminary_means[omics_id]
                + (1.0 - seed_reliability) * miss_value
            )
            refinement_values.append(
                observed * permuted_omics[omics_id]
                + (1.0 - observed) * imputed_seed
            )
            reliability_parts.append(
                effective_reliability.squeeze(-1)
            )

        token_reliability = torch.cat(reliability_parts, dim=1)
        if self.use_refinement:
            refinement_sequence = torch.cat(refinement_values, dim=1)
            refined_context = (
                self._embed(
                    refinement_sequence,
                    target_ids,
                    feature_ids,
                    token_reliability,
                )
                + self.context_bridge(context)
            )
            refined_context = self._run_scanned_blocks(
                self.refinement_blocks,
                refined_context,
                target_ids,
                token_reliability,
                scan_permutation,
                inverse_scan_permutation,
            )

            refined_parts = self._split_hidden(refined_context)
            if missing_context is not None:
                refined_parts = [
                    hidden_part + injection
                    for hidden_part, injection in zip(
                        refined_parts, missing_context
                    )
                ]
            refined_means_permuted = [
                self.point_decoders[omics_id](refined_parts[omics_id])
                for omics_id in range(self.n_omics)
            ]
        else:
            refined_means_permuted = preliminary_means

        preliminary_means = [
            prediction[:, inverse]
            for prediction, inverse in zip(
                preliminary_means, inverse_permutations
            )
        ]
        refined_means = [
            prediction[:, inverse]
            for prediction, inverse in zip(
                refined_means_permuted, inverse_permutations
            )
        ]
        log_variances = [
            prediction[:, inverse]
            for prediction, inverse in zip(
                log_variances, inverse_permutations
            )
        ]
        predicted_reliabilities = [
            prediction[:, inverse]
            for prediction, inverse in zip(
                predicted_reliabilities, inverse_permutations
            )
        ]
        token_reliability_canonical = torch.cat(
            [
                reliability[:, inverse]
                for reliability, inverse in zip(
                    reliability_parts, inverse_permutations
                )
            ],
            dim=1,
        )

        completed_omics = []
        for omics_id in range(self.n_omics):
            observed = availability[:, omics_id].view(
                batch_size, 1, 1
            ).float()
            completed_omics.append(
                observed * omics_list[omics_id]
                + (1.0 - observed) * refined_means[omics_id]
            )

        classifier_input = torch.cat(
            [omics.squeeze(-1) for omics in completed_omics], dim=1
        )
        raw_logits = self.classifier(classifier_input)
        ssm_logits = torch.zeros_like(raw_logits)
        classification_gate = torch.zeros_like(raw_logits)
        if self.classification_fusion_layer is not None:
            classification_hidden = (
                refined_context if self.use_refinement else context
            )
            pooled_ssm = torch.cat(
                [
                    hidden_part.mean(dim=1)
                    for hidden_part in self._split_hidden(
                        classification_hidden
                    )
                ],
                dim=1,
            )
            reliability_summary = torch.stack(
                [
                    reliability_part.mean(dim=1)
                    for reliability_part in reliability_parts
                ],
                dim=1,
            )
            (
                logits,
                ssm_logits,
                classification_gate,
            ) = self.classification_fusion_layer(
                raw_logits,
                pooled_ssm,
                availability,
                reliability_summary,
            )
        else:
            logits = raw_logits

        diagnostics = {
            "preliminary_means": preliminary_means,
            "refined_means": refined_means,
            "log_variances": log_variances,
            "reliabilities": predicted_reliabilities,
            "token_reliability": token_reliability_canonical,
            "feature_permutations": permutations,
            "scan_permutation": scan_permutation,
            "raw_logits": raw_logits,
            "ssm_logits": ssm_logits,
            "classification_gate": classification_gate,
        }
        losses = {}
        if labels is not None:
            imputation_loss, uncertainty_loss = self._masked_losses(
                omics_list,
                availability,
                preliminary_means,
                refined_means,
                log_variances,
                target_availability,
            )
            losses = {
                "classify": F.cross_entropy(logits, labels),
                "impute": imputation_loss,
                "uncertainty": uncertainty_loss,
            }
        return logits, completed_omics, diagnostics, losses

"""Cross-token alternatives for controlled two-stage backbone comparisons."""

import torch
from torch import nn


class AlternativeSequenceBlock(nn.Module):
    def __init__(self, backbone, d_model, sequence_length, n_omics,
                 dropout, ffn_dim, mixer_token_dim, attention_heads):
        super().__init__()
        if backbone not in {"mlp_mixer", "transformer"}:
            raise ValueError(f"Unsupported alternative backbone: {backbone}")
        if min(d_model, sequence_length, ffn_dim, mixer_token_dim, attention_heads) < 1:
            raise ValueError("Backbone dimensions must be positive")
        if backbone == "transformer" and d_model % attention_heads:
            raise ValueError("d_model must be divisible by attention_heads")
        self.backbone = backbone
        self.n_omics = n_omics
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mode_bias = nn.Parameter(torch.zeros(n_omics + 1, d_model))
        if backbone == "mlp_mixer":
            self.token_mixer = nn.Sequential(
                nn.Linear(sequence_length, mixer_token_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mixer_token_dim, sequence_length),
            )
        else:
            self.attention = nn.MultiheadAttention(
                d_model, attention_heads, dropout=dropout, batch_first=True,
            )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )

    def forward(self, hidden_states, target_omics_ids, reliability):
        target_bias = self.mode_bias[target_omics_ids]
        miss_bias = self.mode_bias[self.n_omics].view(1, 1, -1)
        normalized = self.norm1(hidden_states) + (
            reliability.unsqueeze(-1) * target_bias
            + (1.0 - reliability.unsqueeze(-1)) * miss_bias
        )
        if self.backbone == "mlp_mixer":
            update = self.token_mixer(normalized.transpose(1, 2)).transpose(1, 2)
        else:
            update = self.attention(
                normalized, normalized, normalized, need_weights=False,
            )[0]
        hidden_states = hidden_states + update
        return hidden_states + self.ffn(self.norm2(hidden_states))


def parameter_counts(model):
    backbone = sum(parameter.numel() for blocks in (
        model.context_blocks, model.refinement_blocks,
    ) for parameter in blocks.parameters())
    total = sum(parameter.numel() for parameter in model.parameters())
    return {"total_parameters": total, "backbone_parameters": backbone,
            "non_backbone_parameters": total - backbone}


def matched_dimensions(backbone, target_parameters, d_model,
                       sequence_length, n_omics, attention_heads=4):
    """Match one block without changing shared embeddings or prediction heads."""
    common = (n_omics + 1) * d_model + 4 * d_model
    candidates = []
    token_dimensions = range(1, 257) if backbone == "mlp_mixer" else [1]
    for token_dim in token_dimensions:
        mixing = ((2 * sequence_length + 1) * token_dim + sequence_length
                  if backbone == "mlp_mixer" else 4 * d_model * d_model + 4 * d_model)
        ideal = (target_parameters - common - mixing - d_model) / (2 * d_model + 1)
        if ideal < d_model:
            continue
        ffn_dim = max(d_model, round(ideal))
        actual = common + mixing + (2 * d_model + 1) * ffn_dim + d_model
        if abs(actual - target_parameters) / target_parameters <= 0.01:
            candidates.append((abs(ffn_dim - 2 * d_model),
                               abs(actual - target_parameters), token_dim, ffn_dim))
    if not candidates:
        raise ValueError("Cannot match the backbone budget without shrinking the shared width")
    _, _, token_dim, ffn_dim = min(candidates)
    return {"backbone": backbone, "backbone_ffn_dim": ffn_dim,
            "mixer_token_dim": token_dim, "attention_heads": attention_heads}

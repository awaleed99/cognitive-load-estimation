"""Genuine PatchTST (Patch Time Series Transformer) for 3-class classification.

Reference:
    Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023).
    "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers."
    ICLR 2023 (arXiv:2211.14730).

Core architectural faithful components:
1. Optional Reversible Instance Normalization (RevIN) per channel.
2. Channel-independent sub-series patching via unfold (patch_len, stride).
3. Linear patch projection into d_model embedding space.
4. Learnable positional encoding over patch sequence.
5. Pre-LN Transformer Encoder with Multi-Head Self-Attention and GELU FFN.
6. Patch pooling (mean, flatten, or CLS token) + channel aggregation.
7. Classification head mapping to 3 cognitive load classes (Low, Medium, High).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PatchTSTConfig:
    seq_len: int = 150
    n_channels: int = 9
    num_classes: int = 3
    patch_len: int = 16
    stride: int = 8
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 128
    dropout: float = 0.2
    attn_dropout: float = 0.1
    head_dropout: float = 0.2
    channel_independent: bool = True
    use_revin: bool = True
    pooling: str = "mean"  # 'mean', 'flatten', 'cls'

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PatchTSTConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


class RevIN(nn.Module):
    """Reversible Instance Normalization (per-sample, per-channel temporal norm)."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(1, num_features, 1))
            self.affine_bias = nn.Parameter(torch.zeros(1, num_features, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            x_norm = x_norm * self.affine_weight + self.affine_bias
        return x_norm


class PatchEncoderLayer(nn.Module):
    """Pre-LN Transformer Encoder block with explicit Multi-Head Self-Attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.2,
        attn_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class PatchTSTClassifier(nn.Module):
    """Channel-Independent PatchTST Classifier for multivariate eye-tracking sequences.

    Input shape:  (B, L, C) or (B, C, L) when channel_first=True
    Output shape: (B, num_classes) logits
    """

    def __init__(self, config: PatchTSTConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError(f"d_model ({config.d_model}) must be divisible by n_heads ({config.n_heads}).")
        self.config = config
        self.patch_len = min(config.patch_len, config.seq_len)
        self.stride = max(1, min(config.stride, self.patch_len))

        # Pad tail if (seq_len - patch_len) not divisible by stride so no trailing samples are dropped
        rem = (config.seq_len - self.patch_len) % self.stride
        self.pad_len = (self.stride - rem) if rem != 0 else 0
        padded_len = config.seq_len + self.pad_len
        self.num_patches = (padded_len - self.patch_len) // self.stride + 1

        self.revin = RevIN(config.n_channels) if config.use_revin else nn.Identity()

        if config.channel_independent:
            self.patch_proj = nn.Linear(self.patch_len, config.d_model)
            pos_len = self.num_patches + (1 if config.pooling == "cls" else 0)
            pool_mult = self.num_patches if config.pooling == "flatten" else (3 if config.pooling == "stats" else 1)
            head_in_dim = config.n_channels * config.d_model * pool_mult
            # Channel-type embedding lets the shared CI backbone know which physiological channel it reads
            self.channel_emb = nn.Parameter(torch.zeros(1, config.n_channels, 1, config.d_model))
            nn.init.normal_(self.channel_emb, std=0.02)
        else:
            self.patch_proj = nn.Linear(self.patch_len * config.n_channels, config.d_model)
            pos_len = self.num_patches + (1 if config.pooling == "cls" else 0)
            pool_mult = self.num_patches if config.pooling == "flatten" else (3 if config.pooling == "stats" else 1)
            head_in_dim = config.d_model * pool_mult
            self.channel_emb = None

        self.cls_token = (
            nn.Parameter(torch.zeros(1, 1, config.d_model)) if config.pooling == "cls" else None
        )
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=0.02)

        self.pos_emb = nn.Parameter(torch.zeros(1, pos_len, config.d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.emb_dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList(
            [
                PatchEncoderLayer(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    attn_dropout=config.attn_dropout,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(head_in_dim),
            nn.Dropout(config.head_dropout),
            nn.Linear(head_in_dim, config.num_classes),
        )

    def _create_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Convert (B, C, L) into patches (B, C, N_p, P)."""
        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len), mode="replicate")
        # unfold along temporal dim -1 -> (B, C, N_p, P)
        return x.unfold(dimension=-1, size=self.patch_len, step=self.stride)

    def forward_features(self, x: torch.Tensor, channel_first: bool = False) -> torch.Tensor:
        """Return latent representation before classification head."""
        if not channel_first:
            # (B, L, C) -> (B, C, L)
            x = x.transpose(1, 2)
        B, C, L = x.shape
        x = self.revin(x)
        patches = self._create_patches(x)  # (B, C, N_p, P)

        if self.config.channel_independent:
            z = self.patch_proj(patches)  # (B, C, N_p, D)
            if self.channel_emb is not None:
                z = z + self.channel_emb
            z = z.reshape(B * C, self.num_patches, self.config.d_model)
        else:
            # Concatenate channels inside each temporal patch -> (B, N_p, C*P)
            z = patches.permute(0, 2, 1, 3).reshape(B, self.num_patches, C * self.patch_len)
            z = self.patch_proj(z)

        if self.cls_token is not None:
            cls = self.cls_token.expand(z.size(0), -1, -1)
            z = torch.cat([cls, z], dim=1)

        z = self.emb_dropout(z + self.pos_emb)
        for layer in self.layers:
            z = layer(z)
        z = self.final_norm(z)

        if self.config.pooling == "cls":
            pooled = z[:, 0, :]
        elif self.config.pooling == "flatten":
            pooled = z.reshape(z.size(0), -1)
        elif self.config.pooling == "stats":
            # Mean + Std + Max pooling across patch tokens preserves tonic level, variability, & bursts!
            p_mean = z.mean(dim=1)
            p_std = z.std(dim=1, unbiased=False)
            p_max = z.amax(dim=1)
            pooled = torch.cat([p_mean, p_std, p_max], dim=-1)
        else:
            pooled = z.mean(dim=1)

        if self.config.channel_independent:
            pooled = pooled.reshape(B, -1)
        return pooled

    def forward(self, x: torch.Tensor, channel_first: bool = False) -> torch.Tensor:
        feats = self.forward_features(x, channel_first=channel_first)
        return self.head(feats)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights and label smoothing."""

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        log_pt = -F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(log_pt).clamp(min=1e-7, max=1.0)
        focal_weight = (1.0 - pt) ** self.gamma
        return (focal_weight * ce).mean()


def build_criterion(
    loss_name: str = "weighted_ce",
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.05,
) -> nn.Module:
    name = loss_name.lower()
    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(weight=class_weights, gamma=focal_gamma, label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss_name: {loss_name}")

"""Frozen DINOv2 ViT-L/14 backbone + the v3 per-feature grid read-out (v5 candidates C1/C2).

The backbone stays frozen (pretrained DINOv2 weights, Apache-2.0). Only the read-out is trained. It is the same as
ISUNet's head: a CLS term from the full view plus per-feature linear maps over the 5x9 grid of average-pooled
patch tokens of each view.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import INPUT_SIZE

BACKBONE = "vit_large_patch14_reg4_dinov2.lvd142m"
DIM = 1024
GRID = (5, 9)
N_CELLS = GRID[0] * GRID[1]


def load_backbone(device, state_dict: dict | None = None) -> nn.Module:
    """pretrained=True downloads the DINOv2 weights (training); at inference the shipped state_dict is used."""
    model = timm.create_model(BACKBONE, pretrained=state_dict is None, num_classes=0, img_size=INPUT_SIZE)
    if state_dict is not None:
        model.load_state_dict({k: v.float() for k, v in state_dict.items()})
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval()


def pooled_features(backbone: nn.Module, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Normalised full view x and crop view c ([B,3,280,504]) -> [B, 2, 1 + 45, D]: CLS then the 5x9 grid cells."""
    b = x.shape[0]
    tokens = backbone.forward_features(torch.cat([x, c]))         # [2B, prefix + N, D], final norm applied
    prefix = getattr(backbone, "num_prefix_tokens", 1)
    patch = backbone.patch_embed.patch_size
    hw = (INPUT_SIZE[0] // patch[0], INPUT_SIZE[1] // patch[1])
    patches = tokens[:, prefix:].transpose(1, 2).reshape(2 * b, -1, *hw)
    cells = F.adaptive_avg_pool2d(patches, GRID).flatten(2).transpose(1, 2)   # [2B, 45, D]
    out = torch.cat([tokens[:, :1], cells], dim=1)                             # [2B, 46, D]
    return torch.stack([out[:b], out[b:]], dim=1)


class FrozenReadout(nn.Module):
    """[B, 2, 46, D] pooled features -> [B, F] logits (CLS of the full view + grid cells of both views)."""

    def __init__(self, n_features: int, dim: int = DIM, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm_cls, self.norm_grid, self.norm_crop = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.w_cls = nn.Parameter(torch.zeros(n_features, dim))
        self.w_grid = nn.Parameter(torch.zeros(n_features, N_CELLS, dim))
        self.w_crop = nn.Parameter(torch.zeros(n_features, N_CELLS, dim))
        self.bias = nn.Parameter(torch.zeros(n_features))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        feats = feats.float()
        cls, grid, crop = feats[:, 0, 0], feats[:, 0, 1:], feats[:, 1, 1:]
        logits = self.dropout(self.norm_cls(cls)) @ self.w_cls.t() + self.bias
        logits = logits + torch.einsum("bgd,fgd->bf", self.dropout(self.norm_grid(grid)), self.w_grid)
        return logits + torch.einsum("bgd,fgd->bf", self.dropout(self.norm_crop(crop)), self.w_crop)

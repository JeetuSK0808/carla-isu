"""ISUNet: a pretrained ViT backbone with one attention-pooling query per Track B feature.

Shared by training (src/train.py) and the submitted system (submission/carla/system.py).
"""
from __future__ import annotations

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

BASE_SIZE = (360, 640)    # (H, W) every image is first resized to (cache and inference)
INPUT_SIZE = (280, 504)   # (H, W) network input; multiples of the 14-px DINOv2 patch
# Second view: rear seats + driver head at higher resolution, cut from the original image.
# (x0, y0, x1, y1) in normalised image coordinates; 576x320 px of a 960x540 render.
CROP_BOX = (0.25, 0.03, 0.85, 0.623)
CROP_SIZE = (320, 576)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def resize_uint8(chw: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Antialiased bilinear resize of a uint8 [3,H,W] or [B,3,H,W] tensor; returns float in 0..255."""
    batched = chw.dim() == 4
    x = chw if batched else chw.unsqueeze(0)
    x = F.interpolate(x.float(), size=size, mode="bilinear", antialias=True, align_corners=False)
    return x if batched else x[0]


def pil_to_views(image: Image.Image, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """PIL RGB image -> (uint8 [3,360,640] full view, uint8 [3,320,576] crop view) on `device`.

    Same path for the training cache and for inference.
    """
    array = np.array(image if image.mode == "RGB" else image.convert("RGB"))
    chw = torch.from_numpy(array).to(device).permute(2, 0, 1)
    h, w = chw.shape[1:]
    x0, y0, x1, y1 = (round(CROP_BOX[0] * w), round(CROP_BOX[1] * h), round(CROP_BOX[2] * w), round(CROP_BOX[3] * h))
    full = resize_uint8(chw, BASE_SIZE).round_().clamp_(0, 255).to(torch.uint8)
    crop = resize_uint8(chw[:, y0:y1, x0:x1], CROP_SIZE).round_().clamp_(0, 255).to(torch.uint8)
    return full, crop


def normalize(x: torch.Tensor) -> torch.Tensor:
    """float 0..255 [B,3,H,W] -> ImageNet-normalised."""
    mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1) * 255
    return (x - mean) / std


class ISUNet(nn.Module):
    """Backbone patch tokens -> per-feature linear read-out of a fixed spatial grid (+ CLS) -> one logit per feature.

    head="grid": patch tokens are average-pooled to a grid x grid_w layout and each feature has its own linear
    map over (cell, channel), so it can read the seat/region it is about. head="attn": one learned
    query per feature cross-attends over the patch tokens.
    """

    def __init__(self, backbone: str, n_features: int, pretrained: bool = True,
                 input_size: tuple[int, int] = INPUT_SIZE, head: str = "grid", grid: tuple[int, int] = (5, 9),
                 heads: int = 6, drop_path: float = 0.1, dropout: float = 0.1, crop_view: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                          img_size=input_size, drop_path_rate=drop_path)
        dim = self.backbone.num_features
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        patch = self.backbone.patch_embed.patch_size
        self.token_hw = (input_size[0] // patch[0], input_size[1] // patch[1])
        self.head, self.grid = head, tuple(grid)
        self.dropout = nn.Dropout(dropout)
        self.norm_cls = nn.LayerNorm(dim)
        self.w_cls = nn.Parameter(torch.zeros(n_features, dim))
        self.bias = nn.Parameter(torch.zeros(n_features))
        self.crop_view = crop_view
        if head == "grid":
            cells = self.grid[0] * self.grid[1]
            self.norm_grid = nn.LayerNorm(dim)
            self.w_grid = nn.Parameter(torch.zeros(n_features, cells, dim))
            if crop_view:
                self.norm_crop = nn.LayerNorm(dim)
                self.w_crop = nn.Parameter(torch.zeros(n_features, cells, dim))
        elif head == "attn":
            self.queries = nn.Parameter(torch.randn(n_features, dim) * 0.02)
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.norm_q = nn.LayerNorm(dim)
            self.norm_out = nn.LayerNorm(dim)
            self.w_attn = nn.Parameter(torch.zeros(n_features, dim))
        else:
            raise ValueError(head)

    def _cells(self, patches: torch.Tensor) -> torch.Tensor:
        b, n, d = patches.shape
        fmap = patches.transpose(1, 2).reshape(b, d, *self.token_hw)
        return F.adaptive_avg_pool2d(fmap, self.grid).flatten(2).transpose(1, 2)    # [B, cells, D]

    def forward(self, x: torch.Tensor, crop: torch.Tensor | None = None) -> torch.Tensor:
        b = x.shape[0]
        if self.crop_view:
            tokens = self.backbone.forward_features(torch.cat([x, crop]))  # one pass for both views
            tokens, crop_tokens = tokens[:b], tokens[b:]
        else:
            tokens = self.backbone.forward_features(x)       # [B, prefix + N, D], final norm applied
        cls, patches = tokens[:, 0], tokens[:, self.n_prefix:]
        logits = (self.dropout(self.norm_cls(cls)) @ self.w_cls.t()) + self.bias
        if self.head == "grid":
            cells = self.dropout(self.norm_grid(self._cells(patches)))
            logits = logits + torch.einsum("bgd,fgd->bf", cells, self.w_grid)
            if self.crop_view:
                crop_cells = self.dropout(self.norm_crop(self._cells(crop_tokens[:, self.n_prefix:])))
                logits = logits + torch.einsum("bgd,fgd->bf", crop_cells, self.w_crop)
        else:
            q = self.norm_q(self.queries).unsqueeze(0).expand(x.shape[0], -1, -1)
            pooled, _ = self.attn(q, patches, patches, need_weights=False)
            logits = logits + (self.dropout(self.norm_out(pooled)) * self.w_attn).sum(-1)
        return logits

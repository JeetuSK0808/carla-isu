"""Batched GPU augmentation for sim-to-real robustness.

Geometry: one grid_sample per batch does camera jitter (zoom in/out, shift, roll, aspect) and
barrel distortion, mapping the 640x360 base image to the 504x280 network input. The identity
grid (used at inference) is a plain resize, so train and test share one sampling path.
Photometric: white balance, exposure, contrast, saturation/greyscale, gamma, blur, sensor noise,
vignetting. JPEG re-compression runs on the CPU in the data loader (see train.py).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .model import INPUT_SIZE


def warp_grid(n: int, device, zoom=1.0, k=0.0, tx=0.0, ty=0.0, rot_deg=0.0, aspect=1.0,
              out_size=INPUT_SIZE) -> torch.Tensor:
    """Sampling grids [n, H, W, 2] for grid_sample (align_corners=False).

    Output pixel (u, v) in normalised coordinates samples the source at
    R(rot) . (u, v) * (1 + k r^2) / zoom + (tx, ty), with r measured in width units.
    zoom < 1 shows a wider view; k > 0 is barrel distortion. Parameters are scalars or [n] tensors.
    """
    h, w = out_size

    def col(v):
        v = torch.as_tensor(v, dtype=torch.float32, device=device)
        return v.reshape(-1, 1, 1).expand(n, 1, 1) if v.numel() > 1 else v.reshape(1, 1, 1).expand(n, 1, 1)

    zoom, k, tx, ty, aspect = col(zoom), col(k), col(tx), col(ty), col(aspect)
    rot = col(rot_deg) * math.pi / 180
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=device)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ar = h / w
    x, y = gx.unsqueeze(0), gy.unsqueeze(0) * ar          # isotropic units (width = 2)
    r2 = x * x + y * y
    x, y = x * (1 + k * r2), y * (1 + k * r2)
    x, y = x / (zoom * aspect.sqrt()), y * aspect.sqrt() / zoom
    cos, sin = torch.cos(rot), torch.sin(rot)
    x, y = cos * x - sin * y, sin * x + cos * y
    return torch.stack([x + tx, y / ar + ty], -1)


# Blender-to-real camera warp fitted on the 60 paired scenes (src/fit_camera.py, data/camera_fit.json).
REAL_CAMERA = {"zoom": 1.0, "k": -0.05, "tx": 0.0, "ty": 0.0}  # fit: close to identity


def sample_grid(n: int, device, strength: float = 1.0, real_camera_p: float = 0.5,
                out_size=INPUT_SIZE) -> torch.Tensor:
    """Random camera grids; strength 0 gives the identity (inference) grid.

    With probability real_camera_p a sample is centred on the fitted real-camera warp,
    otherwise on the Blender camera; both get the same random jitter.
    """
    if strength == 0:
        return warp_grid(n, device, out_size=out_size)
    s = strength

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=device)

    use_real = (torch.rand(n, device=device) < real_camera_p).float()
    zoom0 = 1 + use_real * (REAL_CAMERA["zoom"] - 1)
    k0, tx0, ty0 = use_real * REAL_CAMERA["k"], use_real * REAL_CAMERA["tx"], use_real * REAL_CAMERA["ty"]
    zoom = zoom0 * torch.exp(u(math.log(1 - 0.2 * s), math.log(1 + 0.2 * s)))
    k = k0 + u(-0.08 * s, 0.08 * s)
    tx, ty = tx0 + u(-0.06 * s, 0.06 * s), ty0 + u(-0.06 * s, 0.06 * s)
    return warp_grid(n, device, zoom=zoom, k=k, tx=tx, ty=ty, rot_deg=u(-4 * s, 4 * s),
                     aspect=torch.exp(u(-0.08 * s, 0.08 * s)), out_size=out_size)


def geometric(base_u8: torch.Tensor, strength: float = 1.0, real_camera_p: float = 0.5) -> torch.Tensor:
    """uint8 [B,3,360,640] -> float 0..1 [B,3,280,504]."""
    x = base_u8.float() / 255
    grid = sample_grid(x.shape[0], x.device, strength, real_camera_p)
    pad = "reflection" if strength > 0 and torch.rand(()) < 0.25 else "zeros"
    return F.grid_sample(x, grid, mode="bilinear", padding_mode=pad, align_corners=False)


def _gauss_kernel(sigma: float, device) -> torch.Tensor:
    radius = max(1, int(math.ceil(2.5 * sigma)))
    t = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gauss_kernel(sigma, x.device)
    c = x.shape[1]
    pad = len(k) // 2
    x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, pad, pad), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def photometric(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """float 0..1 [B,3,H,W] -> augmented float 0..1."""
    if strength == 0:
        return x
    n, dev, s = x.shape[0], x.device, strength

    def u(lo, hi, shape=(1, 1, 1)):
        return lo + (hi - lo) * torch.rand(n, *shape, device=dev)

    def coin(p):
        return (torch.rand(n, 1, 1, 1, device=dev) < p).float()

    x = x * (1 + u(-0.15 * s, 0.15 * s, (3, 1, 1)))                       # white balance
    x = x * torch.exp(u(-0.6 * s, 0.4 * s))                    # exposure
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (1 + u(-0.35 * s, 0.35 * s)) + mean        # contrast
    grey = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    sat = (1 + u(-0.5 * s, 0.4 * s)) * (1 - coin(0.1 * s))      # saturation / greyscale
    x = grey + (x - grey) * sat
    x = x.clamp(1e-4, 1) ** torch.exp(u(-0.35 * s, 0.35 * s))  # gamma
    sigma = float(torch.empty(()).uniform_(0.3, 0.3 + 1.4 * s))
    x = torch.lerp(x, blur(x, sigma), coin(0.35 * s))                        # defocus / motion-ish blur
    h, w = x.shape[-2:]
    yy = torch.linspace(-1, 1, h, device=dev).view(1, 1, h, 1)
    xx = torch.linspace(-1, 1, w, device=dev).view(1, 1, 1, w)
    r2 = (xx ** 2 + (yy * h / w) ** 2) / (1 + (h / w) ** 2)
    x = x * (1 - u(0, 0.6 * s) * r2 * coin(0.5))               # vignetting
    noise = torch.randn_like(x) * u(0, 0.04 * s)
    shot = torch.randn_like(x) * x.clamp(0, 1).sqrt() * u(0, 0.04 * s)
    x = x + (noise + shot) * coin(0.6)                                        # sensor noise
    return x.clamp(0, 1)

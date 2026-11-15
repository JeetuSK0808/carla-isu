"""Fit the warp that maps the Blender camera onto the real in-car camera.

For each of the 60 paired scenes (render + photo of the same configuration) a grid search over
zoom, barrel distortion and shift finds the warp of the render whose edge map best matches the
photo's (normalised cross-correlation of blurred gradient magnitudes). The fitted parameters
centre the "real camera" branch of the geometric augmentation.

Usage: python -I src/fit_camera.py -> data/camera_fit.json
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carla_isu.augment import blur, warp_grid  # noqa: E402
from carla_isu.data import DATA  # noqa: E402


def edges(x: torch.Tensor) -> torch.Tensor:
    grey = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    gx = grey[..., :, 2:] - grey[..., :, :-2]
    gy = grey[..., 2:, :] - grey[..., :-2, :]
    mag = (gx[..., 1:-1, :] ** 2 + gy[..., :, 1:-1] ** 2).sqrt()
    mag = blur(mag, 2.0)
    mag = mag - mag.mean(dim=(1, 2, 3), keepdim=True)
    return mag / (mag.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    index = json.loads((DATA / "cache" / "index.json").read_text())
    images = np.memmap(DATA / "cache" / "images_640x360.u8", np.uint8, "r", shape=tuple(index["shape"]))
    pos = {k: i for i, k in enumerate(index["keys"])}
    zooms = np.arange(0.55, 1.051, 0.05)
    ks = np.arange(-0.1, 0.61, 0.05)
    shifts = np.arange(-0.12, 0.121, 0.04)
    combos = list(itertools.product(zooms, ks, shifts, shifts))
    params = torch.tensor(combos, dtype=torch.float32, device=device)
    fits = []
    for i in range(60):
        stem = f"sample_{i:05d}"
        sim = torch.from_numpy(np.array(images[pos[f"base/{stem}"]])).permute(2, 0, 1)[None].float().div(255).to(device)
        real = torch.from_numpy(np.array(images[pos[f"real/{stem}"]])).permute(2, 0, 1)[None].float().div(255).to(device)
        target = edges(F.interpolate(real, size=(280, 504), mode="bilinear", antialias=True))
        best = (-1.0, None)
        for chunk in params.split(512):
            n = chunk.shape[0]
            grid = warp_grid(n, device, zoom=chunk[:, 0], k=chunk[:, 1], tx=chunk[:, 2], ty=chunk[:, 3])
            warped = F.grid_sample(sim.expand(n, -1, -1, -1), grid, mode="bilinear", padding_mode="zeros",
                                   align_corners=False)
            score = (edges(warped) * target).flatten(1).sum(1)
            j = int(score.argmax())
            if float(score[j]) > best[0]:
                best = (float(score[j]), chunk[j].tolist())
        identity = float((edges(F.interpolate(sim, size=(280, 504), mode="bilinear", antialias=True)) * target).sum())
        fits.append({"stem": stem, "ncc": best[0], "ncc_identity": identity,
                     "zoom": best[1][0], "k": best[1][1], "tx": best[1][2], "ty": best[1][3]})
        print(fits[-1], flush=True)
    keys = ("zoom", "k", "tx", "ty")
    summary = {k: {"median": float(np.median([f[k] for f in fits])), "std": float(np.std([f[k] for f in fits]))}
               for k in keys}
    summary["ncc_median"] = float(np.median([f["ncc"] for f in fits]))
    summary["ncc_identity_median"] = float(np.median([f["ncc_identity"] for f in fits]))
    (DATA / "camera_fit.json").write_text(json.dumps({"summary": summary, "fits": fits}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

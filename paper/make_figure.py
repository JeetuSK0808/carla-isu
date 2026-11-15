"""Figure 1 of the solution paper: the two views, the 5x9 read-out grid and where two feature heads read.

  .venv/bin/python -I paper/make_figure.py [--tag v3 | runs/<name>/model.pt]   -> paper/fig/*.png

Panels (a) full view with the grid and the crop box, (b) crop view with its grid, (c)/(d) the effective
read-out weight norm per grid cell (|w_cell * LayerNorm gain|_2, normalised per panel) of one feature head,
drawn over a greyed copy of the view. The default checkpoint is the submitted model if it exists.
Pure PIL + torch (no plotting library needed); the scene is base render sample_00357 (not a real photo).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from carla_isu.model import CROP_BOX  # noqa: E402

SCENE = ROOT / "data" / "hf-main" / "images" / "sample_00357_sim.png"
OUT = ROOT / "paper" / "fig"
GRID = (5, 9)
BLUE_LIGHT, BLUE_DARK = np.array((0xCD, 0xE2, 0xFB)), np.array((0x0D, 0x36, 0x6B))  # sequential ramp ends
ORANGE = (0xEB, 0x68, 0x34)
FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 58)
PANELS = {"full": ("driver_phone", "w_grid", "norm_grid.weight"),
          "crop": ("passenger_rear_left_emotion", "w_crop", "norm_crop.weight")}


def crop_box_px(w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = CROP_BOX
    return round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)


def draw_grid(img: Image.Image, color=(255, 255, 255, 150), width=2) -> Image.Image:
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    w, h = img.size
    for r in range(1, GRID[0]):
        y = round(r * h / GRID[0])
        d.line([(0, y), (w, y)], fill=color, width=width)
    for c in range(1, GRID[1]):
        x = round(c * w / GRID[1])
        d.line([(x, 0), (x, h)], fill=color, width=width)
    return Image.alpha_composite(img.convert("RGBA"), over)


def heat(img: Image.Image, cells: np.ndarray) -> Image.Image:
    """Greyed view + one blue cell per grid cell; darker and more opaque = larger read-out weight."""
    base = ImageOps.grayscale(img).point(lambda v: 110 + v * 0.55).convert("RGBA")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    w, h = img.size
    v = cells / cells.max()
    for r in range(GRID[0]):
        for c in range(GRID[1]):
            t = float(v[r, c])
            rgb = tuple(int(x) for x in np.round(BLUE_LIGHT + (BLUE_DARK - BLUE_LIGHT) * t))
            box = (round(c * w / GRID[1]), round(r * h / GRID[0]), round((c + 1) * w / GRID[1]) - 1,
                   round((r + 1) * h / GRID[0]) - 1)
            d.rectangle(box, fill=rgb + (int(255 * (0.05 + 0.75 * t)),))
    return draw_grid(Image.alpha_composite(base, over), color=(255, 255, 255, 200), width=2)


def label(img: Image.Image, text: str) -> Image.Image:
    img = img.convert("RGBA")
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=FONT)
    d.rectangle((0, 0, x1 - x0 + 20, y1 - y0 + 16), fill=(255, 255, 255, 230))
    d.text((10 - x0, 8 - y0), text, font=FONT, fill=(20, 20, 20, 255))
    return img


def main():
    args = sys.argv[1:]
    tag = args[args.index("--tag") + 1] if "--tag" in args else "v3"
    paths = [a for a in args if a.endswith(".pt")]
    ckpt_path = Path(paths[0]).resolve() if paths else ROOT / "runs" / f"final_{tag}" / "model.pt"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd, features = state["state_dict"], state["features"]
    OUT.mkdir(parents=True, exist_ok=True)

    full = Image.open(SCENE).convert("RGB")                      # 960 x 540 render
    box = crop_box_px(*full.size)
    crop = full.crop(box)                                          # 576 x 320, same aspect as the network input
    crop_big = crop.resize((960, round(960 * crop.height / crop.width)), Image.LANCZOS)

    a = draw_grid(full)
    d = ImageDraw.Draw(a)
    d.rectangle(box, outline=ORANGE + (255,), width=6)
    label(a, "(a) full view").convert("RGB").save(OUT / "a_full.png")
    label(draw_grid(crop_big), "(b) crop view").convert("RGB").save(OUT / "b_crop.png")

    shares = {}
    for view, (feature, w_key, g_key) in PANELS.items():
        f = features.index(feature)
        eff = sd[w_key][f].float() * sd[g_key].float()          # [cells, D]
        cells = eff.norm(dim=1).reshape(GRID).numpy()
        img = full if view == "full" else crop_big
        tag = "c" if view == "full" else "d"
        label(heat(img, cells), f"({tag}) {feature.replace('passenger_', '')}").convert("RGB").save(
            OUT / f"{tag}_heat_{view}.png")
        # share of the feature's read-out weight (squared norm) in each view, for the caption
        nf = (sd["w_grid"][f].float() * sd["norm_grid.weight"].float()).pow(2).sum().item()
        nc = (sd["w_crop"][f].float() * sd["norm_crop.weight"].float()).pow(2).sum().item()
        shares[feature] = nc / (nf + nc)
    who = {"final": "the all-data model of the submitted ensemble",
           "simonly": "the renders-only model"}.get(ckpt_path.parent.name.split("_")[0], ckpt_path.parent.name)
    (OUT / "model.tex").write_text(f"\\newcommand{{\\FigModel}}{{{who}}}\n")
    print(f"checkpoint {ckpt_path.relative_to(ROOT)}; crop-view share of read-out weight:",
          {k: round(v, 2) for k, v in shares.items()})


if __name__ == "__main__":
    main()

"""Test-time corruption probe for a CV fold model on its held-out scenes (renders + that fold's photos).

  python -I src/robustness.py runs/fold1_v1/model.pt 1  -> reports/robustness_fold1_v1.json
Accuracy uses the official rule (null labels skipped); exact match = all scored features right.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "submission" / "carla"), str(ROOT / "upstream" / "starterkit" / "track_b")]
from carla_isu.augment import photometric  # noqa: E402
from carla_isu.data import FEATURES, encode, load_scenes, make_splits  # noqa: E402
from system import CarlaISUSystem  # noqa: E402


def jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    return Image.open(buf).convert("RGB")


def photo(img, strength, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0) / 255
    y = photometric(x, strength)[0].permute(1, 2, 0).numpy()
    return Image.fromarray((y * 255).round().astype(np.uint8))


def shift(img, dx, dy, zoom):
    w, h = img.size
    cw, ch = w / zoom, h / zoom
    cx, cy = w / 2 + dx * w, h / 2 + dy * h
    return img.crop((cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)).resize((w, h), Image.BILINEAR)


CONDITIONS = {
    "clean": lambda im, i: im,
    "photometric_x1.0": lambda im, i: photo(im, 1.0, i),
    "photometric_x1.5": lambda im, i: photo(im, 1.5, i),
    "jpeg_q15": lambda im, i: jpeg(im, 15),
    "blur_r3": lambda im, i: im.filter(ImageFilter.GaussianBlur(3)),
    "greyscale": lambda im, i: im.convert("L").convert("RGB"),
    "camera_shift_5pct_zoom0.9": lambda im, i: shift(im, 0.05 * (1 if i % 2 else -1), 0.03, 0.9),
    "camera_zoom1.15": lambda im, i: shift(im, 0, 0, 1.15),
}


def main():
    weights, fold = Path(sys.argv[1]), int(sys.argv[2])
    system = CarlaISUSystem("mps", [weights])
    scenes = {s.key: s for s in load_scenes()}
    splits = make_splits(list(scenes.values()))
    keys = splits["sim_val"] + splits["real_folds"][fold]
    out = {}
    for name, fn in CONDITIONS.items():
        res = {"sim": [], "real": []}
        for i, key in enumerate(keys):
            s = scenes[key]
            img = fn(Image.open(s.image).convert("RGB"), i)
            p = np.array(system.probabilities(img))
            t = np.array(encode(s.label))
            m = t >= 0
            ok = ((p >= 0.5) == (t == 1))[m]
            res[s.domain if s.domain == "real" else "sim"].append((ok.sum(), m.sum(), ok.all()))
        out[name] = {d: {"n": len(v), "accuracy": float(sum(a for a, _, _ in v) / sum(b for _, b, _ in v)),
                         "exact": float(np.mean([c for _, _, c in v]))} for d, v in res.items()}
        print(f"{name:28s} sim acc {out[name]['sim']['accuracy']:.4f} exact {out[name]['sim']['exact']:.3f} | "
              f"real acc {out[name]['real']['accuracy']:.4f} exact {out[name]['real']['exact']:.3f}", flush=True)
    (ROOT / "reports" / f"robustness_{weights.parent.name}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

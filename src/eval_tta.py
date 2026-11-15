"""Honest CV check of test-time augmentation (TTA) on the v3 fold models.

Each fold model sees only its held-out scenes (its 6 public photos + the 250 held-out renders). Every image
is passed once under five fixed warps; a TTA set averages the logits of its warps. Answers follow the
official rule (restricted to the prompt's options, compared after strip().upper(), null labels skipped).

Decision rule, fixed before looking at the numbers: keep identity unless a TTA set has a higher pooled
feature accuracy over all held-out scenes (5 x 250 renders + 30 photos, micro-averaged as the official
metric), and ties go to identity.
  python -I src/eval_tta.py v3  -> reports/tta_v3.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "submission" / "carla"), str(ROOT / "upstream" / "starterkit" / "track_b")]
from carla_isu.augment import warp_grid  # noqa: E402
from carla_isu.model import normalize, pil_to_views  # noqa: E402
from system import CarlaISUSystem  # noqa: E402
from track_b_evaluator import DEFAULT_IGNORED_FEATURES, build_vocabulary, comparable_features, load_dataset, normalize as norm  # noqa: E402

# warp_grid offsets are in -1..1 coordinates: tx 0.03 = 1.5% of the width, ty 0.02 = 1% of the height
WARPS = {"id": (1.0, 0.0, 0.0), "zoom_out": (0.92, 0.0, 0.0), "zoom_in": (1.08, 0.0, 0.0),
         "shift_a": (1.0, 0.03, 0.02), "shift_b": (1.0, -0.03, -0.02)}
SETS = {"identity": ["id"], "zoom3": ["id", "zoom_out", "zoom_in"], "shift3": ["id", "shift_a", "shift_b"],
        "all5": list(WARPS)}


@torch.inference_mode()
def warp_logits(system, image):
    full, crop = pil_to_views(image, system.device)
    n = len(WARPS)
    z, tx, ty = (torch.tensor([w[i] for w in WARPS.values()], device=system.device) for i in range(3))
    grid = warp_grid(n, system.device, zoom=z, k=0.0, tx=tx, ty=ty)
    gs = torch.nn.functional.grid_sample
    x = normalize(gs(full[None].float().expand(n, -1, -1, -1) / 255, grid, align_corners=False) * 255)
    c = normalize(gs(crop[None].float().expand(n, -1, -1, -1) / 255, grid, align_corners=False) * 255)
    return system.models[0](x, c).float().cpu().numpy()          # [warps, features]


def main(tag):
    results = {name: {"real": [0, 0], "synthetic": [0, 0]} for name in SETS}
    for k in range(5):
        system = CarlaISUSystem("mps", [ROOT / "runs" / f"fold{k}_{tag}" / "model.pt"], config={})
        scenes = load_dataset(ROOT / "data" / "views" / f"fold{k}", "both")
        vocab = build_vocabulary(scenes, DEFAULT_IGNORED_FEATURES)
        for scene_id, path, label in scenes:
            logits = warp_logits(system, Image.open(path).convert("RGB"))
            expected = comparable_features(label, DEFAULT_IGNORED_FEATURES)
            domain = "synthetic" if scene_id.endswith("_sim") else "real"
            for name, warps in SETS.items():
                idx = [list(WARPS).index(w) for w in warps]
                probs = 1 / (1 + np.exp(-logits[idx].mean(0)))
                for f, p in zip(system.features, probs):
                    if f not in expected:
                        continue
                    neg, pos = system.classes[f]
                    ranked = [pos, neg] if p >= 0.5 else [neg, pos]
                    allowed = set(vocab.get(f, []))
                    ranked = [v for v in ranked if v in allowed] or ranked
                    results[name][domain][0] += norm(ranked[0]) == norm(expected[f])
                    results[name][domain][1] += 1
        print(f"fold {k} done", flush=True)
    table = {}
    for name, r in results.items():
        c = r["real"][0] + r["synthetic"][0]
        n = r["real"][1] + r["synthetic"][1]
        table[name] = {"pooled_accuracy": c / n, "real_accuracy": r["real"][0] / r["real"][1],
                       "synthetic_accuracy": r["synthetic"][0] / r["synthetic"][1], "counts": r}
    best = max(table, key=lambda s: (round(table[s]["pooled_accuracy"], 12), s == "identity"))
    out = {"warps": WARPS, "sets": SETS, "results": table, "chosen": best}
    (ROOT / "reports" / f"tta_{tag}.json").write_text(json.dumps(out, indent=2))
    for name, t in table.items():
        print(f"{name:9s} pooled {t['pooled_accuracy']:.5f}  real {t['real_accuracy']:.4f}  synthetic {t['synthetic_accuracy']:.5f}")
    print("chosen:", best)


if __name__ == "__main__":
    main(sys.argv[1])

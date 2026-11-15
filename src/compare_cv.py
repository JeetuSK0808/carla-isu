"""Compare two CV tags on the same folds (official evaluator reports), with a decision rule fixed in advance.

Adopt <new> over <old> only if (1) the pooled feature accuracy on the 30 public photos improves with a paired
bootstrap 95% lower bound > 0 (photos resampled, each with its own per-feature results under both tags), and
(2) the mean held-out render accuracy over the folds drops by at most 0.0005.
  python -I src/compare_cv.py v3 v4 -> reports/compare_v4_v3.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(tag):
    out = {}
    for k in range(5):
        for r in json.loads((ROOT / "reports" / f"fold{k}_{tag}.json").read_text())["predictions"]:
            out[r["image"]] = r["feature_matches"]
    return out


def main(old, new):
    a, b = rows(old), rows(new)
    photos = sorted(k for k in a if not k.endswith("_sim"))
    assert photos == sorted(k for k in b if not k.endswith("_sim")) and len(photos) == 30
    ca = np.array([sum(a[p].values()) for p in photos]); cb = np.array([sum(b[p].values()) for p in photos])
    n = np.array([len(a[p]) for p in photos])
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(20000):
        i = rng.integers(0, 30, 30)
        boot.append(cb[i].sum() / n[i].sum() - ca[i].sum() / n[i].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    diff = cb.sum() / n.sum() - ca.sum() / n.sum()
    renders = {}
    for tag in (old, new):
        accs = [json.loads((ROOT / "reports" / f"fold{k}_{tag}.summary.json").read_text())["synthetic"]["accuracy"] for k in range(5)]
        renders[tag] = float(np.mean(accs))
    per_feature = {}
    for p in photos:
        for f in a[p]:
            per_feature.setdefault(f, [0, 0, 0])
            per_feature[f][0] += a[p][f]; per_feature[f][1] += b[p][f]; per_feature[f][2] += 1
    adopt = bool(lo > 0 and renders[new] >= renders[old] - 0.0005)
    out = {"old": old, "new": new, "photo_accuracy": {old: ca.sum() / n.sum(), new: cb.sum() / n.sum()},
           "photo_diff": diff, "photo_diff_ci95": [lo, hi],
           "photos_better": int((cb > ca).sum()), "photos_worse": int((cb < ca).sum()),
           "render_accuracy_mean": renders, "adopt": adopt,
           "per_feature_photos": {f: {old: v[0] / v[2], new: v[1] / v[2], "n": v[2]} for f, v in sorted(per_feature.items())}}
    (ROOT / "reports" / f"compare_{new}_{old}.json").write_text(json.dumps(out, indent=2))
    print(f"photos {old} {out['photo_accuracy'][old]:.4f} -> {new} {out['photo_accuracy'][new]:.4f}  "
          f"diff {diff:+.4f} CI95 [{lo:+.4f}, {hi:+.4f}]  photos better/worse {out['photos_better']}/{out['photos_worse']}")
    print(f"renders {old} {renders[old]:.5f} -> {new} {renders[new]:.5f}")
    for f, v in out["per_feature_photos"].items():
        if v[old] < 1 or v[new] < 1:
            print(f"  {f:28s} {v[old]:.3f} -> {v[new]:.3f}  (n={v['n']})")
    print("ADOPT" if adopt else "KEEP", old if not adopt else new)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

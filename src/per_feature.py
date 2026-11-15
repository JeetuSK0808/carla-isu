"""Per-feature accuracy of a run's saved predictions (runs/<name>/preds_<split>.json)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carla_isu.data import FEATURES, encode, load_scenes  # noqa: E402

run = Path(sys.argv[1])
labels = {s.key: s.label for s in load_scenes()}
for split in ("sim_val", "real"):
    path = run / f"preds_{split}.json"
    if not path.exists():
        continue
    preds = json.loads(path.read_text())
    keys = list(preds)
    p = np.array([preds[k] for k in keys])
    t = np.array([encode(labels[k]) for k in keys])
    m = t >= 0
    acc = ((p >= 0.5) == (t == 1)) & m
    print(f"== {split} n={len(keys)} acc={acc.sum() / m.sum():.4f}")
    for j, f in enumerate(FEATURES):
        if m[:, j].any():
            print(f"  {f:36s} {acc[:, j].sum() / m[:, j].sum():.3f}  (n={m[:, j].sum()})")

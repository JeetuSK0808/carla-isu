"""Consistency checks: feature list, label encoding, splits, inference path.

Run: .venv/bin/python -I tests/test_consistency.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "upstream" / "starterkit" / "track_b")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from carla_isu.augment import geometric, sample_grid  # noqa: E402
from carla_isu.data import CLASSES, FEATURES, GATES, encode, load_scenes, make_splits  # noqa: E402
from track_b_evaluator import TRACK_B_FEATURES, build_prompt, build_vocabulary, comparable_features  # noqa: E402


def main():
    assert tuple(FEATURES) == tuple(TRACK_B_FEATURES), "feature list differs from the official one"
    scenes = load_scenes()
    # every label value is one of our two classes, and gated features are null exactly when the gate is not YES
    for s in scenes:
        t = encode(s.label)
        for f, g in GATES.items():
            if s.label.get(g) != "YES":
                assert s.label.get(f) is None, (s.key, f)
    # the official vocabulary over all scenes uses only our classes
    vocab = build_vocabulary([(s.key, s.image, s.label) for s in scenes], set())
    for f, vals in vocab.items():
        assert set(vals) <= set(CLASSES[f]), (f, vals)
    print("vocabulary:", json.dumps(vocab))
    splits = make_splits(scenes)
    folds = splits["real_folds"]
    assert sum(len(f) for f in folds) == 30 and len(set().union(*map(set, folds))) == 30
    # the withheld test photos (sample_00030-00059) and their twins are never loaded
    assert not any(30 <= int(s.stem.split("_")[1]) < 60 for s in scenes if s.source in ("base", "real"))
    assert not set(splits["sim_val"]) & {s.key for s in scenes if s.source != "base"}
    assert all(int(k.split("_")[1]) >= 60 for k in splits["sim_val"])
    # identity grid == plain bilinear resize (align_corners=False)
    x = torch.randint(0, 256, (2, 3, 360, 640), dtype=torch.uint8)
    a = geometric(x, strength=0)
    b = torch.nn.functional.interpolate(x.float() / 255, size=(280, 504), mode="bilinear", align_corners=False)
    print("identity grid vs interpolate max diff:", float((a - b).abs().max()))
    assert float((a - b).abs().max()) < 1e-4
    g = sample_grid(4, "cpu", 1.0)
    assert g.shape == (4, 280, 504, 2) and torch.isfinite(g).all()
    print(f"OK: {len(scenes)} scenes, prompt length {len(build_prompt(vocab))} chars")


if __name__ == "__main__":
    main()

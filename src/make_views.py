"""Build symlinked data folders in the layout the official Track B evaluator loads.

The official loader (evaluator_cli._load_dataset_with_real_folder) reads labels/<stem>.json,
real/<stem>.jpg and images/<stem>_sim.png. The released photos are named real/<stem>_real.jpg
and share labels with their Blender twins, so each view links only the images it should score:

  data/views/fold{k}   real photos of CV fold k + the 250 sim_val renders
  data/views/heldout   all 60 real photos + the 250 sim_val renders (sim-only model, Qwen reference)
  data/views/smoke     3 photos + 3 renders (quick checks)

Scoring real and synthetic scenes in one run mirrors the final evaluation, whose prompt
vocabulary is built from a mixed real + synthetic set.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carla_isu.data import DATA, load_scenes, make_splits  # noqa: E402

VIEWS = DATA / "views"


def build(name: str, keys: list[str], by_key: dict) -> None:
    root = VIEWS / name
    if root.exists():
        shutil.rmtree(root)
    for sub in ("labels", "real", "images"):
        (root / sub).mkdir(parents=True)
    for key in keys:
        scene = by_key[key]
        label = root / "labels" / f"{scene.stem}.json"
        if not label.exists():
            label.write_text(json.dumps(scene.label, indent=2))
        if scene.domain == "real":
            (root / "real" / f"{scene.stem}_real.jpg").symlink_to(scene.image)  # dataset naming
        else:
            (root / "images" / f"{scene.stem}_sim.png").symlink_to(scene.image)
    print(f"{name}: {len(keys)} scenes")


def main():
    scenes = load_scenes()
    by_key = {s.key: s for s in scenes}
    splits = make_splits(scenes)
    (DATA / "splits.json").write_text(json.dumps(splits, indent=1))
    for k, fold in enumerate(splits["real_folds"]):
        build(f"fold{k}", fold + splits["sim_val"], by_key)
    real_all = sorted(k for fold in splits["real_folds"] for k in fold)
    build("heldout", real_all + splits["sim_val"], by_key)
    build("smoke", real_all[:3] + splits["sim_val"][:3], by_key)


if __name__ == "__main__":
    main()

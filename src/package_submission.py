"""Assemble submission/carla: shared code from src/carla_isu plus the chosen checkpoints.

  python -I src/package_submission.py [--tta "1,0,0;0.92,0,0"] runs/final_v3/model.pt [more checkpoints ...]

Writes submission/carla/{carla_isu/, weights/, carla_config.json, MANIFEST.txt}; system.py, Dockerfile and
requirements.txt are maintained in place. carla_config.json holds the test-time augmentation warps
(zoom, tx, ty) and the fallback answers (most frequent training value per feature, from the allowed data
only). Checks the 2 GB limit and that there are no symlinks.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "carla"
LIMIT = 2000 * 1024 * 1024


def fallback_answers() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from carla_isu.data import FEATURES, load_scenes
    counts = {f: Counter() for f in FEATURES}
    for scene in load_scenes():  # allowed data only (withheld photos and twins are never loaded)
        for f in FEATURES:
            if scene.label.get(f) is not None:
                counts[f][str(scene.label[f]).strip().upper()] += 1
    return {f: c.most_common(1)[0][0] for f, c in counts.items() if c}


def main(args: list[str]) -> None:
    tta = [[1.0, 0.0, 0.0]]
    if args[:1] == ["--tta"]:
        tta = [[float(v) for v in item.split(",")] for item in args[1].split(";")]
        args = args[2:]
    weights = args
    if not weights:
        sys.exit("usage: package_submission.py [--tta 'z,tx,ty;...'] <model.pt> [...]")
    pkg = SUB / "carla_isu"
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    for name in ("__init__.py", "model.py", "augment.py", "frozen.py"):
        shutil.copy2(ROOT / "src" / "carla_isu" / name, pkg / name)
    wdir = SUB / "weights"
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir()
    for i, w in enumerate(weights):
        run = Path(w).resolve().parent.name
        shutil.copy2(w, wdir / f"{i:02d}_{run}.pt")
    (SUB / "carla_config.json").write_text(json.dumps({"tta": tta, "fallback": fallback_answers()}, indent=1))
    files = sorted(p for p in SUB.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store")
    if any(p.is_symlink() for p in SUB.rglob("*")):
        sys.exit("symlinks are not allowed in the submission")
    total = sum(p.stat().st_size for p in files)
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.stat().st_size:>12d}  {p.relative_to(SUB)}"
             for p in files if p.name != "MANIFEST.txt"]
    (SUB / "MANIFEST.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"total {total / 1024**2:.1f} MB (limit 2000 MB)")
    if total > LIMIT:
        sys.exit("submission exceeds 2 GB")


if __name__ == "__main__":
    main(sys.argv[1:])

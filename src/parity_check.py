"""Run the packaged submission exactly as the official Docker command does (only /submission and
track_b on sys.path) and save the report. Used with .venv-parity (the Docker base's versions).

  .venv-parity/bin/python -I src/parity_check.py <view> <device> <out.json>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "submission" / "carla"), str(ROOT / "upstream" / "starterkit" / "track_b")]
import contextlib  # noqa: E402

from evaluator_cli import EvaluatorTrackB  # noqa: E402
from system import create_system  # noqa: E402

view, device, out = sys.argv[1], sys.argv[2], sys.argv[3]
with open(Path(out).with_suffix(".log"), "w") as log, contextlib.redirect_stdout(log):
    report = EvaluatorTrackB(data_dir=ROOT / "data" / "views" / view, isu_system=create_system(device),
                             output_path=Path(out)).evaluate()
m = report["metrics"]
print(f"{view} {device}: acc {m['accuracy']:.4f} exact {m['scene_exact_match']:.4f} "
      f"latency {m['latency_seconds_mean'] * 1000:.1f} ms/scene, n={m['scenes']}")

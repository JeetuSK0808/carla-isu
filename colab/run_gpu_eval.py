"""GPU end-to-end test of the packaged Carla submission (run in Colab by ISU_Carla_GPU_test.ipynb).

Mirrors the official Track B run: only the submission folder and the starter kit's track_b/ on sys.path,
create_system("cuda"), set_prompt, predict per image. Steps: (1) preflight on sample_00000 (photo +
render), (2) the official EvaluatorTrackB on the downloaded public scenes, (3) agreement of every GPU
answer with the CPU reference made on the Mac with the same files (reference_cpu.json).
"""
import argparse
import json
import platform
import shutil
import statistics
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--submission", required=True)
ap.add_argument("--starterkit", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--reference", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--allow-cpu", action="store_true", help="local dry run without a GPU")
args = ap.parse_args()
sys.path[:0] = [args.submission, str(Path(args.starterkit) / "track_b")]

import torch  # noqa: E402

from evaluator_cli import EvaluatorTrackB  # noqa: E402
from system import create_system  # noqa: E402

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
assert torch.cuda.is_available() or args.allow_cpu, "no CUDA GPU: Runtime > Change runtime type > T4 GPU"
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU dry run)"
print("GPU:", gpu, "| torch", torch.__version__, "| python", platform.python_version())

started = time.perf_counter()
system = create_system("cuda")
print(f"create_system('cuda'): {time.perf_counter() - started:.1f} s (includes 3 warm-up predictions)")

# (1) preflight: sample_00000 only, as the organisers' runner does before the evaluation
pre = out / "preflight_data"
shutil.rmtree(pre, ignore_errors=True)
for sub in ("labels", "real", "images"):
    (pre / sub).mkdir(parents=True)
data = Path(args.data)
shutil.copy(data / "labels" / "sample_00000.json", pre / "labels")
shutil.copy(data / "real" / "sample_00000_real.jpg", pre / "real")
shutil.copy(data / "images" / "sample_00000_sim.png", pre / "images")
preflight = EvaluatorTrackB(data_dir=pre, isu_system=system, output_path=out / "preflight.json").evaluate()
answered = [sum(1 for v in r["prediction"].values() if v is not None) for r in preflight["predictions"]]
print("PREFLIGHT:", "PASS" if all(a > 0 for a in answered) else "FAIL", "answered features per image:", answered)

# (2) official evaluator on the public scenes
report = EvaluatorTrackB(data_dir=data, isu_system=system, output_path=out / "report.json").evaluate()
rows = report["predictions"]
lat = [r["inference_seconds"] * 1000 for r in rows]

# (3) agreement with the CPU reference (same packaged system, fp32 on the Mac)
ref = json.loads(Path(args.reference).read_text())
same = total = 0
mismatches = []
for r in rows:
    expected = ref.get(r["image"])
    if expected is None:
        continue
    for k, v in expected.items():
        total += 1
        if r["prediction"].get(k) == v:
            same += 1
        else:
            mismatches.append((r["image"], k, v, r["prediction"].get(k)))
m = report["metrics"]
summary = {
    "gpu": gpu, "torch": torch.__version__,
    "preflight_pass": all(a > 0 for a in answered),
    "scenes": m["scenes"], "accuracy": m["accuracy"], "scene_exact_match": m["scene_exact_match"],
    "latency_ms_mean": statistics.mean(lat), "latency_ms_median": statistics.median(lat),
    "cpu_reference_agreement": same / max(total, 1), "answers_compared": total, "mismatches": mismatches[:20],
}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("\n==== SUMMARY (paste this back) ====")
print(json.dumps(summary, indent=2))

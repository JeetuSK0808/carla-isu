"""Run the official Track B evaluator (EvaluatorTrackB) on a data view and summarise it.

  python -I src/evaluate_official.py --view heldout --system carla --weights runs/x/model.pt --out reports/x.json
  python -I src/evaluate_official.py --view heldout --system qwen --device mps --out reports/qwen.json

The official report is written unchanged; <out>.summary.json adds metrics split by domain
(real photos vs renders), per-feature accuracy and 95% bootstrap CIs over scenes.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# src first, so runs are scored with the current shared code (the packaged copy is checked separately)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "submission" / "carla"), str(ROOT / "upstream" / "starterkit" / "track_b")]


def summarise(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    if not rows:
        return {}
    rng = np.random.default_rng(seed)
    correct = np.array([sum(r["feature_matches"].values()) for r in rows], float)
    evaluated = np.array([len(r["feature_matches"]) for r in rows], float)
    exact = np.array([r["all_features_match"] for r in rows], float)
    rate = correct / np.maximum(evaluated, 1)
    idx = rng.integers(0, len(rows), size=(n_boot, len(rows)))

    def ci(values):
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    per_feature = {}
    for r in rows:
        for k, m in r["feature_matches"].items():
            c, n = per_feature.get(k, (0, 0))
            per_feature[k] = (c + m, n + 1)
    return {
        "scenes": len(rows),
        "accuracy": float(correct.sum() / evaluated.sum()),
        "accuracy_ci95": ci(correct[idx].sum(1) / evaluated[idx].sum(1)),
        "feature_match_rate_mean": float(rate.mean()),
        "scene_exact_match": float(exact.mean()),
        "scene_exact_match_ci95": ci(exact[idx].mean(1)),
        "correct_features": int(correct.sum()),
        "evaluated_features": int(evaluated.sum()),
        "latency_seconds_mean": float(np.mean([r["inference_seconds"] for r in rows])),
        "per_feature_accuracy": {k: {"accuracy": c / n, "evaluated": n} for k, (c, n) in sorted(per_feature.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True)
    ap.add_argument("--system", choices=("carla", "qwen", "qwen-described"), default="carla")
    ap.add_argument("--weights", nargs="*", default=None, help="ViT-S checkpoints; give the flag with no paths for none")
    ap.add_argument("--config", default=None, help="JSON file with the system config (tta, frozen); default: the packaged one")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quiet", action="store_true", help="hide the evaluator's per-scene prints")
    args = ap.parse_args()

    from evaluator_cli import EvaluatorTrackB, QwenISUSystem
    if args.system == "qwen":
        system = QwenISUSystem(device=args.device)
    elif args.system == "qwen-described":
        from qwen_variants import QwenDescribedSystem
        system = QwenDescribedSystem(device=args.device)
    else:
        from system import CarlaISUSystem
        config = json.loads(Path(args.config).read_text()) if args.config else None
        system = CarlaISUSystem(args.device, None if args.weights is None else [Path(w) for w in args.weights], config=config)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    evaluator = EvaluatorTrackB(data_dir=ROOT / "data" / "views" / args.view, isu_system=system,
                                output_path=out, team_name="carla")
    sink = open(out.with_suffix(".evaluator.log"), "w") if args.quiet else contextlib.nullcontext()
    with sink as handle, (contextlib.redirect_stdout(handle) if args.quiet else contextlib.nullcontext()):
        report = evaluator.evaluate()
    rows = report["predictions"]
    real = [r for r in rows if not r["image"].endswith("_sim")]
    sim = [r for r in rows if r["image"].endswith("_sim")]
    summary = {"system": system.name(), "view": args.view, "official_metrics": {
        k: v for k, v in report["metrics"].items() if k != "unique_values"},
        "all": summarise(rows), "real": summarise(real), "synthetic": summarise(sim)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    for part in ("all", "real", "synthetic"):
        s = summary[part]
        if s:
            print(f"{part:9s} n={s['scenes']:4d} acc={s['accuracy']:.4f} {np.round(s['accuracy_ci95'], 4).tolist()} "
                  f"exact={s['scene_exact_match']:.4f} {np.round(s['scene_exact_match_ci95'], 4).tolist()} "
                  f"lat={s['latency_seconds_mean'] * 1000:.1f} ms")


if __name__ == "__main__":
    main()

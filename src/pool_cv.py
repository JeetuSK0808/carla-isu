"""Pool the out-of-fold official-evaluator rows of the 5 CV folds into one summary.

  python -I src/pool_cv.py <tag>  -> reports/cv_<tag>.summary.json (+ printed table)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_official import summarise  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
tag = sys.argv[1]
real, sim_by_fold = [], []
for k in range(5):
    report = json.loads((ROOT / "reports" / f"fold{k}_{tag}.json").read_text())
    real += [r for r in report["predictions"] if not r["image"].endswith("_sim")]
    sim_by_fold.append(summarise([r for r in report["predictions"] if r["image"].endswith("_sim")]))
pooled = {"real_out_of_fold": summarise(real),
          "synthetic_per_fold": [{k: s[k] for k in ("scenes", "accuracy", "scene_exact_match")} for s in sim_by_fold]}
# v2 has no sim-only run of its own: simonly_v1 already excluded every photo and all 60 twins, so its
# rows re-scored on the 30 public photos (simonly_v1_public) are the compliant renders-only comparison.
simonly_path = ROOT / "reports" / f"simonly_{tag}.summary.json"
if not simonly_path.exists():
    simonly_path = ROOT / "reports" / "simonly_v1_public.summary.json"
pooled["simonly_source"] = simonly_path.name
simonly = json.loads(simonly_path.read_text())
pooled["simonly_real"] = simonly["real"]
pooled["simonly_synthetic"] = simonly["synthetic"]
(ROOT / "reports" / f"cv_{tag}.summary.json").write_text(json.dumps(pooled, indent=2))
r, s = pooled["real_out_of_fold"], pooled["simonly_real"]
print(f"real OOF (5-fold, n={r['scenes']}): acc {r['accuracy']:.4f} {[round(x, 4) for x in r['accuracy_ci95']]} "
      f"exact {r['scene_exact_match']:.4f} {[round(x, 4) for x in r['scene_exact_match_ci95']]} "
      f"mean match rate {r['feature_match_rate_mean']:.4f} ({r['correct_features']}/{r['evaluated_features']})")
print(f"sim-only on real (n={s['scenes']}): acc {s['accuracy']:.4f} {[round(x, 4) for x in s['accuracy_ci95']]} "
      f"exact {s['scene_exact_match']:.4f} ({s['correct_features']}/{s['evaluated_features']})")
print("synthetic per fold:", [(f["accuracy"], f["scene_exact_match"]) for f in pooled["synthetic_per_fold"]])
print(f"{'feature':36s} {'CV real':>8s} {'sim-only':>8s}  n")
for f, v in r["per_feature_accuracy"].items():
    print(f"{f:36s} {v['accuracy']:8.3f} {s['per_feature_accuracy'].get(f, {}).get('accuracy', float('nan')):8.3f}  {v['evaluated']}")

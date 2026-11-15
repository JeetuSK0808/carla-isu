"""Re-score existing official reports on the 30 public photos only (sample_00000-00029) + the 250 renders.

Rows of the withheld photos (sample_00030-00059) are dropped. The prompt vocabulary of the 280-scene public
view equals that of the earlier 310-scene view (checked below), so the kept rows are exactly what a rerun on the
public view would give (same prompt, same inputs, greedy decoding).
  python -I src/rescore_public.py simonly_v1 qwen_heldout qwen-described_heldout
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "upstream" / "starterkit" / "track_b")]
from evaluate_official import summarise  # noqa: E402
from track_b_evaluator import DEFAULT_IGNORED_FEATURES, build_vocabulary  # noqa: E402


def stem_index(image: str) -> int:
    return int(image.replace("_sim", "").split("_")[1])


notes = []
for name in sys.argv[1:]:
    report = json.loads((ROOT / "reports" / f"{name}.json").read_text())
    rows = report["predictions"]
    keep = [r for r in rows if r["image"].endswith("_sim") or stem_index(r["image"]) < 30]
    labels_all = [(r["image"], None, json.loads(Path(ROOT / "data/hf-main/labels" / f"{r['image'].replace('_sim', '')}.json").read_text())) for r in rows]
    labels_keep = [x for x, r in zip(labels_all, rows) if r in keep]
    same_vocab = build_vocabulary(labels_all, DEFAULT_IGNORED_FEATURES) == build_vocabulary(labels_keep, DEFAULT_IGNORED_FEATURES)
    real = [r for r in keep if not r["image"].endswith("_sim")]
    sim = [r for r in keep if r["image"].endswith("_sim")]
    summary = {"source_report": f"{name}.json", "dropped_withheld_rows": len(rows) - len(keep),
               "vocabulary_unchanged": same_vocab, "all": summarise(keep), "real": summarise(real), "synthetic": summarise(sim)}
    (ROOT / "reports" / f"{name}_public.summary.json").write_text(json.dumps(summary, indent=2))
    r_, s_ = summary["real"], summary["synthetic"]
    line = (f"{name}: public photos n={r_['scenes']} acc {r_['accuracy']:.3f} {[round(x, 3) for x in r_['accuracy_ci95']]} "
            f"exact {r_['scene_exact_match']:.3f} ({r_['correct_features']}/{r_['evaluated_features']}); renders n={s_['scenes']} "
            f"acc {s_['accuracy']:.3f} exact {s_['scene_exact_match']:.3f}; vocabulary unchanged: {same_vocab}; "
            f"latency {summary['all']['latency_seconds_mean'] * 1000:.0f} ms")
    print(line)
    notes.append(line)
(ROOT / "reports" / "v2_notes.md").write_text(
    "# Re-scoring on the 30 public photos (24 Oct 2026)\n\n"
    "Rule (site FAQ since 22 Oct, commit da969c3): only photos sample_00000-00029 may be used; sample_00030-00059 are the\n"
    "withheld Track B test photos. v1 models trained on all 60 photos and are withdrawn. Clean numbers:\n\n"
    + "\n".join(f"- {n}" for n in notes) + "\n")

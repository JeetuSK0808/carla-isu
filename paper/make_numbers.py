"""Write paper/numbers.tex: every number in the paper, read from reports/, logs/ and the packaged submission.

  .venv/bin/python -I paper/make_numbers.py [--tag v3]      (then: tectonic paper/main.tex)

TAG picks the model generation the paper reports (v3 now; a later generation swaps in by changing the tag).
Tag-dependent sources, all from runs that use only the public photos sample_00000-00029:
  reports/fold{0..4}_TAG.json            CV over the 30 public photos (pooled out of fold here) + held-out renders
  reports/simonly_TAG.json               renders-only model (no photo in training); falls back to the newest tag
  reports/qwen_heldout_TAG.json/.summary organisers' Qwen2.5-VL-3B reference; falls back to the newest tag
  reports/robustness_fold{0..4}_TAG.json test-time corruptions, pooled over the five fold models
  reports/tta_TAG.json                   test-time-augmentation choice made by the fixed CV rule
  reports/parity_final_TAG_heldout_cpu.json   packaged ensemble run like the official command (CPU)
  colab/gpu_test_summary_*.json          newest GPU test of the packaged system
  logs/final_TAG.log, logs/fold0_TAG.log training-set sizes
  submission/carla/weights/*.pt, carla_config.json   the shipped ensemble and its TTA warps
  paper/leaderboard_carla.json           our official leaderboard entry and rank (paper/fetch_leaderboard.py)
Fixed sources (earlier generations, labelled as such in the paper):
  runs/pilot{1_attn,2_grid,3_crop}_v2/   design-step pilots (23 features)
  reports/qwen-described_heldout.json    described-prompt variant (23 features, public rows only)
  reports/revalidate_final_v2_newevaluator.summary.json  the 23-head v2 model under the 31-feature evaluator
Anything missing becomes a red placeholder, so the PDF always builds and shows what is still open.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# public release: facts taken from artefacts it cannot ship (the final checkpoint, the training logs, the weights),
# written by release/make_public_release.py from the same files; used only when those files are absent
META = json.loads((ROOT / "paper" / "release_meta.json").read_text()) if (ROOT / "paper" / "release_meta.json").exists() else {}
sys.path[:0] = [str(ROOT / "src")]
from carla_isu.data import FEATURES, GATES, encode, load_scenes, make_splits  # noqa: E402
from evaluate_official import summarise  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="v3", help="model generation whose reports fill the paper")
TAG = ap.parse_args().tag
REPORTS, OUT = ROOT / "reports", ROOT / "paper" / "numbers.tex"
PUBLIC = {f"sample_{i:05d}" for i in range(30)}
TODO = r"\todo{" + TAG + "}"
macros: dict[str, str] = {}
missing: list[str] = []


def put(name: str, value: str) -> None:
    assert re.fullmatch(r"[A-Za-z]+", name), name
    macros[name] = value


def f3(x: float) -> str:
    return f"{x:.3f}"


def facc(x: float) -> str:
    """Accuracy with a fourth decimal when it is close to (but below) 1, so near-perfect scores stay distinguishable."""
    return f"{x:.4f}" if 0.995 <= x < 1 else f"{x:.3f}"


def ci(pair) -> str:
    return f"[{pair[0]:.3f}, {pair[1]:.3f}]"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def cnt(a: int, b: int) -> str:
    return f"{thousands(a)}/{thousands(b)}"


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def need(path: Path):
    data = load(path)
    if data is None:
        missing.append(str(path.relative_to(ROOT)))
    return data


def newest(stem: str, suffix: str) -> Path:
    """reports/<stem>_<TAG><suffix> if it exists, else the newest generation that has it (Qwen and renders-only
    are not re-run for a generation that keeps the evaluator and the recipe)."""
    own = REPORTS / f"{stem}_{TAG}{suffix}"
    if own.exists():
        return own
    pattern = re.compile(rf"^{re.escape(stem)}_v(\d+){re.escape(suffix)}$")
    found = sorted((p for p in REPORTS.iterdir() if pattern.match(p.name)), key=lambda p: int(pattern.match(p.name).group(1)))
    return found[-1] if found else own


def fmt_lat(sec: float) -> str:
    return f"{sec:.1f}\\,s" if sec >= 1 else f"{sec * 1000:.0f}\\,ms"


def median_latency(rows) -> float:
    return float(np.median([r["inference_seconds"] for r in rows]))


def split_rows(rows):
    real = [r for r in rows if not r["image"].endswith("_sim")]
    assert all(r["image"] in PUBLIC for r in real), "a report scored a withheld photo"
    return real, [r for r in rows if r["image"].endswith("_sim")]


def system_block(prefix: str, rows) -> dict:
    real, sim = split_rows(rows)
    out = {"real": summarise(real), "synthetic": summarise(sim), "rows": rows}
    for part, tag in (("real", "Photo"), ("synthetic", "Render")):
        x = out[part]
        put(f"{prefix}{tag}Acc", facc(x["accuracy"]))
        put(f"{prefix}{tag}CI", ci(x["accuracy_ci95"]))
        put(f"{prefix}{tag}Count", cnt(x["correct_features"], x["evaluated_features"]))
        put(f"{prefix}{tag}Exact", f3(x["scene_exact_match"]))
        put(f"{prefix}{tag}ExactCI", ci(x["scene_exact_match_ci95"]))
    put(f"{prefix}Lat", fmt_lat(median_latency(rows)))
    return out


put("Tag", TAG)
put("NumFeatures", f"{len(FEATURES)}")
put("NumGated", f"{len(GATES)}")
WORDS = {"driver_gender": "the driver's gender", "driver_tshirt_color": "the driver's shirt colour",
         "driver_emotion": "the driver's emotion", "driver_phone": "the driver's phone use",
         "driver_safety_belt": "the driver's belt", "passenger_codriver": "co-driver occupancy",
         "suitcase": "the suitcase", "suitcase_color": "suitcase colour", "suitcase_location": "suitcase location",
         "suitcase_pose": "suitcase pose", "baby": "the baby", "baby_seat": "the child seat",
         "baby_seat_orientation": "child-seat orientation", "colabottle_codriver_seat": "the cola bottle",
         "colacan_codriver_seat": "the cola can", "phone_codriver_seat": "the phone on the co-driver seat",
         "phone_codriver_seat_color": "that phone's colour", "passenger_rear_seat_left": "rear-left occupancy",
         "passenger_rear_seat_right": "rear-right occupancy",
         "passenger_rear_right_emotion": "the rear-right passenger's emotion",
         "passenger_rear_left_emotion": "the rear-left passenger's emotion"}
ckpt = ROOT / "runs" / f"final_{TAG}" / "model.pt"
if ckpt.exists():
    import torch
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
    put("ParamsM", f"{sum(v.numel() for v in sd.values() if v.is_floating_point()) / 1e6:.1f}")
    put("ReadoutM", f"{sum(v.numel() for k, v in sd.items() if not k.startswith('backbone.')) / 1e6:.1f}")
else:
    if "ParamsM" not in META:
        missing.append(str(ckpt.relative_to(ROOT)))
    put("ParamsM", META.get("ParamsM", TODO))
    put("ReadoutM", META.get("ReadoutM", TODO))
put("PhotoScenes", "30")

# ---------------------------------------------------------------- reference and renders-only model
qwen_path, simo_path = newest("qwen_heldout", ".json"), newest("simonly", ".json")
qwen_rep, simo_rep = need(qwen_path), need(simo_path)
qwen = system_block("Qwen", qwen_rep["predictions"]) if qwen_rep else None
simo = system_block("Simo", simo_rep["predictions"]) if simo_rep else None
if qwen:
    rows = qwen_rep["predictions"]
    put("QwenAnswers", thousands(sum(len(r["prediction"]) for r in rows)))
    put("QwenListAnswers", f"{sum(isinstance(v, list) for r in rows for v in r['prediction'].values())}")
    put("QwenUnparsed", f"{sum(not r['prediction'] for r in rows)}")
    put("CleanScenes", f"{len(rows)}")
if simo:
    put("PhotoFeatures", f"{simo['real']['evaluated_features']}")
    put("RenderFeatures", thousands(simo["synthetic"]["evaluated_features"]))

# described-prompt variant: measured once, on the 23-feature evaluator (public rows only). Its generation log was
# deleted with the withheld files on 30 Oct; on 25 Oct it showed that every reply that fails to parse was cut off at
# the 512-token cap (no <|im_end|>), so failed parses are counted here.
rep = load(REPORTS / "qwen-described_heldout.json")
if rep:
    rows = [r for r in rep["predictions"] if r["image"].endswith("_sim") or r["image"] in PUBLIC]
    put("QdescTruncated", f"{sum(not r['prediction'] for r in rows)}")
    put("QdescScenes", f"{len(rows)}")
else:
    put("QdescTruncated", TODO)
    put("QdescScenes", TODO)

# the 23-head v2 model under the 31-feature evaluator (trained on these scenes: shows the missing heads only)
v2new = load(REPORTS / "revalidate_final_v2_newevaluator.summary.json")
put("VtwoNewEvalAcc", f3(v2new["all"]["accuracy"]) if v2new else TODO)

# what the photos contain: features constant across the 30 public photos (masked on photos in training)
photos = [s for s in load_scenes() if s.domain == "real"]
targets = np.array([encode(s.label) for s in photos])
constant = [FEATURES[j] for j in range(len(FEATURES)) if len({v for v in targets[:, j] if v >= 0}) <= 1]
put("MaskedOnPhotos", f"{len(constant)}")

# training-set sizes, read from the training logs
for name, macro in ((f"final_{TAG}", "Final"), (f"fold0_{TAG}", "Fold")):
    path = ROOT / "logs" / f"{name}.log"
    m = re.search(r"^train: (\d+) sim \+ (\d+) real", path.read_text(), re.M) if path.exists() else None
    sizes = (int(m.group(1)), int(m.group(2))) if m else META.get("train_sizes", {}).get(name)
    put(f"{macro}TrainRenders", thousands(int(sizes[0])) if sizes else TODO)
    put(f"{macro}TrainPhotos", f"{sizes[1]}" if sizes else TODO)

# ---------------------------------------------------------------- cross-validation of the submitted recipe
folds = [need(REPORTS / f"fold{k}_{TAG}.json") for k in range(5)]
cv, lat_med = None, {}
if all(folds):
    rows_all = [r for f in folds for r in f["predictions"]]
    real, _ = split_rows(rows_all)
    assert sorted(r["image"] for r in real) == sorted(PUBLIC), "the folds do not cover the 30 public photos once"
    cv = summarise(real)
    sims = [summarise(split_rows(f["predictions"])[1]) for f in folds]
    put("CarlaPhotoAcc", f3(cv["accuracy"]))
    put("CarlaPhotoCI", ci(cv["accuracy_ci95"]))
    put("CarlaPhotoCount", cnt(cv["correct_features"], cv["evaluated_features"]))
    put("CarlaPhotoExact", f3(cv["scene_exact_match"]))
    put("CarlaPhotoExactCI", ci(cv["scene_exact_match_ci95"]))

    def span(values, digits):
        lo, hi = min(values), max(values)
        return f"{lo:.{digits}f}" if f"{lo:.{digits}f}" == f"{hi:.{digits}f}" else f"{lo:.{digits}f}--{hi:.{digits}f}"

    put("CarlaRenderAcc", span([s["accuracy"] for s in sims], 4))
    put("CarlaRenderExact", span([s["scene_exact_match"] for s in sims], 3))
    put("CarlaLat", fmt_lat(median_latency(rows_all)))
    lat_med["Carla"] = median_latency(rows_all)
    # render errors: which features, how many distinct scenes, and whether those scenes hide a face
    err_feat, err_scenes = {}, set()
    for r in rows_all:
        if r["image"].endswith("_sim"):
            for k, ok in r["feature_matches"].items():
                if not ok:
                    err_feat[k] = err_feat.get(k, 0) + 1
                    err_scenes.add(r["image"])
    labels = {s.stem: s.label for s in load_scenes() if s.domain == "sim"}
    occluded = all(labels[x[:-4]].get("suitcase") == "YES" or labels[x[:-4]].get("baby_seat") == "YES"
                   for x in err_scenes)
    put("RenderErrFeatures", ", ".join(WORDS.get(k, f"\\feat{{{k.replace('_', chr(92) + '_')}}}") for k in sorted(err_feat))
        or "none")
    put("RenderErrCount", f"{sum(err_feat.values())}")
    put("RenderErrScenes", f"{len(err_scenes)}")
    put("RenderErrOccluded", "each of them holds a suitcase or a child seat that can hide that face" if occluded and err_scenes
        else "\\todo{check the failing render scenes}")
    # remaining photo errors, in words
    errors: dict[str, int] = {}
    for r in real:
        for k, ok in r["feature_matches"].items():
            if not ok:
                errors[k] = errors.get(k, 0) + 1
    words = {"driver_emotion": "the driver's emotion", "driver_phone": "phone use", "driver_safety_belt": "the belt",
             "driver_gender": "gender", "driver_tshirt_color": "shirt colour"}
    parts = [f"{v} on {words.get(k, chr(92) + 'texttt{' + k.replace('_', chr(92) + '_') + '}')}"
             for k, v in sorted(errors.items(), key=lambda kv: (-kv[1], kv[0]))]
    put("CarlaPhotoErrors", f"{sum(errors.values())}")
    put("CarlaPhotoErrorWords", (", ".join(parts[:-1]) + " and " + parts[-1]) if len(parts) > 1 else (parts[0] if parts else "none"))
    put("CarlaPhotoErrorFeatureCount", f"{len(errors)}")
    # paired scene bootstrap over the 30 photos: CV minus the renders-only model
    if simo:
        b_rows = {r["image"]: r for r in split_rows(simo["rows"])[0]}
        stems = sorted(r["image"] for r in real)
        a_rows = {r["image"]: r for r in real}
        assert all(len(b_rows[x]["feature_matches"]) == len(a_rows[x]["feature_matches"]) for x in stems)
        c_a = np.array([sum(a_rows[x]["feature_matches"].values()) for x in stems], float)
        c_b = np.array([sum(b_rows[x]["feature_matches"].values()) for x in stems], float)
        n_f = np.array([len(a_rows[x]["feature_matches"]) for x in stems], float)
        e_a = np.array([a_rows[x]["all_features_match"] for x in stems], float)
        e_b = np.array([b_rows[x]["all_features_match"] for x in stems], float)
        idx = np.random.default_rng(0).integers(0, len(stems), size=(2000, len(stems)))
        d_acc = (c_a[idx].sum(1) - c_b[idx].sum(1)) / n_f[idx].sum(1)
        d_ex = e_a[idx].mean(1) - e_b[idx].mean(1)
        put("PhotoGainPts", f"{(c_a.sum() - c_b.sum()) / n_f.sum() * 100:.1f}")
        put("PhotoGainCI", f"[{np.percentile(d_acc, 2.5) * 100:+.1f}, {np.percentile(d_acc, 97.5) * 100:+.1f}]")
        put("ExactGainPts", f"{(e_a.mean() - e_b.mean()) * 100:.1f}")
        put("ExactGainCI", f"[{np.percentile(d_ex, 2.5) * 100:+.1f}, {np.percentile(d_ex, 97.5) * 100:+.1f}]")
else:
    for k in ("PhotoAcc", "PhotoCI", "PhotoCount", "PhotoExact", "PhotoExactCI", "RenderAcc", "RenderExact", "Lat",
              "PhotoErrors", "PhotoErrorWords", "PhotoErrorFeatureCount"):
        put(f"Carla{k}", TODO)
    for k in ("RenderErrFeatures", "RenderErrCount", "RenderErrScenes", "RenderErrOccluded"):
        put(k, TODO)
for k in ("PhotoGainPts", "PhotoGainCI", "ExactGainPts", "ExactGainCI"):
    macros.setdefault(k, TODO)
if simo:
    lat_med["Simo"] = median_latency(simo["rows"])
if qwen:
    lat_med["Qwen"] = median_latency(qwen["rows"])

# per-feature accuracy on the photos (Table II): named rows + the rest pooled
ROWS = ("driver_gender", "driver_emotion", "driver_phone", "driver_safety_belt", "passenger_codriver", "suitcase",
        "suitcase_color", "suitcase_pose", "baby", "baby_seat_orientation")


def per_feature(pf: dict | None, prefix: str) -> None:
    for i, feat in enumerate(ROWS):
        tag = chr(65 + i)
        put(f"{prefix}Feat{tag}", f3(pf[feat]["accuracy"]) if pf and feat in pf else TODO)
        put(f"{prefix}Err{tag}", f"{round(pf[feat]['evaluated'] * (1 - pf[feat]['accuracy']))}" if pf and feat in pf else TODO)
    if pf:
        rest = [v for k, v in pf.items() if k not in ROWS]
        put(f"{prefix}FeatRest", f3(sum(v["accuracy"] * v["evaluated"] for v in rest) / sum(v["evaluated"] for v in rest)))
        put("FeatRestN", f"{sum(v['evaluated'] for v in rest)}")
        put("FeatRestK", f"{len(rest)}")
        for i, feat in enumerate(ROWS):
            put(f"FeatN{chr(65 + i)}", f"{pf[feat]['evaluated']}")
    else:
        put(f"{prefix}FeatRest", TODO)


per_feature(qwen["real"]["per_feature_accuracy"] if qwen else None, "Qwen")
if qwen:  # the reference's three weakest features on the photos, in words
    weak = sorted(qwen["real"]["per_feature_accuracy"].items(), key=lambda kv: kv[1]["accuracy"])[:3]
    put("QwenWeakest", ", ".join(f"{WORDS.get(k, k)} ({v['accuracy']:.3f})" for k, v in weak[:2])
        + f" and {WORDS.get(weak[2][0], weak[2][0])} ({weak[2][1]['accuracy']:.3f})")
else:
    put("QwenWeakest", TODO)
per_feature(cv["per_feature_accuracy"] if cv else None, "Carla")
per_feature(simo["real"]["per_feature_accuracy"] if simo else None, "Simo")

# ---------------------------------------------------------------- the shipped system: ensemble + TTA
weights = sorted((ROOT / "submission" / "carla" / "weights").glob("*.pt"))
n_weights = len(weights) or META.get("weights", {}).get("count", 0)
w_bytes = sum(p.stat().st_size for p in weights) if weights else META.get("weights", {}).get("bytes", 0)
put("EnsembleModels", f"{n_weights}" if n_weights else TODO)
put("EnsembleMB", f"{w_bytes / 2**20:.0f}" if w_bytes else TODO)  # MiB
config = load(ROOT / "submission" / "carla" / "carla_config.json") or {}
warps = config.get("tta", [[1.0, 0.0, 0.0]])
put("TtaWarps", f"{len(warps)}")
put("Passes", f"{len(warps) * n_weights}" if n_weights else TODO)
shifts = sorted({(abs(w[1]), abs(w[2])) for w in warps if w[1] or w[2]})
# warp_grid offsets are in normalised coordinates (-1..1 across the image): half of them is the share of the frame
put("TtaShift", f"{shifts[0][0] / 2 * 100:g}\\% of the width and {shifts[0][1] / 2 * 100:g}\\% of the height" if len(shifts) == 1 else TODO)
tta = need(REPORTS / f"tta_{TAG}.json")
if tta:
    res, chosen = tta["results"], tta["chosen"]
    put("TtaSets", f"{len(res)}")
    put("TtaChosenAcc", f"{res[chosen]['pooled_accuracy']:.5f}")
    put("TtaIdentityAcc", f"{res['identity']['pooled_accuracy']:.5f}")
    d_sim = res[chosen]["counts"]["synthetic"][0] - res["identity"]["counts"]["synthetic"][0]
    d_real = res[chosen]["counts"]["real"][0] - res["identity"]["counts"]["real"][0]
    put("TtaRenderGain", f"{d_sim:+d}")
    put("TtaRenderTotal", thousands(res["identity"]["counts"]["synthetic"][1]))
    put("TtaPhotoGain", "no" if d_real == 0 else f"{d_real:+d}")
else:
    for k in ("TtaSets", "TtaChosenAcc", "TtaIdentityAcc", "TtaRenderGain", "TtaRenderTotal", "TtaPhotoGain"):
        put(k, TODO)

# packaged ensemble run the way the official Docker command runs it (CPU, base-image versions)
par = need(REPORTS / f"parity_final_{TAG}_heldout_cpu.json")
pm = par["metrics"] if par else None
put("CpuLat", fmt_lat(pm["latency_seconds_mean"]) if pm else TODO)
put("ParityScenes", f"{pm['scenes']}" if pm else TODO)
put("ParityCount", cnt(pm["correct_features"], pm["evaluated_features"]) if pm else TODO)
# newest GPU test of the packaged system
gpu_files = sorted((ROOT / "colab").glob("gpu_test_summary_*.json"))
gpu = load(gpu_files[-1]) if gpu_files else None
if gpu:
    g = gpu["summary"]
    put("GpuName", g["gpu"].replace("Tesla ", ""))
    put("GpuLat", fmt_lat(g["latency_ms_mean"] / 1000))
    put("GpuAgree", cnt(round(g["cpu_reference_agreement"] * g["answers_compared"]), g["answers_compared"]))
    put("GpuScenes", f"{g['scenes']}")
    put("GpuPreflight", "passed" if g["preflight_pass"] else "failed")
else:
    missing.append("colab/gpu_test_summary_*.json")
    for k in ("GpuName", "GpuLat", "GpuAgree", "GpuScenes", "GpuPreflight"):
        put(k, TODO)

# ---------------------------------------------------------------- robustness probe, pooled over the five fold models
CONDS = ("clean", "photometric_x1.0", "photometric_x1.5", "jpeg_q15", "blur_r3", "greyscale",
         "camera_shift_5pct_zoom0.9", "camera_zoom1.15")
NAMES = {"photometric_x1.0": "training-strength photometric changes",
         "photometric_x1.5": "photometric changes at 1.5 times training strength", "jpeg_q15": "JPEG quality 15",
         "blur_r3": "blur", "greyscale": "greyscale", "camera_shift_5pct_zoom0.9": "camera shift with zoom-out",
         "camera_zoom1.15": "zoom-in"}
rob = [need(REPORTS / f"robustness_fold{k}_{TAG}.json") for k in range(5)]
if all(rob):
    by_key = {s.key: s for s in load_scenes()}
    split = make_splits(list(by_key.values()))
    n_feat = [int(sum((np.array(encode(by_key[key].label)) >= 0).sum() for key in split["real_folds"][k])) for k in range(5)]
    rob_rows = []
    for i, cond in enumerate(CONDS):
        sim_acc = np.mean([r[cond]["sim"]["accuracy"] for r in rob])
        sim_ex = np.mean([r[cond]["sim"]["exact"] for r in rob])
        real_acc = sum(r[cond]["real"]["accuracy"] * n for r, n in zip(rob, n_feat)) / sum(n_feat)
        real_ex = sum(r[cond]["real"]["exact"] * r[cond]["real"]["n"] for r in rob) / sum(r[cond]["real"]["n"] for r in rob)
        put(f"Rob{chr(65 + i)}", f"{sim_acc:.4f} / {sim_ex:.3f} & {real_acc:.4f} / {real_ex:.3f}")
        rob_rows.append((cond, sim_acc, sim_ex, real_acc, real_ex))
    clean, rest = rob_rows[0], rob_rows[1:]
    worst = min(rest, key=lambda r: r[3])
    put("RobRenderMinAcc", f"{min(r[1] for r in rest):.3f}")
    put("RobRenderMinExact", f"{min(r[2] for r in rest):.3f}")
    put("RobPhotoWorst", NAMES[worst[0]])
    put("RobPhotoWorstAcc", f"{worst[3]:.3f}")
    put("RobPhotoWorstExact", f"{worst[4]:.3f}")
    put("RobPhotoMaxDropPts", f"{(clean[3] - worst[3]) * 100:.1f}")
    put("RobPhotoWorstExtraErrors", f"{round((clean[3] - worst[3]) * sum(n_feat))}")
else:
    for i in range(len(CONDS)):
        put(f"Rob{chr(65 + i)}", f"{TODO} & {TODO}")
    for k in ("RobRenderMinAcc", "RobRenderMinExact", "RobPhotoWorst", "RobPhotoWorstAcc", "RobPhotoWorstExact",
              "RobPhotoMaxDropPts", "RobPhotoWorstExtraErrors"):
        put(k, TODO)

# ---------------------------------------------------------------- design-step pilots (v2, 23 features; fixed)
PILOTS = ("pilot1_attn_v2", "pilot2_grid_v2", "pilot3_crop_v2")
for i, run in enumerate(PILOTS):
    path = ROOT / "runs" / run / "log.jsonl"
    last = json.loads(path.read_text().splitlines()[-1]) if path.exists() else None
    put(f"Pilot{chr(65 + i)}", f"{last['sim_val']['acc']:.3f} / {last['sim_val']['exact']:.3f} & {last['real']['acc']:.3f}"
        if last else r"\todo{pilot} & \todo{pilot}")


def pilot_feature_acc(run: str, feature: str):
    """Render (sim_val) accuracy of one feature from a pilot's saved probabilities, under the pilot's own
    23-feature head order (null labels skipped)."""
    path = ROOT / "runs" / run / "preds_sim_val.json"
    args = load(ROOT / "runs" / run / "args.json")
    ckpt_features = None
    model = ROOT / "runs" / run / "model.pt"
    if model.exists():
        import torch
        ckpt_features = torch.load(model, map_location="cpu", weights_only=True)["features"]
    elif (ROOT / "runs" / run / "features.json").exists():  # public release: the head order without the 45 MB checkpoint
        ckpt_features = json.loads((ROOT / "runs" / run / "features.json").read_text())
    if not path.exists() or ckpt_features is None or args is None:
        return None
    j, by_key = ckpt_features.index(feature), {s.key: s for s in load_scenes()}
    jj = FEATURES.index(feature)
    pairs = [(probs[j] >= 0.5, encode(by_key[key].label)[jj]) for key, probs in json.loads(path.read_text()).items()
             if key in by_key]
    pairs = [(yes, t) for yes, t in pairs if t >= 0]
    return sum(yes == (t == 1) for yes, t in pairs) / len(pairs), len(pairs)


grid_emo = pilot_feature_acc("pilot2_grid_v2", "passenger_rear_left_emotion")
crop_emo = pilot_feature_acc("pilot3_crop_v2", "passenger_rear_left_emotion")
put("PilotEmoGrid", f"{grid_emo[0]:.2f}" if grid_emo else r"\todo{pilot}")
put("PilotEmoCrop", f"{crop_emo[0]:.2f}" if crop_emo else r"\todo{pilot}")
put("PilotEmoN", f"{crop_emo[1]}" if crop_emo else r"\todo{pilot}")

# ---------------------------------------------------------------- official leaderboard result (paper/fetch_leaderboard.py)
# Only our own best scored entry and its rank are stored; the paper reports them and nothing is tuned on them.
lb = load(ROOT / "paper" / "leaderboard_carla.json")
if lb:
    e, m = lb["entry"], lb["entry"]["metrics"]
    when = datetime.fromisoformat(e["evaluated_at"])
    put("LbDate", f"{when.day} {when:%b}")  # the Evolution section gives the year once
    put("LbPR", f"\\#{e['pull_request']}")
    put("LbGpu", e["hardware"].replace("NVIDIA ", ""))
    put("LbAcc", f"{m['accuracy']:.4f}")
    put("LbCount", f"{thousands(m['correct_features'])} of {thousands(m['evaluated_features'])}")
    put("LbExact", f"{m['scene_exact_match']:.4f}".rstrip("0").rstrip("."))  # as the official PR comment prints it
    put("LbReal", f"{m['accuracy_real']:.4f}")
    put("LbRealExact", f"{m['scene_exact_match_real']:.4f}".rstrip("0").rstrip("."))  # as the official PR comment prints it
    put("LbRealScenes", f"{m['scenes_real']}")
    put("LbSynth", f"{m['accuracy_synthetic']:.4f}")
    put("LbSynthExact", f"{m['scene_exact_match_synthetic']:.4f}".rstrip("0").rstrip("."))  # as the official PR comment prints it
    put("LbSynthScenes", f"{m['scenes_synthetic']}")
    put("LbLat", fmt_lat(m["latency_seconds_mean"]))
    r = lb["rank"]
    put("LbRank", f"{r}{'th' if 10 <= r % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(r % 10, 'th')}")
    put("LbTeams", f"{lb['teams']}")
    words = "no one two three four five six seven eight nine ten".split()
    put("LbPerfect", words[lb["teams_at_1"]] if lb["teams_at_1"] < len(words) else f"{lb['teams_at_1']}")
else:
    missing.append("paper/leaderboard_carla.json")
    for k in ("LbDate", "LbPR", "LbGpu", "LbAcc", "LbCount", "LbExact", "LbReal", "LbRealExact", "LbRealScenes", "LbSynth",
              "LbSynthExact", "LbSynthScenes", "LbLat", "LbRank", "LbTeams", "LbPerfect"):
        put(k, r"\todo{leaderboard}")

# ---------------------------------------------------------------- write
ours = lat_med.get("Carla") or lat_med.get("Simo")
put("Speedup", f"{lat_med['Qwen'] / ours:.0f}" if lat_med.get("Qwen") and ours else TODO)
lines = [f"% Generated by paper/make_numbers.py --tag {TAG} -- do not edit by hand.",
         f"% Qwen: {qwen_path.name}; renders-only: {simo_path.name}",
         "% Missing sources: " + (", ".join(missing) if missing else "none")]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
OUT.write_text("\n".join(lines) + "\n")
print(f"wrote {OUT.relative_to(ROOT)} (tag {TAG}; Qwen {qwen_path.name}, renders-only {simo_path.name}): "
      f"{len(macros)} macros; missing: {missing or 'none'}")
print("features constant on the public photos:", constant)

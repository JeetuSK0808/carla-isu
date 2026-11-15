"""Probe: does a zero-shot face cue help driver_emotion on real photos? (inference only, no training)

For every held-out scene of each v3 fold model (its 6 public photos + the 250 held-out renders):
  ours   = the fold model's P(HAPPY) for driver_emotion (identity view, as in the CV reports)
  siglip = zero-shot google/siglip-base-patch16-224 (Apache-2.0) on a fixed driver-head crop,
           softmax over the prompts "a photo of a person smiling" / "a photo of a person with a serious face"
  fused  = equal-weight average of the two probabilities
Prompts, crop and fusion rule were fixed before any result was seen. Adopt only if fused gains >= 3 photos
on driver_emotion and keeps render driver_emotion accuracy >= 0.999.
  python -I src/probe_face_emotion.py v3 -> reports/probe_face_emotion_v3.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "submission" / "carla"), str(ROOT / "upstream" / "starterkit" / "track_b")]
from system import CarlaISUSystem  # noqa: E402
from track_b_evaluator import load_dataset  # noqa: E402
from transformers import AutoModel, AutoProcessor  # noqa: E402

FACE_BOX = (0.55, 0.12, 0.88, 0.55)          # driver head and shoulders, normalised (x0, y0, x1, y1)
PROMPTS = ["a photo of a person smiling", "a photo of a person with a serious face"]
SIGLIP = "google/siglip-base-patch16-224"


def main(tag):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(SIGLIP)
    siglip = AutoModel.from_pretrained(SIGLIP).to(device).eval()
    with torch.inference_mode():
        text = processor(text=PROMPTS, padding="max_length", return_tensors="pt").to(device)
        text_emb = siglip.get_text_features(**text)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    rows = []
    for k in range(5):
        system = CarlaISUSystem(device.type, [ROOT / "runs" / f"fold{k}_{tag}" / "model.pt"], config={})
        j = system.features.index("driver_emotion")
        for scene_id, path, label in load_dataset(ROOT / "data" / "views" / f"fold{k}", "both"):
            image = Image.open(path).convert("RGB")
            p_ours = system.probabilities(image)[j]
            w, h = image.size
            face = image.crop((FACE_BOX[0] * w, FACE_BOX[1] * h, FACE_BOX[2] * w, FACE_BOX[3] * h))
            with torch.inference_mode():
                pix = processor(images=face, return_tensors="pt")["pixel_values"].to(device)
                emb = siglip.get_image_features(pixel_values=pix)
                emb = emb / emb.norm(dim=-1, keepdim=True)
                logits = (emb @ text_emb.T) * siglip.logit_scale.exp() + siglip.logit_bias
                p_sig = float(torch.softmax(logits[0], dim=0)[0])
            rows.append({"fold": k, "scene": scene_id, "real": not scene_id.endswith("_sim"),
                         "label": label["driver_emotion"], "ours": p_ours, "siglip": p_sig})
        print(f"fold {k} done", flush=True)
    out = {"face_box": FACE_BOX, "prompts": PROMPTS, "rows": rows, "summary": {}}
    for domain in ("real", "synthetic"):
        sub = [r for r in rows if r["real"] == (domain == "real")]
        y = np.array([r["label"] == "HAPPY" for r in sub])
        for name in ("ours", "siglip", "fused"):
            p = np.array([r["ours"] if name == "ours" else r["siglip"] if name == "siglip" else (r["ours"] + r["siglip"]) / 2
                          for r in sub])
            correct = int(((p >= 0.5) == y).sum())
            out["summary"][f"{domain}_{name}"] = {"correct": correct, "n": len(sub), "accuracy": correct / len(sub)}
            print(f"{domain:9s} {name:6s} {correct}/{len(sub)} = {correct / len(sub):.4f}")
    (ROOT / "reports" / f"probe_face_emotion_{tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

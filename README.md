# Carla: per-feature read-outs for ISU-Challenge 2027 Track B

Team **Carla**'s system for Track B (perception robustness) of the [ISU-Challenge](https://isu-challenge.github.io) at
ICSE 2027. It answers the 31 Track B questions about one in-car camera image (occupancy, seat belts, gender, emotion,
clothing, phone use, objects) with one classifier pass. It does not prompt a vision-language model for JSON.

- Backbone: DINOv2 ViT-S/14 with registers (timm, Apache-2.0), fine-tuned end to end.
- Two views per image: the full frame, plus a higher-resolution crop of the rear seats and the driver's head.
- Read-out: one linear head per feature over a 5x9 grid of pooled patch tokens. The camera is fixed, so each head learns
  where to look.
- Training data: 6,030 Blender renders plus the 30 public real photos, with sim-to-real augmentation. Photo labels that never
  vary across the public photos are masked.
- Submitted system: 6 models (an all-data model and the 5 cross-validation models) x 3 slightly shifted copies of the image,
  with logits averaged.

## Results

| | accuracy | exact match |
|---|---|---|
| Official leaderboard, 13 Nov 2026 (30 withheld photos + 500 withheld renders, NVIDIA L4) | **0.9988** (10,736/10,749) | 0.975 |
| withheld real photos only | 0.9833 | 0.733 |
| withheld renders only | 0.9995 | 0.990 |
| Single model, 5-fold CV on the 30 public photos | 0.962 [0.944, 0.979] | 0.567 |
| Single model, 250 held-out renders | 0.9992-0.9994 per fold | |
| Organisers' Qwen2.5-VL-3B reference, public photos / held-out renders | 0.780 / 0.664 | 0.000 |

Latency: 24 ms per scene for a single model and 16.1 s for the reference, on the same Apple M5 Pro GPU. The ensemble runs at
70 ms per image on the leaderboard's L4. Brackets are 95% scene-bootstrap intervals. All numbers come from the starter kit's
own `EvaluatorTrackB` (evaluation release `1c96d19`). Full tables are in [`reports/REPORT.md`](reports/REPORT.md).

## Data rule

Only the real photos `sample_00000`-`00029` may be used. `sample_00030`-`00059` are the withheld Track B test photos.
`src/carla_isu/data.py` drops them and their Blender twins, and `tests/test_consistency.py` checks that they are never loaded.
Early design choices were fixed while an earlier model's cross-validation, which included those photos, was in view. That model
was withdrawn before any submission, and everything here was retrained without them (see the Evolution section of
`reports/REPORT.md`).

## Reproduce

Tested on macOS with Python 3.12 (MPS). The shell scripts call `caffeinate` and `src/gpu_gate.sh`, so drop those on Linux.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
git clone https://github.com/isu-challenge/Starterkit-ICSE-2027 upstream/starterkit && git -C upstream/starterkit checkout 1c96d19
.venv/bin/python -I src/download_data.py data          # public HF dataset ISU-Test/isu-challenge-dataset (base + extended)
.venv/bin/python -I src/build_cache.py && .venv/bin/python -I src/make_views.py
QWEN_SYSTEMS=qwen src/run_queue.sh v3 --epochs 7 --real-frac 0.1   # final_v3, 5 CV folds, renders-only, Qwen reference
src/run_after_v3.sh                                     # test-time augmentation check, package the ensemble, parity check
.venv/bin/python -I src/pool_cv.py v3                   # pooled out-of-fold table
.venv/bin/python -I paper/make_numbers.py --tag v3      # every number in the paper -> paper/numbers.tex
.venv/bin/python -I tests/test_consistency.py          # data-rule and consistency checks
```

One training run takes about 50 minutes on an Apple M5 Pro laptop GPU, and the full v3 queue (7 runs) about 6 hours. Model
weights are not in this repository. `src/run_queue.sh` trains them, and `src/package_submission.py` copies them into
`submission/carla/weights/`.

The submission image is `submission/carla/Dockerfile`, built `FROM isu-challenge-base`. The manual GitHub Actions workflow
`.github/workflows/build-smoke.yml` builds it the way the organisers do. It fetches four public scenes with
`tests/fetch_smoke_data.py`, and runs the official evaluator in the sandbox on CPU. It needs trained weights in
`submission/carla/weights/`.

## Layout

| path | what |
|---|---|
| `src/carla_isu/` | model, data loading (with the data rule), augmentation |
| `src/train.py`, `src/run_queue.sh` | training and the v3 run queue |
| `src/evaluate_official.py`, `src/make_views.py` | official-evaluator harness and its data views |
| `src/eval_tta.py`, `src/robustness.py`, `src/pool_cv.py` | test-time augmentation rule, corruption probe, CV pooling |
| `submission/carla/` | the submitted system (`system.py`, Dockerfile), without weights |
| `reports/` | every official-evaluator report behind the paper (JSON) |
| `paper/` | `make_numbers.py` (writes every number in the paper), `make_figure.py`, figure panels |
| `runs/pilot*_v2/` | the three design-step pilots' logs and predictions (Table 4 of the paper) |
| `colab/` | the free-GPU (Colab T4) parity test of the packaged system |

## AI use

Claude Code, an AI coding assistant from Anthropic, wrote most of this code, ran the experiments and drafted the documentation
(this README and `reports/REPORT.md`) under Jeetu SK's direction.

## License

MIT (see `LICENSE`). The dataset and the starter kit are the organisers' (both MIT), and the DINOv2 weights are Apache-2.0.

# Team Carla, ISU-Challenge Track B: local evaluation report (v3, 31 Oct 2026; official result and v5 check added 13 Nov)

All numbers are measured with the starter kit's own evaluator (`EvaluatorTrackB`, starter kit commit `1c96d19`,
the organisers' evaluation release) on data **held out from training**. The 95% CIs are scene-level bootstrap.

> **Data rule.** Only the real photos `sample_00000`–`00029` may be used. `sample_00030`–`00059` are withheld for
> the evaluation, and earlier dataset versions that contained them must not be used in any way (evaluation guide §2).
> Every number here uses only the 30 public photos. Our local copies of the withheld files and every model
> trained on them (v1) were deleted on 30 Oct. Dataset: HF `ISU-Test/isu-challenge-dataset` main `e9a8eb3` (paired
> renders 0–29 re-rendered with scene_v4) + the `extended` branch.

> **Evaluation release (starter kit 1c96d19).** 31 scored features instead of 23: new are driver gender and shirt
> colour, co-driver gender and shirt colour, rear-left and rear-right gender, rear-right emotion, suitcase colour.
> The ranking is the **feature accuracy of the best submission** over 30 withheld photos + 500 withheld renders +
> unpublished images; latency is only reported. v2 (23 heads) scores 0.786 under the new evaluator, so v3 retrains
> the same recipe with 31 heads.

## Setup

- **System:** DINOv2 ViT-S/14 + registers (22.9 M params), two views (full frame + high-res crop of the rear seats
  and driver head), per-feature linear read-out over a 5×9 token grid per view.
- **Submitted system:** an ensemble of 6 models (`final_v3` on all allowed data + the five v3 CV fold models),
  logits averaged, with 3-warp test-time augmentation (identity and two shifts of ±1.5% of the width and ±1% of the height), chosen by the CV rule below.
  262 MB. At run time a failed GPU forward pass is retried on the CPU; the last resort is each feature's most frequent
  training value. An exception would cost every answer for that image.
- **Training data (per model):** 6,030 renders (1,030 base without the withheld twins + 5,000 extended) + 30 public
  photos (10% of draws), sim-to-real augmentation, 7 epochs. Each fold model leaves out its 6 photos, their twins
  and the 250 held-out renders.
- **CV:** 5-fold over the 30 public photos. Each fold is scored on its 6 photos + the same 250 held-out renders
  (`sample_00060`+, fixed seed), with the official evaluator.

## Main results (31 features; 30 public photos, 250 held-out renders)

| System | Photos acc. (n=30) | Photos exact | Renders acc. (n=250) | Renders exact | Latency/scene |
|---|---|---|---|---|---|
| **Carla v3, single model, 5-fold out-of-fold** | **0.962** [0.944, 0.979] (460/478) | 0.567 [0.37, 0.73] | **0.9992–0.9994** per fold | 0.984–0.988 | 24 ms (M5 Pro MPS) |
| Carla v3, renders only (no photos) | 0.891 [0.870, 0.915] (426/478) | 0.133 | 0.9994 | 0.988 | 24 ms (M5 Pro MPS) |
| Qwen2.5-VL-3B-Instruct (organisers' reference) | 0.780 [0.742, 0.814] (373/478) | 0.000 | 0.664 [0.651, 0.677] (3,465/5,218) | 0.000 | 16.4 s (M5 Pro MPS) |
| v2 (23 heads) under the new evaluator, for reference | 0.843* | 0.000 | 0.781* | 0.000 | |

\* v2 was trained on these photos and renders, so this only shows the cost of the 8 missing features.

- **Renders:** the only render feature below 1.0 is rear-right passenger emotion (0.971–0.978). Its errors come
  from about 4 scenes, and all of them contain a suitcase or a baby seat, which can hide that face. This comes from
  the scene configurations; I didn't check the images one by one.
- **Photos:** the 30 public photos all come from one garage session with only a driver. The photos are what
  makes driver gender work (renders only 0.300 → 0.967) and driver phone (0.467 → 0.867).

## Official result (leaderboard, 13 Nov 2026)

The submitted v3 package (PR #24, evaluator `5b304e5`, NVIDIA L4), as the organisers' leaderboard data reports it
(`paper/leaderboard_carla.json`). Nothing is tuned on it.

| Scenes | Feature accuracy | Scene exact match |
|---|---|---|
| All 530 (30 withheld photos + 500 withheld renders) | **0.9988** (10,736/10,749) | 0.975 |
| 30 withheld real photos | 0.9833 | 0.733 |
| 500 withheld renders | 0.9995 | 0.990 |

70 ms per image on average, with no missing answers, errors or time-outs. On the 13 Nov board this is 5th of 6
Track B teams; three teams are at 1.0000.

## Per-feature accuracy on the 30 public photos

| Feature | v3 (5-fold) | Renders only | n |
|---|---|---|---|
| driver_emotion | 0.700 | 0.767 | 30 |
| driver_gender | 0.967 | 0.300 | 30 |
| driver_phone | 0.867 | 0.467 | 30 |
| driver_safety_belt | 0.867 | 0.900 | 30 |
| baby, baby_seat_orientation | 1.000 | 0.895 | 19 |
| suitcase | 1.000 | 0.967 | 30 |
| driver_tshirt_color, suitcase_color/location/pose, baby_seat, cola bottle/can, phone on co-driver seat (+ colour) | 1.000 | 1.000 | 5–30 |
| passenger_codriver, passenger_rear_seat_left/right (labels masked on photos; learned from renders only) | 1.000 | 1.000 | 30 |

## Test-time augmentation (CV, decided by a rule fixed in advance)

Every held-out image of each fold model is passed under five fixed warps. A TTA set averages its warps' logits.
The rule keeps identity unless a set has a higher pooled micro accuracy over all held-out scenes (5 × 250 renders
+ 30 photos); ties go to identity.

| TTA set | Pooled acc. | Photos | Renders |
|---|---|---|---|
| identity | 0.99861 | 0.9623 | 0.99927 |
| zoom 0.92 / 1 / 1.08 | 0.99823 | 0.9603 | 0.99893 |
| **shifts (±1.5% width, ±1% height) + identity (chosen)** | **0.99891** | 0.9623 | **0.99958** |
| all five | 0.99846 | 0.9603 | 0.99916 |

The ensemble (final + 5 fold models) cannot be measured on the photos, since each photo is in the training data
of five of the six models. CV numbers above are single models; on the held-out renders, the shipped TTA adds
+0.0003.

## Accuracy pushes on the weakest photo features (1 Nov; not adopted)

Both were judged only on the same 5-fold CV over the 30 public photos plus the held-out renders, with rules fixed
before the results. Leaderboard results are never used.

| Push | Photos | Renders | Paired test on photos | Decision |
|---|---|---|---|---|
| **Zero-shot face cue:** SigLIP-base (Apache-2.0) smile/serious score on a fixed driver-head crop, averaged with our driver-emotion probability; no training | driver emotion 21 → 24 of 30 (4 photos better, 1 worse); feature accuracy +0.0063 | driver emotion 1,250/1,250 in both | 95% CI [−0.0021, +0.0146]; sign test p = 0.19 | not adopted: within noise |
| **v4 retrain:** photos 25% of draws (was 10%), ×3 loss on photo targets of driver emotion, phone and belt | 0.9623 → 0.9644 (+1 feature net: emotion +2, belt −1, phone 0) | 0.99927 → 0.99931 | 95% CI [+0.0000, +0.0065] | not adopted: lower bound not above 0 |

The submitted system stays v3 (`reports/probe_face_emotion_v3.json`, `reports/compare_v4_v3.json`). With 30 photos,
a change must fix several photos without breaking others to clear these rules. Driver emotion on real faces stays
the weakest feature.

## v5: a bigger backbone (13 Nov; pre-registered; not adopted)

Fixed before any result in `reports/v5_preregistration.md` (commit `a7763f5`): two candidates, the same 5-fold CV and
250 held-out renders, single view, and the same rule as on 1 Nov (paired-bootstrap 95% lower bound above 0 on
photos, and renders no worse than 0.99927 − 0.0005).

| Candidate | Photos (30 photos, 478 answers) | Renders (mean of 5 folds) | Paired test on photos | Decision |
|---|---|---|---|---|
| v3 (submitted) | 0.9623 (460/478) | 0.99927 | | baseline |
| **C1:** frozen DINOv2 ViT-L/14 with registers (304 M params, Apache-2.0) + the v3 read-out, trained on cached features of augmented copies (renders 1 + 3, photos 1 + 23) | 0.9540 (456/478): emotion 21 → 24, driver gender 29 → 30, phone 26 → 27; but belt 26 → 23, phone on the co-driver seat 30 → 28, its colour 5 → 3 of 5, bottle 30 → 29, suitcase colour 15 → 14 | **1.00000** | −0.0084, 95% CI [−0.0258, +0.0062]; 2 photos better, 3 worse | not adopted |
| **C2:** v3 and C1 logits averaged | 0.9686 (463/478): emotion 21 → 23, driver gender 29 → 30, no feature lower | 0.99962 | +0.0063, 95% CI [−0.0021, +0.0151]; 4 photos better, 1 worse | not adopted: lower bound below 0 |

The frozen ViT-L reads faces better and gets every held-out render right (the rear-right emotion errors behind
occluders are gone). Without fine-tuning, though, it loses small objects on photos (belt, the phone on the co-driver
seat). The average keeps v3's object answers and adds 3 face answers, which is within fold noise. Single view, the
candidates took 0.33–0.44 s per scene on the shared M5 Pro GPU (busy with other jobs), against 24–55 ms for v3 on
the same GPU. The submitted system stays v3 (`reports/compare_frozenL_v3.json`, `reports/compare_v3frozenL_v3.json`).
`system.py` can load such a frozen component from `carla_config.json`, but the shipped config does not use it.

## Robustness (five v3 fold models with the shipped TTA, each on its held-out scenes)

| Corruption | Renders acc. / exact (mean of 5 folds, n=250 each) | Photos acc. (mean of folds) / exact (30 pooled) |
|---|---|---|
| none | 0.9996 / 0.991 | 0.963 / 0.600 |
| photometric (training strength) | 0.9982 / 0.962 | 0.963 / 0.567 |
| photometric ×1.5 (beyond training) | 0.9961 / 0.926 | 0.957 / 0.500 |
| JPEG quality 15 | 0.9971 / 0.943 | 0.967 / 0.600 |
| Gaussian blur r=3 | 0.9962 / 0.920 | 0.961 / 0.567 |
| greyscale | 0.9997 / 0.994 | 0.944 / 0.367 |
| camera shift 5% + zoom-out 0.9 | 0.9998 / 0.996 | 0.948 / 0.500 |
| camera zoom-in 1.15 | 0.9995 / 0.989 | 0.963 / 0.567 |

## Design steps (v2 pilots, 23 features; fold 0, 6 epochs, same 2,548 renders + 24 public photos)

| Variant | Renders acc. / exact (n=250) | Rear-left emotion (renders, n=127) | Photos fold 0 acc. (n=6) |
|---|---|---|---|
| learned-query attention heads, EMA without warm-up | 0.862 / 0.148 | 0.598 | 0.845 |
| 5×9 grid read-out + EMA warm-up | 0.989 / 0.816 | 0.701 | 0.952 |
| + high-res crop view (submitted design) | **1.000 / 1.000** | **1.000** | 0.964 |

## Limitations

- **Recipe chosen in the v1 era.** The backbone, grid read-out, crop view, 7 epochs, augmentation and the 10% photo
  share were fixed before the 22 Oct rule was known. Back then, real-photo monitoring included withheld photos
  `sample_00030`–`00059`: 4 of the 12 fold-0 photos in the first design pilots (`00032`, `00033`, `00041`,
  `00050`), and all 30 in the v1 CV. The design steps were driven by the render results, but the photo numbers
  seen along the way included withheld photos.
- **v2 and v3** keep that recipe. They never train or monitor on photos 30–59 or their twins. The only later
  choices (the 31 heads required by the release, the TTA set by the fixed rule above, the ensemble of the trained
  models) use only photos `sample_00000`–`00029` and renders. Leaderboard results are never used for tuning.
- Only 30 public photos, all from one session with only a driver: wide CIs. The occupancy heads have never been
  checked on a real photo with passengers. Driver emotion on photos (0.700) is the weakest feature.
- **Repeated looks at the same 30 photos.** The TTA rule, the SigLIP probe, v4 and the two v5 candidates were all
  judged on these photos, each with its rule fixed before its run. Only the TTA cleared its rule. Each further
  candidate judged on the same photos raises the chance that one clears a 95% bound by luck.
- **Latency** is not ranked. The packaged ensemble (6 models × 3 warps) takes 70 ms per image on the leaderboard's
  L4, 140 ms per scene on a free Colab T4 (1 Nov) and 2.4 s per scene on a busy CPU. The final evaluation runs on
  an L40S.
- The Docker image has not been built locally (no Docker on the Mac). Use the `build-smoke` GitHub Actions workflow
  or the organisers' preflight.

## Notes for the organisers

- Null labels are skipped by the evaluator, so a system never loses by answering gated features. Ours always answers.

## Reproduce

```
.venv/bin/python -I src/download_data.py data      # throttled HF download (base + extended)
.venv/bin/python -I src/build_cache.py && .venv/bin/python -I src/make_views.py
QWEN_SYSTEMS=qwen src/run_queue.sh v3 --epochs 7 --real-frac 0.1   # final_v3, 5 folds, renders-only, Qwen (gated GPU)
src/run_after_v3.sh                                 # TTA CV check, package ensemble, parity check, Colab bundle
.venv/bin/python -I src/pool_cv.py v3               # pooled out-of-fold table
.venv/bin/python -I src/extract_frozen.py && src/run_v5_cv.sh   # v5 check (not shipped): frozen-L features, read-outs, CV
```

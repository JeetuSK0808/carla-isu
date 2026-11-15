# v5 pre-registration (13 Nov 2026, written and committed before any v5 result exists)

Goal: raise accuracy on real photos. Judged **only** by local CV: the same 5 folds over the public photos
`sample_00000`–`00029` (twins of each fold's photos held out) plus the same 250 held-out renders. Scenes
`00030`–`00059` (photo or twin) are never used. Leaderboard feedback is never used.

## Candidates (exactly two)

- **C1 `frozenL`:** DINOv2 ViT-L/14 with registers (`vit_large_patch14_reg4_dinov2.lvd142m`, Apache-2.0), **frozen**.
  Same two views and input sizes as v3. Same read-out as v3: CLS term plus per-feature linear maps over a 5×9 token
  grid per view. The read-out is trained on cached features of augmented copies (renders: 1 clean + 3 augmented;
  photos: 1 clean + 23 augmented, same augmentation code as v3). Same loss, label masking and 10% photo share as v3.
  One read-out per fold.
- **C2 `v3+frozenL`:** per fold, the average of the logits of the v3 fold model and the C1 fold read-out.

Both are evaluated per fold on that fold's 6 held-out photos and the 250 held-out renders, single view (no TTA),
exactly like the v3 CV numbers they are compared with. The official comparison rule applies: answers restricted to
the prompt vocabulary, `strip().upper()` matching, null labels skipped.

## Acceptance rule

Baseline: v3 CV gives 0.9623 on photos (460/478) and a mean render accuracy of 0.99927 over the folds.

A candidate qualifies only if **both** hold:
1. the paired bootstrap (20,000 resamples of the 30 photos, each photo carrying its per-feature results under
   both systems) gives a **95% lower bound above 0** for its photo accuracy minus v3's;
2. its mean held-out render accuracy is at least **0.99927 − 0.0005**.

If both candidates qualify, take the one with the higher photo accuracy (ties go to C1, the cheaper one). If
neither qualifies, **keep v3**. No other variant is tried after the results are seen.

If a candidate is adopted, the shipped system mirrors it: for C2, the average of the v3 ensemble and the frozen-L
read-outs (final + 5 fold read-outs on one shared frozen backbone); for C1, the frozen-L read-outs alone. The same
3-warp TTA as v3 is used. It is then packaged, parity-checked and Colab-tested, and resubmitted only with Jeetu's OK.

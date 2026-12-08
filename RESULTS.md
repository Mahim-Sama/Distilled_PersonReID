# Results

Sections 1 to 4 are the mid-term results (2026-11-21): Market-1501, laptop setting, one seed. Section 5 lists the runs done after the mid-term and where their numbers are; those numbers are still to be written up here.

## Main table (full test set: 3,368 queries, 15,913 gallery images)

"Plain" uses the encoder's feature as usual. "Canonical" replaces each feature by the predictor's output averaged over all 6 cameras (DECISIONS.md entry 14); it uses no camera labels. Δ is the change against the baseline.

| Method | mAP | Δ | Rank-1 | Rank-5 | Rank-10 | Canonical mAP | Δ | Canonical Rank-1 | Camera probe, plain / canonical |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 51.24 | – | 73.99 | 88.03 | 91.89 | – | – | – | 80.2% / – |
| jepa (A) | 51.05 | −0.19 | 73.49 | 87.65 | 91.81 | **53.89** | **+2.65** | **75.62** | 80.1% / 36.4% |
| tangent (B, proposed) | 49.31 | −1.93 | 71.79 | 87.02 | 91.24 | 48.91 | −2.33 | 72.62 | 80.3% / 46.5% |
| random (control) | 51.31 | +0.07 | 73.90 | 87.86 | 91.89 | 51.13 | −0.11 | 73.99 | 79.8% / 42.9% |
| invariant (D) | 46.44 | −4.80 | 70.31 | 86.28 | 90.41 | 46.07 | −5.17 | 69.30 | 69.8% / 38.3% |

- **Camera probe:** a linear classifier tries to predict the camera from gallery features; lower means more camera-invariant. Chance is 24.4%.
- **Feature share in the camera subspace:** the share of the retrieval feature lying in the camera subspace `Q` at the end of training, where chance is 0.0065.

  | jepa | tangent | random | invariant |
  |---|---|---|---|
  | 0.125 | **0.488** | 0.058 | 0.026 |

  These are from `results/curves.png`, 4th panel. Each model is measured against its own `Q`.
- **Top-1 changes against the baseline**, out of 3,368 queries:
  - invariant fixes 211 queries and breaks 335.
  - tangent fixes 27 and breaks 101.

## What the numbers say

1. **Cross-camera prediction alone changes nothing.** jepa and random are within 0.2 mAP of the baseline on plain features, and they all train identically up to iteration 150.
2. **The proposal's original loss (tangent) hurts: −1.9 mAP.**
   - The random-direction control does not hurt, so the *direction* of the extra weight matters, and here it works against us.
   - Half of tangent's retrieval feature ends up inside its own camera subspace (0.488). Up-weighting camera directions in the prediction loss seems to pull the representation *towards* the camera directions. This is the problem anticipated in DECISIONS.md entry 2.
3. **The invariance penalty (λ_inv = 1, untuned) removes camera information but costs identity: −4.8 mAP.**
   - Its plain camera probe falls from 80% to 70%. But its ID loss ends at 2.72 against 1.86 for jepa, and the penalty term becomes the largest part of the loss by the end (about 4.0 of 7.05).
   - Its feature share in `Q` rises again late in training (0.003 at iteration 500, 0.026 at 1500), so the penalty is chasing a moving subspace.
4. **Test-time canonicalisation is the only positive result: +2.65 mAP and +1.6 Rank-1 for jepa.**
   - It cuts the camera probe from 80% to 36% for every model.
   - It improves retrieval only for jepa. For tangent, random and invariant it changes mAP by −0.4 to +0.0.

## Exact settings (identical for every run)

- **Backbone:** CLIP ViT-B/16 (`openai/clip-vit-base-patch16`). The first 10 of 12 blocks are frozen and the last 2 trained. Input 256×128.
- **Losses:** ID loss with label smoothing 0.1, plus batch-hard triplet loss (margin 0.3) with a BNNeck.
- **Optimiser:** AdamW, learning rate 1e-5 (CLIP blocks) and 3.5e-4 (new layers), weight decay 1e-4. Linear warm-up for 10%, then cosine decay. Mixed precision, gradient clipping at 5.
- **Training length:** 1,500 iterations, batch 16 identities × 4 images, seed 0.
- **Augmentation:** flip, pad 10 and crop, random erasing.
- **Method settings:** EMA momentum 0.995; λ_R = λ_T = λ_inv = 1; prediction weight 1; tangent and invariance terms off for the first 10% of iterations. All of these were fixed before any test result (entry 7).
- **Evaluation:** standard single-query protocol with cosine similarity. Same-identity, same-camera gallery images are removed, junk (−1) is dropped and distractors (0) are kept. Features are averaged with the horizontal flip.
- **Hardware:** RTX 2050, 4 GB. Training took 12.6 minutes for baseline and about 14.6 minutes for each of the other methods.

## Caveats to state upfront

- **One seed.** I don't know the seed-to-seed spread, so differences of about 1 point may be noise. The +2.65 for jepa-canonical is the result most in need of confirmation.
- **Small setting.** Only 2 of 12 blocks are trained, for 1,500 iterations. The baseline's 51.2 mAP is far below published CLIP-ReID (90.5 mAP, full fine-tuning plus text prompts). The comparisons are relative, within this setting only.
- **Untuned weights.** λ_T and λ_inv are fixed at 1. The tangent and invariant results may change with a tuned weight, which is allowed only with `--val-ids`.
- **Extra work at test time.** Canonicalisation runs 6 passes of the small predictor network per image. It needs no camera labels, and it was planned before any results (entry 14), but it is still a change to the test-time pipeline.
- **One dataset.** Market-1501 only; no cross-domain test. (Addressed after the mid-term: see section 5.)

## 5. After the mid-term (runs done 2026-11-28; numbers not yet written up here)

| What | Runs | Setting | Where the numbers are |
|---|---|---|---|
| Seeds: is jepa-canonical's +2.65 real? | `baseline_s1`, `baseline_s2`, `jepa_s1`, `jepa_s2` (plus the `_s0` runs above) | laptop, same as above, seeds 0 to 2 | `results/seeds.md` (mean ± std, paired Δ against the baseline of the same seed) |
| λ_inv sweep | `val_inv_l1`, `val_inv_l0.1`, `val_inv_l0.01` | 100 held-out **training** identities (`--val-ids 100`), not the test set | `results/summary.md`, rows with split "val" |
| λ_T sweep | `val_tangent_l1`, `val_tangent_l0.1`, `val_tangent_l0.01` | same held-out identities | same |
| References for the sweeps | `val_baseline`, `val_jepa` | same held-out identities | same |
| Full fine-tuning on Kaggle | `baseline_u12`, `jepa_u12` | all 12 blocks, 6,000 iterations, seed 0, T4 GPU | `results/summary.md` |
| Cross-domain: train on Market-1501, test on MSMT17 | the seed runs and the `_u12` runs, no retraining | MSMT17 official test lists (11,659 queries, 82,161 gallery images) | `results/cross_msmt17.md`, `results/<run>/metrics_msmt17.json` |

Notes for reading them:
- **Different splits.** Validation numbers (split "val") come from held-out training identities, where each image queries all the others. They are only for choosing λ and must not be compared with test-set numbers.
- **Different settings.** `_u12` runs are a different setting from the laptop runs (12 blocks trained, 4× the iterations, different library versions; DECISIONS.md entry 22). Compare `baseline_u12` only with `jepa_u12`. Only one seed exists in that setting.
- **MSMT17 canonicalisation** averages over the 6 *Market* cameras the predictor was trained on, because it knows no MSMT17 camera. The MSMT17 camera probe has 15 classes, so its chance level differs from Market's.

**Open question from the faculty:** whether some "wrong" retrievals in the figures are really correct matches that the ground truth misses (DECISIONS.md entry 28). Until that is checked, mAP and Rank-k may count such cases as errors.

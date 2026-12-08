# Method: Self-Distilled Camera Tangent Fields for Person ReID

## How the proposal changed

| Original proposal (robot control) | ReID version |
|---|---|
| Latent world model `z' = f(z, a)`: predict the next latent from the current latent and the robot action | Camera predictor `z' = g(z, c)`: predict the latent of the same person seen from camera `c` |
| "Action" = motor command | "Action" = change of camera |
| Nuisance = background video, colour, camera shake | Nuisance = camera style, lighting, viewpoint, background |
| EMA copy of the model is the teacher | Same: EMA copy of the encoder and predictor |
| Action tangent field: perturb the action K times, see which latent directions move | Camera tangent field: ask the EMA predictor for all 6 cameras, see which latent directions move |
| Loss `λ_R/D·‖e‖² + λ_T/r·‖Qᵀe‖²` | Same formula, unchanged |
| Control: same weight along random directions | Same control |
| Probe: can the background video be read from the latent? | Probe: can the camera be read from the embedding? |

## The method in plain words

1. **Encoder.** A CLIP ViT-B/16 image encoder turns a pedestrian image into a 768-number vector `z` (the "latent"). The first 10 of its 12 blocks are frozen; the last 2 are trained.
2. **Baseline losses.** ID loss (classify which of the 751 training people this is) and triplet loss (same person close, different people far). This alone is the baseline.
3. **Teacher.** A second copy of the trained blocks whose weights are a running average of the student's weights (EMA: `teacher = 0.995·teacher + 0.005·student` after every step). It gets no gradients; it is useful because it moves slowly, which stops the student from collapsing to a trivial answer. An EMA teacher on its own is standard (BYOL, DINO, I-JEPA). It has two jobs here:
   - **Job 1 (standard):** supply the target latent the predictor must hit (step 4).
   - **Job 2 (new):** estimate the camera tangent directions that weight the loss (step 5). In ΔWAM this needed an external 16B model. Here the model's own EMA copy does it, which is what "self-distilled" refers to.
4. **Predictor.** A small network `g(z, c)`. Given the student's latent of person A in one camera and the ID of another camera `c`, it predicts the teacher's latent of person A in camera `c`. It predicts in latent space, not pixels, as JEPA does.
5. **Camera tangent field.** For each image, the EMA predictor is asked "where would this latent go in camera 1, 2, ..., 6?". The six answers differ. Their differences span a 5-dimensional subspace `Q` of the 768-dimensional latent space: the directions along which this person's representation changes when only the camera changes.
6. **Weighted loss.** The prediction error `e` is penalised normally, plus an extra penalty on the part of `e` that lies inside `Q`. The model is pushed hardest to get the camera-dependent part of the representation right.
7. **Test time.** Only the encoder is used. The predictor and teacher are discarded, so inference cost equals the baseline. As a second, separate evaluation, the predictor can also be used to canonicalise embeddings (see the last section).

## The three candidates considered

| | A. Cross-camera JEPA | B. A + camera tangent weighting | C. Tangent projection at test time | D. A + invariance penalty (added 2026-11-21) |
|---|---|---|---|---|
| Idea | Steps 1 to 4 only: predict the teacher's cross-camera latent | Steps 1 to 6: also up-weight error along `Q` | Train as A, then remove the camera subspace from embeddings before retrieval | Steps 1 to 5, then penalise the retrieval feature for lying in `Q`: `(λ_inv/r)·‖Qᵀf‖²` |
| Novelty | Low to medium. Close to CCFP (2021) plus a BYOL-style teacher | Medium to high. I found no ReID paper that estimates nuisance directions from the model's own predictor | Medium. Related to feature-normalisation debiasing (Song et al., 2025) | Medium to high: same self-estimated directions as B, used to push for invariance |
| Feasible in under a week | Yes | Yes (about 30 extra lines over A) | Yes, but needs a choice of subspace size that is easy to tune on the test set by accident | Yes (about 25 extra lines over A) |
| Expected gain | Small (0 to 1 mAP is my guess) | Small, uncertain sign | Unknown; could hurt identity information | Unknown; could hurt identity information that lies in `Q` |
| Risk | Low | Medium: the tangent term may do nothing, or may equal "any extra weight" | High for an honest comparison | Medium: `λ_inv` fixed at 1 without tuning |
| Keeps the proposal's idea | Partly (world model, self-distillation) | Fully (also the tangent field and its control) | Partly | Uses the self-distilled tangent field, but with the sign flipped (DECISIONS.md entry 2, option b) |
| Code | `--method jepa` | `--method tangent` (control: `--method random`) | not implemented | `--method invariant` |

**Chosen: B**, with A and the random-direction control run as ablations. D was added later as a fifth method (DECISIONS.md entry 13), so B and D can be compared directly.

Reasons:
- It is the only candidate that keeps every part of the proposal I submitted, so the story to the faculty is "same idea, new domain".
- A falls out of B for free (set `λ_T = 0`), and so does the control. One codebase gives a four-way comparison: baseline, A, B, random.
- The four-way comparison is informative even if B does not win. It separates "does cross-camera prediction help?" from "does the direction of the extra weight matter?".

**The expected gain is honestly small.** The baseline is already a strong pretrained model, the runs are short, and the teacher is an EMA of two blocks. I expect differences of about one point or less, which a single seed cannot resolve. The partial result to show on Monday is a working, fair comparison and the diagnostics, not a win.

## An open design problem to raise with the faculty

In the robot setting the action-responsive directions are the **useful** ones (what the agent controls). In ReID the camera-responsive directions are the **nuisance** ones. Method B keeps the loss unchanged, so the model is asked to predict the camera-dependent part more accurately. I do not know which reading is right (DECISIONS.md entry 2), so both are now implemented and can be compared on the same footing:

- **Flip the sign during training (method D, `--method invariant`).** Penalise the retrieval feature for lying in `Q`. Retrieval uses `normalize(BNNeck(z))`, not `z`, so `Q` is first mapped into BNNeck space. Compared against A, it isolates the effect of the penalty. See DECISIONS.md entry 13.
- **Use the predictor at test time (camera canonicalisation, evaluation only).** Replace each test embedding by `normalize(BNNeck(mean over the 6 cameras of g(z, c)))`. Averaging avoids choosing a reference camera. The predictor needs only the target camera, so the image's own camera label is not used. This is reported next to the plain numbers for every run with a predictor (A, B, random control, D), never in place of them. See DECISIONS.md entry 14.

Risk for both: the camera directions may also carry identity information, which the penalty or the averaging would remove. No real-data evidence yet.

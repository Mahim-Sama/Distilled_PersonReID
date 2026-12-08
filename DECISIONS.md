# Decision log

Forks that actually came up in this project, in order. Each entry: options, choice and why, evidence, what is still unsure.

## 1. What is the "action" in ReID? (2026-11-20)
- **Options:** (a) change of camera; (b) a data augmentation such as crop or colour jitter; (c) time, using video ReID tracklets; (d) body pose.
- **Chose:** (a) camera change.
- **Why:** Market-1501 gives a camera label for every image for free. It is discrete with 6 values, so "perturbing the action" is simply asking for each camera. Camera variation is the classic ReID nuisance.
- **Evidence:** TransReID (ICCV 2021) gets +1.4 mAP on MSMT17 from feeding the camera ID to the model; Song et al. (arXiv:2502.10195) show ReID embeddings carry camera bias.
- **Unsure:** (c) is closer to a real world model (prediction over time) but needs a video dataset such as MARS, which is larger than I can train on.

## 2. The meaning of the tangent directions flips (2026-11-20)
- **Problem:** In my proposal, action-responsive directions are what matters for control, so their error is up-weighted. In ReID, camera-responsive directions are the nuisance.
- **Options:** (a) keep the loss unchanged and up-weight prediction error along camera directions; (b) flip it and penalise the identity embedding along those directions; (c) remove those directions at test time.
- **Chose:** (a).
- **Why:** It keeps the proposal's equation unchanged, so the adaptation is easy to defend, and it needs no new hyper-parameter. (c) needs a subspace size that I could only tune on the test set.
- **Evidence:** None yet that (a) is the right sign for ReID. This is a reasoned guess.
- **Unsure:** This is the weakest conceptual point of the project. (b) may be the correct translation of the idea.

## 3. Which candidate method (2026-11-20)
- **Options:** A cross-camera JEPA; B adds tangent weighting; C projects out the camera subspace at test time. Compared in METHOD.md.
- **Chose:** B, with A and a random-direction control as ablations.
- **Why:** B contains A and the control as special cases, so one codebase gives a four-way comparison.
- **Unsure:** Whether any difference between the four will be larger than seed noise.

## 4. Only 4 GB of GPU memory (2026-11-20)
- **Found:** The laptop has an RTX 2050 with 4 GB. The proposal assumed 12 GB.
- **Options:** (a) fine-tune all of CLIP ViT-B/16 with a tiny batch; (b) freeze the first 10 blocks and train the last 2; (c) use a smaller backbone such as ResNet-50.
- **Chose:** (b) on the laptop, with a `--unfreeze` flag so that a Kaggle run can train all 12 blocks.
- **Why:** With the frozen blocks run without gradients, batch 64 fits. The EMA teacher then only needs a copy of 2 blocks.
- **Evidence:** Smoke test on fake data: batch 32 trains at about 3 iterations per second.
- **Unsure:** With 10 blocks frozen, the method can only reshape the top of the network. A real effect might only appear with full fine-tuning.

## 5. Baseline is not full CLIP-ReID (2026-11-20)
- **Options:** (a) reproduce CLIP-ReID with its two-stage text-prompt training; (b) CLIP image encoder with ID and triplet loss and a BNNeck.
- **Chose:** (b).
- **Why:** (a) needs the text encoder in memory and a prompt-learning stage, which is too much for 4 GB and for the time available. (b) is the standard strong baseline recipe and is what the task brief suggested.
- **Unsure:** My baseline will be well below the published 90.5 mAP of CLIP-ReID. The faculty may ask why the text side of the VLM is unused.

## 6. Prediction loss on normalised latents (2026-11-20)
- **Options:** (a) raw squared error as written in the proposal; (b) L2-normalise both latents and scale by sqrt(D).
- **Chose:** (b).
- **Why:** The first term then equals `2 - 2·cos`, the usual BYOL/JEPA loss, and the loss weight does not depend on the feature scale of CLIP. The form of the equation is unchanged.
- **Unsure:** Normalising removes error along the radial direction. I have not tested whether that matters.

## 7. Hyper-parameters fixed before seeing any test result (2026-11-20)
- **Chose:** `λ_R = λ_T = 1`, prediction weight 1, EMA momentum 0.995, tangent term off for the first 10% of training, learning rates 1e-5 (CLIP blocks) and 3.5e-4 (new layers), batch 16 identities x 4 images, 1500 iterations.
- **Why:** Tuning on the test set would make the comparison dishonest. `train.py --val-ids N` holds out training identities for tuning if needed.
- **Unsure:** `λ_T = 1` gives each tangent direction about 150 times the weight of an ordinary direction (768/5). That may be too strong. Not tuned.

## 8. Tangent rank fixed at 5, and perturbations are not "small" (2026-11-20)
- **Fact:** Six cameras give at most 5 independent difference directions. The proposal used K small continuous perturbations; a camera ID cannot be perturbed slightly.
- **Chose:** Use all 6 cameras and take the 5-dimensional span (QR decomposition).
- **Unsure:** This is a finite difference between discrete conditions, not a true tangent (derivative). The name "tangent field" is looser here than in the proposal. Perturbing the continuous camera embedding vector would be closer to the original.

## 9. Tangent warm-up (2026-11-20)
- **Problem:** The predictor starts as the identity function, so all six camera answers are the same and `Q` is arbitrary at the start.
- **Chose:** Train with the plain prediction loss for the first 10% of iterations, then switch the tangent term on.
- **Unsure:** 10% was chosen without evidence.

## 10. Literature: Human-JEPA exists (2026-11-20)
- **Found:** Human-JEPA (arXiv:2608.21160, Aug 2026) is a JEPA with an EMA teacher that reports ReID on Market-1501.
- **Decision:** Answer to "does prior work do this?" is "Partially", not "No". It differs in that ReID is a frozen probe only, the predictor has no conditioning, and no identity or camera labels are used. It also loses to DINOv3-L on ReID (46.4 vs 51.5 mAP).
- **Unsure:** My search was about 17 queries. I may have missed work.

## 11. Smoke test on fake data (2026-11-20)
- **What happened:** On a fake dataset (coloured rectangles, 30 iterations) all four methods ran end to end. The share of prediction error inside the camera subspace started at 0.006, which is exactly chance (5/768). It rose to 0.039 with plain prediction (A) and stayed at 0.006 with the tangent term (B).
- **Reading:** The tangent term does what it is designed to do mechanically: it suppresses error in the camera subspace. This says nothing about ReID accuracy.
- **Unsure:** Whether the same pattern appears on real data.

## 12. One seed (2026-11-20)
- **Chose:** One seed per method for Monday.
- **Why:** Four methods at about 20 minutes each already fill the laptop budget.
- **Unsure:** Differences below roughly one point cannot be trusted without more seeds.

## 13. Invariance penalty: option (b) of entry 2 as a fifth method (2026-11-21)
- **Problem:** The tangent method (entry 2, option a) makes the predictor model camera effects more accurately, but nothing pushes the retrieval feature to ignore the camera, and the predictor is thrown away at test time.
- **Options:** (a) keep only the tangent method; (b) add a method that penalises the retrieval feature for lying in the camera-tangent subspace, `(λ_inv / r)·‖Qᵀf‖²`; (c) put both the tangent up-weighting and the penalty in one method.
- **Chose:** (b), as `--method invariant` = jepa + the penalty, without the tangent up-weighting, so that comparing it with jepa isolates the new term. `λ_inv = 1.0`, fixed in advance (entry 7); tuning only via `--val-ids`. Same normalisation as entry 6 (feature L2-normalised and scaled by sqrt(D)) and the same 10% warm-up as entry 9. `Q` is detached.
- **Which feature:** Retrieval uses `normalize(BNNeck(z))` (`model.embed`), not the raw latent `z`. `Q` is computed in `z` space, and BNNeck rescales each dimension separately (in training: `γ / sqrt(batch variance)`), so a `z`-space direction `q` becomes `s ⊙ q` in feature space. The penalty is therefore applied to the BNNeck feature with `Q` mapped to `span(s ⊙ Q)` and re-orthonormalised (`basis_to_bnneck` in `reid/losses.py`). Applying the raw `Q` to the BNNeck feature would mix two coordinate systems.
- **Evidence:** Fake data, 30 iterations only: the share of the retrieval feature inside `Q` (`embed_tangent_frac`, chance 5/768 = 0.0065) ends at 0.0146 for invariant against 0.0223 for jepa. So the term pushes in the intended direction. It still rises above chance, because the penalty is on only from iteration 3. Peak GPU memory at batch 16×4 is unchanged (1,625 MiB for both). No real-data result yet.
- **Unsure:** The penalty could remove identity information that happens to lie in `Q`. Nothing guarantees that the directions along which the predictor moves a person between cameras carry no identity. There is no evidence yet on real data. Also, `Q` differs between methods because each trains its own predictor, so `embed_tangent_frac` compares each model against its own camera subspace, not against a common one.

## 14. Test-time camera canonicalisation, averaged over all cameras (2026-11-21)
- **Problem:** The predictor learns how a latent changes between cameras, but plain evaluation never uses it.
- **Options:** (a) do not use the predictor at test time; (b) map every embedding to one reference camera, `g(z, c_ref)`; (c) average over all six cameras, `mean_c g(z, c)`.
- **Chose:** (c), as a second evaluation for every run with a predictor, next to the plain one. Choosing a reference camera in (b) could only be done by looking at test results.
- **Details:** The predictor takes only the latent and the *target* camera, so the image's own camera label is **not** needed at test time. The predictor works on the raw latent `z`, so the averaged output goes through the same BNNeck and L2 normalisation as the plain feature; the only difference from the plain feature is the predictor step. The student predictor is used, not the EMA one, because it was trained on the student's latents. Flip-averaging is kept, as in the plain evaluation. `ckpt.pt` already saved the predictor, so no retraining is needed: `eval_canonical.py` adds the results to existing run folders. Results go under separate `canon_*` keys in `metrics.json`; the plain numbers are never overwritten.
- **Evidence:** Runs end to end on fake data. The fake numbers are meaningless for accuracy.
- **Unsure:** The prediction loss trains only the *direction* of `g`'s output (entry 6), so its length is unconstrained. BNNeck's stored mean and variance were measured on `z`, not on `g`'s output, so if the scale drifts the feature is distorted. Averaging could also blur identity detail. No real-data result yet.

## 15. Dataset copy has 24 files ending in ".jpg.jpg" (2026-11-21)
- **Found:** The EDA (EDA.md, section A) found 24 query and gallery files named `*.jpg.jpg`, mostly person 1488, in the Kaggle copy used here (`iiierie/market-1501-v15-09-15`).
- **Options:** (a) rename them; (b) leave them, since the loader already parses them; (c) switch to another copy.
- **Chose:** (b). The loader's counts are exactly the published ones (`[12936, 3368, 15913]`), so the benchmark is unaffected. Renaming would make this copy differ from the one on Kaggle used for GPU runs (`pengcw1/market-1501`).
- **Unsure:** I have not checked whether `pengcw1/market-1501` has the same quirk. The Kaggle launcher prints image counts per folder, which would show a difference.

## 16. Keep the plain P x K sampler; camera 4 is under-represented (2026-11-21)
- **Found:** In simulated batches, 97.7% of images get a partner from another camera, and every training identity is seen in at least 2 cameras. Camera 4 has 7% of the images, shares at most 228 identities with any other camera, and is the partner camera for only 4% to 15% of each camera's images.
- **Options:** (a) keep the sampler; (b) a camera-aware sampler that balances target cameras.
- **Chose:** (a). The predictor already gets cross-camera pairs almost always. A new sampler would change the baseline too, and all four existing methods would have to be re-run.
- **Unsure:** The camera-4 part of the tangent basis `Q`, and the camera-4 term in canonicalisation (an equal-weight mean over all 6 cameras, entry 14), come from the least-trained part of the predictor. If canonicalisation behaves oddly, camera 4 is the first suspect.

## 17. Pretrained CLIP already encodes the camera (2026-11-21)
- **Found:** On 3,000 training images, raw CLIP features give 68.6% camera-probe accuracy (chance 23.9%). A camera change lowers same-person cosine similarity from 0.775 to 0.718, which is 47% of the gap to different people (0.654).
- **Decision:** No change to the methods. This is evidence for the premise of entries 1, 13 and 14 that camera is a strong nuisance in the features, and it gives a "before training" reference for the camera probe.
- **Unsure:** This probe (raw latent, training images) is not the same as the probe in `metrics.json` (trained BNNeck feature, gallery images), so the two numbers are only roughly comparable.

## 18. First real runs: five methods, one seed, laptop setting (2026-11-21)
- **What happened:** All five methods trained on Market-1501 with the defaults (RESULTS.md). On plain features, jepa and random are within 0.2 mAP of the baseline (51.24), tangent is at 49.31, and invariant at 46.44.
- **Evidence it ran correctly:** The four predictor methods log identical losses up to iteration 100, because the extra terms switch on at iteration 150. They differ only after that.
- **Unsure:** One seed. There is no estimate yet of how much a number moves between seeds.

## 19. The proposal's loss (option a of entry 2) hurts in ReID (2026-11-21)
- **What happened:** tangent scored −1.93 mAP against the baseline, while the random-direction control was +0.07. Tangent's retrieval feature ended with 49% of its squared norm inside its own camera subspace, against 12.5% for jepa and 0.65% by chance.
- **Reading:** Up-weighting prediction error along camera directions makes those directions important to the encoder, which is the opposite of what ReID needs. This is evidence for the sign concern of entry 2, from a single seed.
- **Options now:** (a) keep tangent as an honest negative result; (b) tune λ_T on validation identities; (c) drop it.
- **Chose for now:** (a). It is the faithful adaptation of the proposal, and the result says something.
- **Unsure:** The effect could be specific to λ_T = 1, which gives each camera direction about 150 times normal weight.

## 20. Invariance penalty at λ_inv = 1 costs identity (2026-11-21)
- **What happened:** invariant scored −4.80 mAP. Its camera probe fell from 80% to 70%, but its ID loss stayed higher (2.72 against 1.86 for jepa). The penalty term grew to about 4.0 of a total loss of 7.05 by the end, and the feature's share in `Q` rose from 0.003 at iteration 500 to 0.026 at 1500.
- **Reading:** At this weight the penalty competes with identity learning, and it chases a camera subspace that keeps moving as the predictor trains. This is the "removes identity information" risk of entry 13.
- **Options:** (a) a small λ_inv sweep (for example 0.1 and 0.01) on `--val-ids 100`; (b) drop training-time invariance and rely on test-time canonicalisation.
- **Not done yet:** No tuning was run, so the test-set number stands as it is.

## 21. Canonicalisation helps jepa only (2026-11-21)
- **What happened:** Canonicalised features cut the camera probe to 36% to 47% for all four predictor methods. mAP improved only for jepa (+2.84 over its own plain features, +2.65 over the baseline). For tangent, random and invariant the change was −0.4 to +0.0. On the live 60-query subset, jepa-canonical also leads (75.5 against 72.0 for the baseline).
- **Reading:** Removing camera information is not enough by itself. The predictor must also keep identity, and only jepa's predictor, trained with the plain loss, seems to. This is a guess.
- **Unsure:** One seed, and the only positive result of four. It needs more seeds before it can be claimed. It also adds 6 predictor passes per image at test time.

## 22. Kaggle environment: Python 3.13 and transformers 5 (2026-11-22)
- **What happened:** The first Kaggle smoke job failed within about 45 seconds, before training. The launcher pinned `transformers==4.41.2`, whose `tokenizers` dependency has no wheel for Kaggle's Python 3.13.
- **Options:** (a) find another pinned version that installs on Python 3.13; (b) use Kaggle's preinstalled transformers and make `reid/model.py` work with both versions.
- **Chose:** (b). Pinning would break again on the next image update. Testing against transformers 5.24 showed two real API changes: `CLIPVisionModel` no longer nests its parts under `.vision_model`, and a layer now takes `(hidden_states, attention_mask)` and returns a tensor. Both are now handled.
- **Evidence:** On the same weights and input, transformers 4.41.2 and 5.24.0 give the same features (max difference 4e-6, cosine 1.0). A 3-iteration training run on torch 2.15 + transformers 5.24 works end to end. The laptop numbers are unchanged (fake-data smoke test: loss 3.576, mAP 76.95, as before). Kaggle's exact versions are unknown until the next run prints them.
- **Unsure:** Laptop and Kaggle runs use different library versions, which is another reason (besides `--unfreeze`) not to mix their numbers in one comparison.

## 23. Two more seeds, for baseline and jepa only (2026-11-28)
- **Problem:** The +2.65 mAP of jepa-canonical (entry 21) was one seed.
- **Options:** (a) more seeds of all five methods; (b) more seeds of baseline and jepa only.
- **Chose:** (b), seeds 1 and 2, laptop setting unchanged. They are the two runs the claim depends on, and five methods would take about twice as long.
- **How it is read:** `make_report.py` writes `results/seeds.md` with the mean ± sample standard deviation over seeds, and a *paired* difference: each jepa seed against the baseline of the same seed.
- **Unsure:** Three seeds give only a rough spread. tangent, random and invariant still have one seed each.

## 24. λ sweeps on held-out training identities (2026-11-28)
- **Problem:** λ_inv = 1 (entry 20) and λ_T = 1 (entry 19) were never tuned, so their results may reflect a bad weight, not the idea.
- **Chose:** A grid fixed in advance, λ ∈ {1, 0.1, 0.01}, for both invariant (λ_inv) and tangent (λ_T), on 100 held-out training identities (`--val-ids 100`, the same identities for every run). `val_baseline` and `val_jepa` give references on the same split, so each sweep is compared with its own reference, not with test-set numbers.
- **Why:** Tuning on the test set would break entry 7. Three values one decade apart can show the trend with 6 runs.
- **Unsure:** 100 identities is a small validation set. A best λ found this way would still need one test-set run to report.

## 25. Full fine-tuning on Kaggle: baseline and jepa only (2026-11-28)
- **Problem:** The laptop baseline is 51 mAP against 90.5 published (entry 5). It was unclear whether the laptop results hold when the whole network is trained.
- **Options:** (a) all five methods with `--unfreeze 12` (about 10 GPU hours); (b) baseline and jepa only (about 4 hours); (c) none.
- **Chose:** (b), 6,000 iterations, seed 0, as `baseline_u12` and `jepa_u12`. They test the only positive result and leave weekly quota for a repeat.
- **Tooling:** Kaggle keeps one running version of the script, and `fetch` downloads only the latest one, so separate pushes cannot be queued. `kgl.py push --method baseline jepa ...` now trains several methods one after another in a single session.
- **Unsure:** One seed in this setting, and no tangent, random or invariant runs, so the five-way comparison exists only in the laptop setting.

## 26. Cross-domain test: Market-1501 → MSMT17, evaluation only (2026-11-28)
- **Problem:** Camera invariance should matter most on cameras never seen in training (literature row 11), but everything so far was in-domain.
- **Options:** (a) MSMT17, 15 cameras; (b) CUHK03, 2 cameras; (c) none.
- **Chose:** (a), as evaluation only (`eval_cross.py`): the Market-trained checkpoints are scored on the official MSMT17 test lists with the same protocol, plain and canonicalised. Data from the Kaggle mirror `ouassimaazzouzi/msmt17` (official release needs a licence agreement).
- **Details:** The predictor knows only Market's 6 cameras, so canonicalisation averages over those 6; no MSMT17 camera label goes into a feature. MSMT17 identities start at 0, which the camera probe would treat as distractors, so identities are shifted by 1 for the probe only. Plain and canonical features come from one pass through the encoder, and match `model.embed` / `model.embed_canonical` exactly (checked on Market images: max difference 0.0).
- **Unsure:** Averaging over cameras of another dataset has no clear meaning on MSMT17. The mirror has not been checked against the official release.

## 27. Two copies of the laptop queue ran at once (2026-11-28)
- **What happened:** The laptop queue (`run_rest.ps1`) was started from inside VS Code. It kept running after VS Code was closed, and a second copy was started by hand. For a few minutes both shared the 4 GB GPU (`val_baseline` in one, `val_jepa` in the other).
- **Effect:** Runs finished before the overlap are unaffected. A run that was stopped halfway has no `metrics.json`, and the script retrains such a run from scratch, so no half-trained result is reported. Timing (`train_minutes`) of runs that overlapped is not comparable with the others.
- **Rule from now on:** Start long runs from a standalone terminal, and check for running `train.py` processes before starting a queue.

## 28. Possible missed ground truths in the evaluation (2026-11-28, open)
- **Raised by:** the faculty, after the mid-term report. In the retrieval figures (`results/vis/*_breaks_*.png`, `*_fixes_*.png`), some results marked wrong look as if they show the query person.
- **Why it matters:** If the ground truth misses true matches, mAP and Rank-k count correct retrievals as errors. It would not change which method is better unless the missed matches favour one method, but it changes how the "fixes" and "breaks" pictures should be read.
- **Possible causes to check:** (a) the same person labelled with two identities; (b) gallery images labelled 0 ("distractor") or −1 ("junk", dropped) that do show the query person; (c) near-duplicate frames from the same track that end up under different identities; (d) people who simply look alike (similar clothes), which would be real errors.
- **Status:** Not investigated yet. To be done by hand on the wrong top-ranked results in the figures, before any change to the protocol.
- **Unsure:** Changing labels would make the numbers incomparable with published Market-1501 results, so any correction should be reported next to the official protocol, not in place of it.

## 29. Finishing runs, all on Kaggle (2026-12-09)
- **Problem:** Three claims rest on too little: the canonicalisation reversal under full fine-tuning (one seed, entry 25), the λ_inv = 0.1 chosen on validation (never run on the test set, entry 24), and `val_baseline`, which was interrupted (entry 27). The laptop now has 8 GB of RAM, so training moves to Kaggle.
- **Chose:** One Kaggle session, `kaggle/plans/finish.json`: (1) `check_baseline_s0`, the laptop baseline repeated on Kaggle; (2) `baseline_u12_s1/s2` and `jepa_u12_s1/s2`; (3) `invariant_l0.1_s0/s1/s2` on the test set; (4) `val_baseline`. Groups 2 and 3 are also scored on MSMT17 in the same session.
- **Why:** Group 1 checks that Kaggle reproduces the laptop number (different library versions, entry 22) before the new invariant runs are paired with the laptop baselines. Three seeds for groups 2 and 3 match the seeds of entry 23. tangent, random and invariant are still not run with 12 blocks.
- **Also changed:** `log.csv` gets two columns, `ema_gap_head` and `ema_gap_pred`: the relative distance between student and teacher weights. It is logging only and does not change training. Runs named `check_*` are left out of `seeds.md`.
- **Unsure:** If `check_baseline_s0` differs from `baseline_s0` (51.24) by clearly more than the seed spread (±0.17), the invariant runs need Kaggle baselines of their own, about 45 more minutes.

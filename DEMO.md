# Mid-term walkthrough (about 12-15 minutes)

## Before he arrives
- Plug in the laptop and close everything that uses the GPU.
- In a **PowerShell** terminal: `cd Q:\NSU\CSE_553\Project` then `.\.venv\Scripts\Activate.ps1`.
- Open these tabs in VS Code, in this order: `METHOD.md`, `LITERATURE.md`, `EDA.md`, `train.py`, `RESULTS.md`, `results/summary.md`.
- Open `results/curves.png`, `results/eda/E12_similarity_by_pair_type.png` and `results/vis/` in the image viewer.
- **If the live demo fails:** everything it prints is already saved in `results/demo_live.txt` and `results/summary.md`.

## 1. The idea and how it changed (2 min). Open `METHOD.md`, first table
- **Say:** "My proposal trained a robot world model to predict the next latent from the action. An EMA copy of the model found which latent directions respond to the action, and the loss was weighted along them. For ReID, I replaced the action with a *camera change*. A small predictor learns where a person's feature goes when the same person is seen from another camera. The EMA copy asks it about all 6 cameras, and the differences give 5 'camera directions'."
- **Show:** the row "Action = change of camera" and the steps 1-7 list.
- **He may ask:** "What is self-distilled here?" Answer: "The EMA copy is the teacher. It gives the target feature, which is standard, as in BYOL and JEPA. The new part is that it also estimates the camera directions. In the ΔWAM paper, a 16-billion-parameter external model did that."

## 2. Literature and the gap (2 min). Open `LITERATURE.md`
- **Say:** "Does prior work do ReID through world-model self-distillation? Partially. The closest is Human-JEPA (August 2026). It has a predictor plus an EMA teacher, but ReID is only a frozen test there, and its predictor has no conditioning. CCFP (2021) predicts cross-camera features, but without a teacher. I found no paper that uses the model's own camera predictor to shape the ReID feature."
- **Show:** the "answer first" section, then rows 1-3 of the table.
- **He may ask:** "How thorough was the search?" Answer: "About 17 targeted searches, not a systematic review. So I say *I did not find*, not *nobody did*."

## 3. Why camera matters: EDA (1.5 min). Open `E12_similarity_by_pair_type.png` and `D10_identity_camera_grid.png`
- **Say:** "Before any training, CLIP features already encode the camera. A linear probe guesses it 69% of the time against 24% chance. The same person seen by another camera looks almost halfway like a stranger: cosine 0.718, against 0.775 for the same camera and 0.654 for different people. So camera is a real nuisance."
- **Also:** "The dataset matches the published counts. Every identity appears in at least 2 cameras. Camera 4 is the weak one, with 7% of the images."

## 4. The code (2 min). Open `train.py`, then `reid/losses.py`
- **Show:**
  - In `train.py`, around lines 117-145: teacher latent → partner from another camera → prediction loss → tangent basis `Q` → the method switch.
  - In `losses.py`: `camera_tangent_basis` (6 predictor queries, then QR), `prediction_loss` (the proposal's equation), `invariance_loss`.
- **Say:** "Five methods, one script. The baseline uses the ID and triplet loss. jepa adds cross-camera prediction. tangent is my original loss. random is the control, with the same extra weight on random directions. invariant flips the sign: it penalises the feature for lying in the camera directions. All hyper-parameters were fixed before I saw any test number."

## 5. Results (3 min). Open `RESULTS.md`, then `results/curves.png`
- **Say, in this order:**
  1. "In the plain evaluation nothing beats the baseline's 51.2 mAP. jepa and random are within 0.2."
  2. "My original loss, tangent, *hurts* by 1.9 mAP, while the random control doesn't. So the direction matters, but here it points the wrong way. The last panel of the curves shows why: half of tangent's feature ends up inside the camera subspace."
  3. "Flipping the sign, invariant, removes some camera information (probe 80% → 70%) but costs 4.8 mAP. The penalty takes over the loss."
  4. "The one positive result: using jepa's predictor at test time to average a feature over all 6 cameras gives +2.65 mAP and +1.6 Rank-1, and it drops the camera probe to 36%. It needs no camera labels. But it's one seed, and it only works for jepa."
- **Be upfront about:** one seed, only 2 of 12 blocks trained, 51 mAP against 90 for published CLIP-ReID.

## 6. Live demo (1 min). Terminal

```powershell
python demo.py --runs baseline_s0 jepa_s0
```

- This takes about 35 seconds; with all five runs it takes about 95. It prints the saved full-test numbers, then re-evaluates on a fixed subset of 60 queries.
- **Say:** "The subset has a much smaller gallery, so its numbers are higher than the real ones. It shows the checkpoints work. The numbers I quote are the full-test ones."

## 7. Retrieval examples (1.5 min). Open `results/vis/`
- `random_jepa_s0.png`: 8 queries picked by a fixed seed, not by me. Green = correct, red = wrong.
- `invariant_s0_breaks_jepa_s0.png`: where the invariance penalty broke a correct top-1. Invariant still matches clothing colour, but it ranks other people with similar outfits higher. The yellow-shirt and white-shirt rows show it well.
- `tangent_s0_fixes_baseline_s0.png` / `..._breaks_...`: tangent fixed 27 queries and broke 101.

## 8. Ask for direction (rest of the time). See the questions below

---

## Questions to ask him

1. **Is the +2.65 worth chasing?** "Canonicalisation gave +2.65 mAP over the baseline for jepa, but nothing for the other three methods, and it's one seed. For the next phase I'm weighing (a) 3 seeds of baseline and jepa-canonical on the laptop, about 1.5 hours, to see whether +2.65 is real, against (b) moving straight to full fine-tuning on Kaggle. I lean towards (a), because (b) costs GPU quota on a result that might be noise. How many seeds would you accept for a claim like this?"
2. **Report tangent as a negative result?** "My original loss, tangent, lost 1.9 mAP while the random control matched the baseline. Half its feature ended up in the camera subspace. I'd like to report it as a negative result, showing the robotics form doesn't transfer because camera directions are nuisance, not signal, rather than tune λ_T until it stops hurting. Is a documented negative result acceptable as part of the contribution?"
3. **Tune the invariance penalty, or drop it?** "The invariance penalty at λ_inv = 1 cost 4.8 mAP, and by the end it was the largest term in the loss. I can run one small sweep (0.1, 0.01) on held-out *training* identities, or drop training-time invariance and keep only the test-time version that worked. I lean towards one sweep, because otherwise I'm judging the idea on an untuned weight. Is that a reasonable use of time?"
4. **Does the absolute level matter?** "My baseline is 51 mAP because only 2 of 12 CLIP blocks are trained on my 4 GB laptop. Published CLIP-ReID is 90.5. My Kaggle pipeline is ready to run all five methods with full fine-tuning. Do you need numbers near the published level for the final, or is a careful relative comparison in the small setting enough? That decides whether I spend my Kaggle quota now or later."
5. **Is canonicalisation fair?** "Canonicalisation runs the small predictor 6 times per image at test time, but it uses no camera labels. Should I present it as *the* method (self-distilled camera canonicalisation) and compare it with the baseline directly, or as an analysis separate from the training-time methods?"
6. **What should the contribution be?** "Human-JEPA (2026) already combines a JEPA-style predictor, an EMA teacher and ReID, so my novelty narrows to a camera-conditioned predictor used for invariance. Would adding a cross-domain test, which needs a second dataset such as DukeMTMC or MSMT17, make the contribution clearer? A 2026 benchmark paper shows supervised ReID collapses across domains, and camera invariance should matter most there."

---

## Questions he is likely to ask, with short honest answers

**Method**
- *"Why is the camera the 'action'?"* Market-1501 labels every image's camera for free. It's the classic ReID nuisance, and with 6 discrete values, perturbing it means asking about each camera. *Weak spot:* it is a finite difference between 6 cameras, not a true tangent (entry 8).
- *"Doesn't JEPA/BYOL already use an EMA teacher?"* Yes, and job 1 (the target) is standard. Job 2, estimating the camera directions, is the new part.
- *"Why up-weight the camera directions if they're nuisance?"* That was the open question in my plan (entry 2). I tested both signs, and the results say up-weighting is wrong in ReID.
- *"Why is Q mapped through BNNeck?"* Retrieval uses the BNNeck feature, and BNNeck rescales each dimension, so a direction in the raw latent becomes a different direction in the feature.

**Literature**
- *"Isn't this just CCFP or Human-JEPA?"* CCFP predicts cross-camera features with no EMA teacher, and doesn't use the predictor to shape or canonicalise features. Human-JEPA's predictor is unconditioned, and ReID is only a frozen test there.
- *"Where is the text side of the VLM?"* Not used. CLIP-ReID's prompt stage didn't fit in 4 GB or the time available (entry 5). *Weak spot:* the faculty asked for VLM self-distillation, and I use only the image encoder.

**Results**
- *"Why is your baseline so low?"* 2 of 12 blocks trained, 1,500 iterations, a 4 GB GPU. The comparisons are relative within this setting.
- *"Is +2.65 significant?"* I don't know. One seed, and it's the only positive result of four tries. That's my first question for the next phase.
- *"Did you tune on the test set?"* No. All weights were fixed before the runs (entry 7), and canonicalisation was planned before any result (entry 14). The only tuning path is held-out training identities.
- *"Why did canonicalisation help only jepa?"* Not known. My guess is that only jepa's predictor, trained with the plain loss, keeps identity while removing camera. All four canonicalised versions remove camera information (probe 36-47%), but only one gains mAP.
- *"Were the retrieval examples cherry-picked?"* No. `random_*.png` uses a fixed seed, and the fixes/breaks images pick at random within each group and print the group's total.

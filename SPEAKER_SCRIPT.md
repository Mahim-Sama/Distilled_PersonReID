# Speaker Script (for me only, do not show)

Use this next to `FACULTY_PRESENTATION.md`. Each part below matches a section there.
Total time: about 12 to 15 minutes, plus questions.

---

## 0. Before the Meeting

- Open `FACULTY_PRESENTATION.md` in VS Code. Press `Ctrl+Shift+V` to see the preview with images.
- Open a PowerShell terminal:
  ```powershell
  cd Q:\NSU\CSE_553\Project
  .\.venv\Scripts\Activate.ps1
  ```
- Close other programs that use the GPU.
- If the live demo fails, show `results/demo_live.txt`. It has the same output.

**How to behave**
- Speak slowly. Point at the table or picture while you talk.
- Say numbers with their meaning. Not "49.3", but "49.3, which is 1.9 points worse than the baseline."
- Be honest about bad results. A clear negative result shows understanding.
- If you don't know something, say: "I don't know yet. My guess is ... and this is how I would test it."

---

## 1. Opening (30 seconds). Section 1: Summary

> "Sir, I will show what I have done so far. In short: I took my proposal about robot world models and adapted it to person re-identification.
>
> I built five methods in one code base. I trained and tested all of them on the full Market-1501 test set.
>
> There are two main findings. First, my original loss from the proposal actually **hurts** by about 2 mAP. I can explain why. Second, one test-time variant gives **+2.65 mAP**. But it is one seed, so I need to confirm it.
>
> At the end I have a few questions about which direction to take next."

---

## 2. The Idea (2 minutes). Section 2: Table

> "In my proposal, a robot world model predicts the next latent state from the robot's action. An EMA copy of the model checks which latent directions change when the action changes. Then the loss puts extra weight on those directions.
>
> For ReID, there is no robot action. So I asked: what is the 'action' in ReID? I chose **a change of camera**.
>
> Market-1501 gives a camera label for every image for free. There are 6 cameras. Camera change is the classic problem in ReID. The same person looks different in different cameras.
>
> So the predictor learns: *if this person is seen in camera 5 instead of camera 2, where does the feature go?*"

**Point at:** the row "Action = change of camera".

---

## 3. The Method (2 minutes). Section 3: Diagram

> "Let me go through the diagram step by step.
>
> 1. CLIP turns the image into a 768-number vector. I freeze 10 of its 12 blocks and train only the last 2. This is because my laptop GPU has only 4 GB.
> 2. The baseline uses two normal ReID losses. ID loss asks 'which person is this?'. Triplet loss pulls the same person close and pushes different people apart.
> 3. The teacher is an EMA copy. That means its weights are a slow running average of the student's weights. It gets no gradient. Because it moves slowly, it gives stable targets.
> 4. The predictor takes the student's vector and a target camera number. It tries to guess the teacher's vector for the same person in that camera.
> 5. Then I ask the teacher's predictor about all 6 cameras. The 6 answers are different. Their differences give 5 directions. I call these the **camera directions**, `Q`.
> 6. The loss puts extra weight on the prediction error that lies along these camera directions.
> 7. At test time, only the encoder is used. So the test cost is the same as the baseline."

**Explain "self-distilled" clearly:**
> "Self-distilled means the model teaches itself. Its own EMA copy finds the camera directions. In the original ΔWAM paper, they needed a separate 16-billion-parameter model for this. Here no extra model is needed."

---

## 4. The Five Methods (1 minute). Section 4

> "To test the idea fairly, I built five methods in one script.
>
> - **Baseline**: just CLIP with ID and triplet loss.
> - **jepa**: adds the cross-camera prediction. This tests if prediction alone helps.
> - **tangent**: my proposal's loss. Extra weight on camera directions.
> - **random**: a control. Same amount of extra weight, but on random directions. This tells me if the *direction* matters, or just *any* extra weight.
> - **invariant**: the opposite idea. It punishes the feature for lying in the camera directions.
>
> I also have a test-time trick called **canonicalisation**. I pass the feature through the predictor for all 6 cameras and take the average. So the feature becomes 'this person, seen from every camera at once'. It needs no camera label of the test image."

---

## 5. Literature (1.5 minutes). Section 5

> "I asked: has anyone done ReID with world-model self-distillation? The answer is **partially**.
>
> The closest is **Human-JEPA** from 2026. It has a predictor and an EMA teacher, and it reports Market-1501 numbers. But ReID is only a frozen test there. Its predictor has no camera input.
>
> **CCFP** from 2021 predicts a person's feature in another camera. That is close to my predictor. But it has no EMA teacher.
>
> So each piece exists on its own. I did not find a paper that puts them together: a camera-conditioned predictor, an EMA teacher, and using that to shape the ReID feature.
>
> I did about 17 targeted searches. It is not a full survey. So I say 'I did not find', not 'nobody did'."

---

## 6. Dataset Analysis (1.5 minutes). Section 6

> "Before training, I checked the dataset. All counts match the published numbers. No identity overlaps between train and test.
>
> Every training person is seen in at least 2 cameras. This matters because the predictor needs a cross-camera pair. Camera 4 is weak. It has only 7% of the images.
>
> **This picture** shows six random people. You can see how lighting, angle and background change between cameras."

**Point at the similarity chart:**
> "This is the key EDA result. I used raw CLIP features with no ReID training.
>
> - Same person, same camera: similarity 0.775.
> - Same person, other camera: 0.718.
> - Different people: 0.654.
>
> So when the camera changes, the same person moves almost halfway towards looking like a stranger. Also, a simple linear classifier can guess the camera 69% of the time, while chance is 24%. So camera is really a problem in the features. This supports my whole project."

---

## 7. Setup (30 seconds). Section 7

> "All five methods use the exact same settings. The only difference is the extra loss term. I fixed all weights **before** I saw any test number. So I did not tune on the test set. Each run takes about 13 to 15 minutes on my laptop."

---

## 8. Results (3 minutes). Sections 8 and 9

Go slowly here. This is the most important part.

**Point at the main table, baseline row:**
> "The baseline gets 51.2 mAP and 74.0 Rank-1."

**Result 1: jepa and random:**
> "jepa and random are within 0.2 of the baseline. So cross-camera prediction alone does not change the plain feature."

**Result 2: tangent, my original loss:**
> "My original loss, tangent, gets 49.3. That is 1.9 points **worse**.
>
> The important part: the random control does **not** hurt. Both get the same amount of extra weight. Only the direction is different. So the direction matters, but here it points the wrong way.
>
> Why? Look at the 4th panel of the training curves. The purple line is tangent. By the end, about **half** of its feature lies inside the camera directions. For jepa it is 12%, and chance is less than 1%.
>
> In robotics, the action directions are the **useful** ones. In ReID, the camera directions are **nuisance**. When I give them extra weight, the model learns to pay *more* attention to the camera. That is the opposite of what ReID needs."

**Result 3: invariant:**
> "So I flipped the sign. Invariant punishes the feature for lying in the camera directions. It did remove some camera information. The camera probe dropped from 80% to 70%. But mAP dropped by 4.8 points.
>
> The penalty became the biggest part of the loss, about 4.0 out of 7.05. It fought against learning identity. The camera directions also probably carry some identity information, so removing them removes identity too."

**Result 4: canonicalisation (point at the orange bars):**
> "The one positive result is canonicalisation with the jepa model. It gives 53.9 mAP, which is **+2.65** over the baseline, and +1.6 Rank-1.
>
> Look at the camera-probe chart. Canonicalisation cuts camera information for **all** four models, down to 36 to 46%. But only jepa gets better mAP. So removing camera information is not enough. The predictor must also keep the identity. My guess is that only jepa's predictor, trained with the plain loss, does both."

**Top-1 table:**
> "If I count individual queries: tangent fixed 27 queries but broke 101. Invariant fixed 211 but broke 335. So both lose overall."

---

## 9. Live Demo (1 minute, optional)

```powershell
python demo.py --runs baseline_s0 jepa_s0
```

> "This loads my saved models and tests them on 60 fixed queries. It takes about 35 seconds. The gallery is much smaller here, so the numbers are higher than the real ones. This only shows that the checkpoints work. The numbers I report are from the full test set."

Expected output (from `results/demo_live.txt`):
- baseline: mAP 72.01
- jepa: mAP 71.54, canonical 75.53

---

## 10. Retrieval Examples (1 minute). Section 10

> "Green means correct, red means wrong. These 8 queries were picked by a fixed random seed, not by me.
>
> The second picture shows where invariant broke a correct answer. Look at the yellow-shirt row. Invariant still finds yellow shirts, but it ranks other people with similar clothes higher. So it lost fine identity details."

---

## 11. Limitations (1 minute). Section 11

Say these yourself, **before** the faculty asks. It shows you understand.

> "I want to be clear about the limits.
>
> - It is **one seed**. A difference of 1 point may be noise. The +2.65 needs at least 3 seeds.
> - My baseline is 51 mAP. Published CLIP-ReID is 90.5. This is because I train only 2 of 12 blocks for 1,500 iterations on a 4 GB GPU. So my comparisons are only relative, inside this setting.
> - The weights λ_T and λ_inv are fixed at 1 and not tuned.
> - Canonicalisation costs 6 extra small predictor passes per image at test time.
> - I tested on one dataset only."

---

## 12. Next Steps and Questions (rest of the time). Sections 13 and 14

> "These are my planned next steps. But I would like your advice on a few points."

Then ask the questions below.

---

## Questions to Ask the Faculty

Ask them one at a time. Wait for the answer. Write the answers down.

1. **About the +2.65 result**
   > "Canonicalisation gave +2.65 mAP, but only for jepa and with one seed. I plan to run 3 seeds of baseline and jepa first, which takes about 1.5 hours. How many seeds would you accept for a claim like this?"

2. **About the negative result**
   > "My original tangent loss lost 1.9 mAP, while the random control did not. I would like to report it as a negative result, because it shows camera directions are nuisance in ReID, not signal. Is a well-explained negative result acceptable as part of the contribution?"

3. **About tuning the invariance penalty**
   > "The invariance penalty at weight 1 cost 4.8 mAP. Should I run a small sweep, like 0.1 and 0.01, on held-out training people? Or should I drop it and keep only the test-time version that worked?"

4. **About absolute numbers**
   > "My baseline is 51 mAP because of my 4 GB GPU. My Kaggle pipeline is ready for full fine-tuning. Do you need numbers near the published 90 mAP for the final report? Or is a careful relative comparison enough?"

5. **About how to present canonicalisation**
   > "Canonicalisation uses the predictor at test time but needs no camera labels. Should I present it as the main method, or as a separate analysis?"

6. **About the contribution**
   > "Human-JEPA already combines a predictor, an EMA teacher and ReID. So my novelty is narrower: a camera-conditioned predictor used for camera invariance. Would a cross-domain test, for example Market to MSMT17, make the contribution clearer?"

---

## Likely Questions From Faculty, With Short Answers

**"Why camera as the action?"**
> "Market-1501 gives camera labels for free. There are only 6 values, so I can ask the predictor about each one. And camera change is the main problem in ReID."

**"What exactly is self-distilled here?"**
> "The EMA copy of the model is the teacher. It does two jobs. Job 1, giving the target vector, is standard, like in BYOL and I-JEPA. Job 2, finding the camera directions, is the new part."

**"What is an EMA teacher?"**
> "It is a copy of the model whose weights are updated as 0.995 times old teacher plus 0.005 times the student, after every step. It moves slowly and gets no gradient. This stops the student from collapsing to a trivial answer."

**"Why are there only 5 camera directions?"**
> "There are 6 cameras. Six points give at most 5 independent difference directions. I use QR decomposition to get an orthonormal basis."

**"Is it a real tangent?"**
> "Not exactly. A camera ID is discrete, so I cannot perturb it a little. It is a finite difference between 6 cameras, not a true derivative. This is a weak point of the name."

**"Why did you up-weight camera directions if they are nuisance?"**
> "That was an open question in my plan. I kept the proposal's loss unchanged to test it fairly. The result says up-weighting is wrong in ReID. So I also tested the opposite sign."

**"Why is your baseline so low?"**
> "Only 2 of 12 CLIP blocks are trained, for 1,500 iterations, on a 4 GB GPU. Published CLIP-ReID trains everything and also uses text prompts. My comparisons are relative, within the same setting."

**"Is +2.65 significant?"**
> "I don't know yet. It is one seed. That is why my first next step is 3 seeds."

**"Did you tune anything on the test set?"**
> "No. All weights were fixed before the runs. Canonicalisation was also planned before I saw any result. If I tune, I will use held-out training identities with the `--val-ids` option."

**"Does canonicalisation cheat by using camera labels?"**
> "No. The predictor only needs the *target* camera. I average over all 6 targets. So the test image's own camera label is never used."

**"Why did canonicalisation help only jepa?"**
> "I don't know for sure. All four models lose camera information after canonicalisation, but only jepa gains mAP. My guess: only jepa's predictor keeps identity while removing camera. The others had extra loss terms that changed the predictor."

**"Where is the text part of CLIP? The topic is VLMs."**
> "I use only the image encoder. CLIP-ReID's text-prompt stage did not fit in 4 GB of GPU memory and the time I had. This is a fair criticism. With Kaggle, I could add it later."

**"Were the example pictures cherry-picked?"**
> "No. The random pictures use a fixed seed. The 'fixes' and 'breaks' pictures pick at random within each group, and the total count is printed on top."

**"What is BNNeck and why does it matter?"**
> "BNNeck is a batch-norm layer after the feature. Retrieval uses the BNNeck output. BNNeck rescales each dimension, so a camera direction in the raw vector is a different direction after BNNeck. I map `Q` through BNNeck before using the penalty."

---

## Key Terms, Explained Simply

Know these well. The faculty may ask about any of them.

| Term | Simple meaning |
|---|---|
| **ReID** | Find the same person in images from different cameras |
| **Query / Gallery** | Query = the photo I search with. Gallery = the photos I search in |
| **mAP** | How well *all* correct matches are ranked near the top. Stricter than Rank-1 |
| **Rank-1** | Is the top result the correct person? (% of queries) |
| **Rank-5** | Is a correct person in the top 5? |
| **ID loss** | Classify which of the 751 training people this is |
| **Triplet loss** | Same person close, different people far, by a margin of 0.3 |
| **EMA teacher** | Slow running average copy of the model. Gives stable targets |
| **Predictor `g(z, c)`** | Small network that guesses a person's feature in camera `c` |
| **Camera directions `Q`** | The 5 directions in which the feature moves when only the camera changes |
| **Camera probe** | A linear classifier that tries to guess the camera from the feature. Lower = better (less camera info). Chance = 24% |
| **Canonicalisation** | Average the predictor's output over all 6 cameras at test time |
| **Random control** | Same extra weight, random directions. Tests if direction matters |
| **Seed** | Random starting point. Different seeds give slightly different results |

---

## Numbers to Remember

| What | Number |
|---|---|
| Baseline mAP / Rank-1 | 51.2 / 74.0 |
| jepa canonical mAP / Rank-1 | 53.9 / 75.6 (**+2.65** mAP) |
| tangent mAP | 49.3 (**−1.9**) |
| invariant mAP | 46.4 (**−4.8**) |
| random mAP | 51.3 (+0.07) |
| Camera probe: baseline / jepa canonical | 80% / 36% (chance 24%) |
| Tangent feature share in camera directions | 0.49 (chance 0.0065) |
| Raw CLIP camera probe | 68.6% |
| Published CLIP-ReID mAP | 90.5 |
| Train / query / gallery images | 12,936 / 3,368 / 15,913 |
| Time per run | about 13 to 15 minutes |

---

## If Time Is Short (5-minute version)

1. Idea: robot action → camera change (30 s).
2. Method diagram, steps 4 to 6 only (1 min).
3. EDA similarity chart: camera is a real nuisance (30 s).
4. Results table and mAP chart: tangent hurts, random doesn't, canonical jepa +2.65 (2 min).
5. Limits: one seed, small setting (30 s).
6. Ask questions 1, 2 and 4 (30 s).

---

## Closing Line

> "To sum up: the pipeline is complete and fair. My original loss does not transfer to ReID, and I understand why: camera directions are nuisance, not signal. One test-time variant looks promising but needs more seeds. I would like your advice on which direction to take next. Thank you."

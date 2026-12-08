# Project Q&A Notes

Questions asked about this project and their answers, written for a beginner. Numbers come from `results/summary.md`, `results/seeds.md` and `results/cross_msmt17.md`. File links are relative to the project folder.

## Contents

**Part 1: Kaggle, weights and training**
1. [How does Kaggle work from the PC?](#11-how-does-kaggle-work-from-the-pc)
2. [Where are the weights saved on Kaggle, and how are they pulled to the PC?](#12-where-are-the-weights-saved-on-kaggle-and-how-are-they-pulled-to-the-pc)
3. [What do the trained weights "say"?](#13-what-do-the-trained-weights-say)
4. [The training process, step by step](#14-the-training-process-step-by-step)
5. [How much of the ultimate goal was achieved?](#15-how-much-of-the-ultimate-goal-was-achieved)
6. [Why this approach and not existing ones?](#16-why-this-approach-and-not-existing-ones)

**Part 2: Core concepts**
7. [What is the partner's camera? What is the latent?](#21-what-is-the-partners-camera-what-is-the-latent)
8. [The loss formulas](#22-the-loss-formulas)
9. [The tangent field: what and why](#23-the-tangent-field-what-and-why)
10. [What happened when images were encoded with the world model (in this project)?](#24-what-happened-when-images-were-encoded-with-the-world-model-in-this-project)
11. [What would happen in theory with a real world model as the encoder?](#25-what-would-happen-in-theory-with-a-real-world-model-as-the-encoder)
12. [What did the world model actually do?](#26-what-did-the-world-model-actually-do)
13. [The results table explained](#27-the-results-table-explained)

**Part 3: Files, design choices and self-distillation**
14. [The `metrics.json` files](#31-the-metricsjson-files)
15. ["Cameras are noise" and "averaging" explained](#32-cameras-are-noise-and-averaging-explained)
16. [If the camera is noise, why use camera information?](#33-if-the-camera-is-noise-why-use-camera-information)
17. [Why not change the model, since Kaggle is available?](#34-why-not-change-the-model-since-kaggle-is-available)
18. [Why use the 4 GB laptop GPU at all?](#35-why-use-the-4-gb-laptop-gpu-at-all)
19. [Is this work like a JEPA-style world model?](#36-is-this-work-like-a-jepa-style-world-model)
20. [Backbone and options for a stronger world-model approach](#37-backbone-and-options-for-a-stronger-world-model-approach)
21. [Where does self-distillation happen, and how does it work?](#38-where-does-self-distillation-happen-and-how-does-it-work)
22. [What is the camera probe? Is it guessing faces? Is the chance value a penalty?](#39-what-is-the-camera-probe-is-it-guessing-faces-is-the-chance-value-a-penalty)
23. [What is the `data/fake` folder?](#310-what-is-the-datafake-folder)

**Part 4: The source paper and the design, explained again**
24. [What did the ΔWAM paper tell us?](#41-what-did-the-δwam-paper-tell-us)
25. [What is BNNeck?](#42-what-is-bnneck)
26. [Why five methods?](#43-why-five-methods)
27. [The tangent field, explained again](#44-the-tangent-field-explained-again)
28. [How does the world model help ReID?](#45-how-does-the-world-model-help-reid)

**Background:** the faculty asked for a study on self-distillation or token pruning, then required a person re-identification (ReID) project built on that study. This project turns the self-distillation proposal (world models, action tangent fields) into a ReID project. The move to ReID was a course requirement.

---

# Part 1: Kaggle, weights and training

## 1.1 How does Kaggle work from the PC?

Nothing is bypassed. The project uses Kaggle's **official command-line tool** (`kaggle`, installed in `.venv`) with the API token in `C:\Users\<you>\.kaggle\kaggle.json`. The token lets the PC do from the terminal what you would otherwise click on kaggle.com. The laptop never runs the GPU training; it only uploads files and gives orders.

```
YOUR PC                                         KAGGLE SERVERS
───────                                         ──────────────
setup_code_dataset.py / kgl.py update-code
  copies train.py, make_report.py, reid/*.py
  ── kaggle datasets create/version ──────────►  private dataset "reid-code"

kgl.py push
  writes job settings INTO a copy of
  run_on_kaggle.py (the @JOB@ line)
  ── kaggle kernels push --accelerator T4 ────►  private script "reid-train", new version
                                                 Kaggle starts a T4 GPU machine and mounts:
                                                   /kaggle/input/.../reid-code   (your code)
                                                   /kaggle/input/.../market-1501 (dataset)
                                                 run_on_kaggle.py then:
                                                   prints GPU/torch info
                                                   downloads CLIP from HuggingFace (internet on)
                                                   runs train.py for each method in the job
                                                   writes /kaggle/working/results/<run>/
kgl.py status ── kaggle kernels status ──────►  "running" / "complete" / "error"
kgl.py fetch  ── kaggle kernels output ──────►  downloads everything in /kaggle/working
```

The parts that matter:
- **Code travels as a dataset.** A Kaggle script can only be one file, so the `reid/` package is uploaded as a private dataset and attached as an input ([kaggle/kernel/kernel-metadata.json](kaggle/kernel/kernel-metadata.json)).
- **Job settings travel inside the script.** Kaggle uploads only the code file, so `push` replaces the line `JOB = None  # @JOB@` with the real settings ([kaggle/kgl.py](kaggle/kgl.py)).
- **It runs as a batch job.** A pushed script runs to the end even if the laptop is shut down. The two full-training runs took about 1 h 43 min together.
- **The PC only sees status and output files.** `setup_code_dataset.py` uploads only an allowlist of code files and refuses to upload `kaggle.json`, `.pt` files or `data/`.

## 1.2 Where are the weights saved on Kaggle, and how are they pulled to the PC?

- **On Kaggle:** `train.py` saves the weights to `/kaggle/working/results/<run>/ckpt.pt`. `/kaggle/working` is the **only folder Kaggle keeps after the machine shuts down**; it becomes the "Output" tab of that script version on kaggle.com. Everything else (`/tmp/code`, the CLIP download, RAM) is deleted.
- **To the PC:** `python kaggle/kgl.py fetch` runs `kaggle kernels output mahfuzurmahimrahman/reid-train -p kaggle/_staging/output`. This downloads the output folder and the log (`reid-train.log`) into `kaggle/_staging/output/`, then copies each `results/<run>/` into the project's `results/`. It **never overwrites** a run that already exists.
- **Sizes:** `baseline_u12/ckpt.pt` is 681 MB and `jepa_u12/ckpt.pt` 694 MB (all 12 blocks). Laptop checkpoints are about 113 MB (2 blocks).
- **One catch:** `kernels output` returns only the **latest** version of the script. That is why several methods are queued in one push (`--method baseline jepa`): a second push would hide the first one's output.

## 1.3 What do the trained weights "say"?

Each `ckpt.pt` holds `args` (the settings), `num_ids` (751 training people) and `state`:

| Part | What it is | Laptop (jepa_s0) | Kaggle (jepa_u12) |
|---|---|---|---|
| `head` | The trained CLIP blocks + final LayerNorm (the student encoder) | 14.2 M numbers (2 blocks) | 85.1 M (all 12) |
| `bnneck` | BatchNorm before retrieval: per-dimension scale, shift, running mean and variance | ~3 k | ~3 k |
| `predictor` | `g(z, c)`: a 6×64 camera-embedding table + a 2-layer network (832 → 1024 → 768) | 1.6 M | 1.6 M |
| `ema_head`, `ema_predictor` | The teacher: slow-moving averages of the two parts above | same sizes | same sizes |

- The frozen 10 CLIP blocks are **not** saved; they are reloaded from the CLIP download. That keeps laptop checkpoints small.
- The 751-way ID classifier is not saved either, because it is only needed during training.

On their own, weights are just numbers. You find out what they "say" by running them, which is what `metrics.json` records:
- **The encoder still knows which camera took the picture.** A simple classifier can guess the camera from the gallery features 80% of the time (chance is 24%).
- **The predictor learned what a camera change does.** Averaging its outputs over all 6 cameras drops that camera guess from 80% to about 36%. Each row of the 6×64 `cam.weight` table is a learned code for one camera's "style".
- **The tangent method's weights were pulled toward camera directions:** 49% of its search feature lies inside its own 5 camera directions (chance is 0.65%, plain jepa 12.5%). That explains why it scored worse.

## 1.4 The training process, step by step

One training iteration ([train.py](train.py)):

1. **Batch:** 16 people × 4 images = 64 images, with flip, crop and random-erasing augmentation.
2. **Frozen trunk:** the first 10 CLIP blocks turn the images into tokens, with no gradients (saves memory).
3. **Student:** the trainable blocks produce `z` (768 numbers per image). BNNeck turns `z` into `feat`, and the classifier turns `feat` into 751 scores.
4. **Baseline losses:** ID loss ("which of 751 people?") + triplet loss ("same person closer than any different person, by a margin of 0.3"). The baseline stops here.
5. **Teacher target:** the same tokens go through the teacher (`ema_head`), giving `z_t`.
6. **Partner:** for each image, pick another image of the same person from a **different camera**.
7. **Prediction:** the student predictor guesses the teacher's latent of the partner: `g(z, partner's camera)` ≈ `z_t[partner]`. The loss is `2 − 2·cos`.
8. **Camera tangent field:** ask the teacher's predictor where `z_t` would go in cameras 1–6. The 6 answers differ in 5 directions, which QR turns into the basis `Q`.
9. **Method-specific term** (switched on after the first 10% of iterations):
   - tangent: extra weight on the part of the prediction error inside `Q`
   - random: the same extra weight along random directions (the control)
   - invariant: a penalty on `feat` lying inside `Q`
10. **Update:** AdamW step (learning rate 1e-5 for CLIP blocks, 3.5e-4 for new layers), gradient clipping, mixed precision. Then the teacher update: `teacher = 0.995·teacher + 0.005·student`.
11. **After 1,500 iterations** (laptop) or 6,000 (Kaggle): save `ckpt.pt`, then evaluate on 3,368 queries against 15,913 gallery images, twice: with plain features and with camera-canonicalised features.

## 1.5 How much of the ultimate goal was achieved?

**The original proposal was not run as written.** It was TD-MPC2 world models with reinforcement learning on the Distracting Control Suite, measured by episode return. The faculty required ReID, so the idea was moved to ReID. The honest claim is "the same idea, tested in a new domain".

**The ReID goal was: "a self-distilled camera tangent field makes ReID better or more camera-robust."**

| Question | Result | Verdict |
|---|---|---|
| Does the proposed loss (tangent, λ_T = 1) help? | −1.93 mAP. Validation sweep: λ 1 → 70.77, 0.1 → 72.21, 0.01 → 72.30, vs jepa 72.27 | **No.** Less tangent weight is always better |
| Does the direction matter (tangent vs random)? | random +0.07, tangent −1.93 | **Yes**, but camera directions make things worse |
| Flipped sign (invariant)? | −4.80 at λ = 1 on test. On validation, λ = 0.1 gives 73.16 vs jepa's 72.27 (+0.9) | Not tested on the test set. Small, one seed |
| Canonicalisation, laptop | **+2.72 ± 0.53 mAP over 3 seeds** | **Yes.** The one robust positive result |
| Canonicalisation, cross-domain (Market → MSMT17, laptop) | 12.58 → 14.21 mAP, all 3 seeds improve | **Yes**, it holds on unseen cameras |
| Canonicalisation with full training (Kaggle) | 90.21 → 86.74 (−3.5). On MSMT17: 18.98 → 16.14 | **No.** It reverses at full scale |
| jepa vs baseline at full scale | 90.21 vs 89.49 (+0.7), one seed | Too small to claim |

**Overall:** the engineering and the method are done well: five methods in one codebase, a random-direction control, settings fixed before any test result, tuning only on held-out training people, 3 seeds for the key claim, a cross-domain test and a full-scale check. The **core hypothesis was not supported**, and the only positive finding (canonicalisation) disappears at full training. That is a legitimate negative result.

## 1.6 Why this approach and not existing ones?

| Existing approach | Why not used / how this project differs |
|---|---|
| CLIP-ReID (90.5 mAP) | Needs the text encoder and a prompt-learning stage; too heavy for 4 GB |
| TransReID camera embedding | Needs the camera label **at test time**; this project's predictor needs none |
| DINO/LUPerson pretraining (93+ mAP) | Self-distillation on 4 million images; far beyond the available compute |
| CCFP (cross-camera feature prediction) | The closest idea, but no EMA teacher, and a special label setting |
| Camera-bias normalisation (2025) | Removes camera bias after training; doesn't learn *how* the camera changes the feature |
| ΔWAM (the proposal's source) | Needs an **external 16B model** to find the tangent directions |

**The new part:** the model's **own EMA copy** estimates which directions of its feature space respond to a camera change (the tangent field). No external teacher, no camera label at test time, no extra test-time cost. No ReID paper doing this was found in about 17 searches, so say "I did not find", not "nobody has done it".

**Why it didn't help:** in robot control, action-responsive directions are the *signal*, so up-weighting them makes sense. In ReID, camera-responsive directions are *noise*. Up-weighting them taught the encoder that camera directions matter, and 49% of its feature ended up in camera space. **A tangent field transfers between domains only if you know whether the "action" is signal or nuisance there.**

---

# Part 2: Core concepts

## 2.1 What is the partner's camera? What is the latent?

**Cameras.** Market-1501 was filmed by 6 cameras on a university campus. Every filename says who the person is and which camera took the picture:

```
0002_c5s1_000776_01.jpg
 │    │
 │    └─ c5 = camera 5
 └────── person number 2
```

**The partner.** A batch has 16 people × 4 images. Say person 2's four images come from cameras 1, 1, 3 and 5. For each image the code picks a **partner**: another image of the *same person* from a *different camera*. For image 1 (camera 1) it picks the camera 3 or camera 5 image, say camera 5. The **partner's camera is 5**.

That camera number is the "action" from the proposal. The predictor is asked: *"This is person 2 seen by camera 1. What would they look like to camera 5?"*

**The latent.** "Latent" means *hidden*. The CLIP encoder reads the 256×128 picture and outputs **768 numbers**, called `z`. That list is the model's compressed, internal description of the image.
- A single number has no human meaning (it is not "shirt colour").
- Together the numbers work like coordinates: photos of the same person should land close together, different people far apart.
- Search uses a processed version, `f = normalize(BNNeck(z))`, called the **feature** or **embedding**. `z` trains the predictor; `f` is used for searching.

## 2.2 The loss formulas

A **loss** is a number that measures how wrong the model is. Training changes the weights to make it smaller.

```
baseline:          L = L_id + L_tri
jepa / random:     L = L_id + L_tri + L_pred
tangent:           L = L_id + L_tri + L_pred (with the tangent term)
invariant:         L = L_id + L_tri + L_pred + L_inv
```

### ID loss (cross-entropy with label smoothing)

```
p = softmax(W · f)                      751 probabilities that add up to 1
L_id = − Σ_k  q_k · log(p_k)            sum over all 751 people

target q_k = 0.9 + 0.1/751   for the true person
           = 0.1/751          for every other person   (smoothing ε = 0.1)
```

**Example:** if the model gives the true person probability 0.6, the main part of the loss is −0.9 × ln(0.6) ≈ 0.46. At 0.99 it would be about 0.01. Label smoothing means "don't demand 100% certainty", which stops overconfidence.

### Batch-hard triplet loss

For every image in the batch (the **anchor**), find its **hardest positive** (the *farthest* image of the *same* person) and **hardest negative** (the *closest* image of a *different* person):

```
L_tri = average over anchors a of
        max(0,  max_{p same person} d(a,p)  −  min_{n different person} d(a,n)  +  m)

d = Euclidean distance between z vectors,  m = margin = 0.3
```

**Example:** the anchor's distances to its own person's images are 0.4 and 0.9; to other people's images, 1.0 and 1.5. Hardest positive = 0.9, hardest negative = 1.0.
Loss = max(0, 0.9 − 1.0 + 0.3) = **0.2**.

The rule: "even your worst same-person match must be closer than your best different-person match, by at least 0.3." Once that holds, the loss is 0.

### Prediction loss (the proposal's equation)

```
ẑ   = g(z, partner's camera)                   student predictor's guess
z_t = teacher's latent of the partner image    the answer to hit

e = √D · ( ẑ/‖ẑ‖  −  z_t/‖z_t‖ )              error, after scaling both to length 1, D = 768

L_pred = (λ_R / D)·‖e‖²  +  (λ_T / r)·‖Qᵀe‖²
          └─ normal error ─┘  └─ extra error along camera directions Q (r = 5) ─┘
```

- The first part equals **2 − 2·cos(ẑ, z_t)**, where cos is cosine similarity (1 = same direction). Example: cos = 0.9 gives a loss of 0.2.
- The second part exists only in **tangent** (Q = camera directions) and **random** (Q = random directions). `‖Qᵀe‖²` means "how much of the error points along the Q directions".

### Invariance loss (method D)

```
f̃ = √D · f/‖f‖
L_inv = (λ_inv / r) · ‖Q_fᵀ f̃‖²
```

This measures how much of the search feature lies along the camera directions. Making it small pushes the feature to ignore the camera.

### Teacher update (EMA, not a loss)

```
teacher_weight ← 0.995 · teacher_weight + 0.005 · student_weight
```

**Example:** teacher weight 1.0, student weight 2.0 → new teacher weight 1.005. The teacher follows the student slowly.

## 2.3 The tangent field: what and why

**"Tangent"** comes from calculus: the *direction of change*. Turn a knob slightly, and the tangent says which way the output moves. Here the knob is the camera and the output is the latent.

**Toy picture:** pretend the latent had only 3 numbers: [shirt-ness, height-ness, brightness]. Switching cameras mostly changes brightness, so the camera's tangent direction is the "brightness" axis, and identity sits in the other two. In the real 768 numbers the directions are mixtures, but the idea is the same.

**How it is computed** ([reid/losses.py](reid/losses.py), `camera_tangent_basis`):
1. Take one image's teacher latent `z_t`.
2. Ask the teacher's predictor 6 times: "where does this go for camera 1? 2? … 6?" That gives 6 points.
3. Subtract their average. The leftover differences are the directions in which changing the camera moves *this person*.
4. 6 points span 5 independent directions (2 points make a line, 1 direction; 3 points make a plane, 2 directions). QR decomposition turns them into 5 clean, perpendicular directions: the set `Q`.

**Why "field":** each image gets its *own* Q, like a wind map with a different arrow at every location.

**Why build it:**
- **In the proposal (robots):** the tangent directions show what the robot *controls*, so the model predicts that part extra carefully.
- **In ΔWAM** this needed a separate 16-billion-parameter model. The new point is that the model's own EMA copy can do it ("self-distilled").
- **In ReID** Q is used three ways: up-weight it (tangent), penalise the feature for lying in it (invariant), and measure how much of a feature lies in it (`embed_tangent_frac`).

Caveat: cameras are 6 separate choices, not a smooth knob, so this is really a "difference between cameras", not a true calculus tangent ([DECISIONS.md](DECISIONS.md) entry 8).

## 2.4 What happened when images were encoded with the world model (in this project)?

The "world model" is the small predictor `g(z, camera)`. It takes the encoder's latent `z`, not pictures. "Encoding with the world model" therefore means:

```
image → CLIP encoder → z → g(z, cam 1), g(z, cam 2), …, g(z, cam 6) → average → BNNeck → feature
```

This is **camera canonicalisation**. Results:

| Setting | Normal feature | World-model feature | Change |
|---|---|---|---|
| Laptop (2 blocks trained), 3 seeds | 51.13 mAP | 53.97 mAP | **better**, about +2.7 |
| Laptop, tested on MSMT17 | 12.58 | 14.21 | **better** |
| Kaggle (all 12 blocks trained) | 90.21 | 86.74 | **worse**, −3.5 |
| Kaggle, on MSMT17 | 18.98 | 16.14 | **worse** |

In every case the camera probe dropped a lot (80% → 36% on the laptop), so the world model does remove camera information.

Best guess (not proven) for the reversal: a weak model (51 mAP) has a lot of camera noise, and removing it helps. A strong model (90 mAP) has mostly learned to ignore cameras already, so the small predictor mainly blurs fine identity details. BNNeck's statistics were also measured on `z`, not on the predictor's outputs, which adds distortion.

## 2.5 What would happen in theory with a real world model as the encoder?

A real world-model encoder (I-JEPA, V-JEPA, Human-JEPA) is trained only to predict how a scene changes, without person labels. Theory says:

1. **It keeps what stays the same across the change, if that helps prediction.** To predict "person 2 in camera 5", the encoder must keep what camera 5 will also see: clothes, body shape, bag. That is identity, so in principle this is good for ReID.
2. **It can cheat (collapse).** Without ID labels, outputting the *same* vector for everyone predicts perfectly. The EMA teacher only slows this down. This project avoids it because ID and triplet losses force different people apart.
3. **Evidence:** Human-JEPA, a large world-model-style encoder, scored only **46.4 mAP** on Market-1501 with a frozen probe. This project's fully trained CLIP baseline reached 89.5.
4. **The proposal's logic points the wrong way for ReID.** Its world model focuses on action-responsive directions. In ReID the action is the camera, so it would focus on camera effects, the opposite of what ReID needs. The tangent experiment showed exactly this.

**Summary:** a world model is good at *how things change*; ReID needs *what stays the same*. That is why the world model works better as a helper than as the main encoder.

## 2.6 What did the world model actually do?

**During training:**
- **Prediction:** it learned to map (person's latent, target camera) → (teacher's latent of that person in that camera). Its error also flows back into the CLIP blocks, so it nudges the encoder.
- **Tangent field:** its EMA (teacher) copy produced `Q` every step, used by tangent and invariant.

**At test time:**
- **Plain evaluation:** thrown away; only the encoder is used.
- **Canonical evaluation:** averages each feature over the 6 cameras.

**What it achieved:**
- **As a training signal:** almost nothing measurable. jepa vs baseline: −0.13 mAP on the laptop (3 seeds), +0.7 on Kaggle (1 seed). Both within noise.
- **As a camera remover at test time:** +2.7 for the small model, −3.5 for the full one.
- **As the source of Q:** it worked mechanically (the directions really are camera-related), but up-weighting them hurt ReID.

## 2.7 The results table explained

### Terms

| Term | Meaning |
|---|---|
| **query / gallery** | The test: 3,368 "query" photos. For each, search 15,913 "gallery" photos for the same person taken by a different camera |
| **Rank-1** | % of queries whose **top** result is correct. Rank-5: a correct match somewhere in the top 5 |
| **mAP** (mean Average Precision) | Checks the *whole* ranked list. Example: a query has 3 true matches, at positions 1, 3 and 6. Precision at each hit: 1/1, 2/3, 3/6 → AP = (1 + 0.667 + 0.5)/3 = **0.72**. mAP is the average over all queries, shown as a % |
| **Δ** (delta) | Difference from the baseline. +2 means 2 mAP points better |
| **plain / canonical** | Plain: the encoder's normal feature. Canonical: the world model's feature averaged over 6 cameras |
| **λ** (lambda) | A volume knob for one loss term. λ = 1 is full strength, 0.01 almost off |
| **sweep** | Training several times with different λ values to see which is best |
| **test set vs validation set** | Test = the official exam; using it to pick λ would be cheating. Validation = 100 training people hidden from training, used as a practice exam. Its scores are higher (smaller, easier search), so **never compare validation and test numbers** |
| **seed** | The starting number for all randomness. Different seeds give slightly different results; 3 seeds show how much is luck |
| **± 0.53** | Standard deviation: the typical spread between seeds. 2.72 ± 0.53 means "about 2.2 to 3.3" |
| **paired** | Compare jepa seed 0 with baseline seed 0, seed 1 with seed 1, and so on, so seed luck mostly cancels |
| **cross-domain / MSMT17** | Train on Market-1501, test on a *different* dataset (15 other cameras, other people) without retraining. Much harder, so scores are much lower |
| **u12 / full fine-tuning** | All 12 CLIP blocks trained (Kaggle) instead of 2 (laptop). A much stronger model (90 vs 51 mAP). Compare u12 only with u12 |
| **camera probe** | A simple classifier guesses the camera from the feature. High % = the feature still remembers the camera (bad for ReID). Chance = 24% |

### Each row in plain words

1. **Does the proposed loss help?** Test set: 49.31 vs baseline 51.24, **1.93 worse**. Practice exam: λ = 1 → 70.77, 0.1 → 72.21, 0.01 → 72.30, and jepa (λ = 0, term off) 72.27. *The less of the proposed loss, the better, so the best setting is "off".*
2. **Does the direction matter?** random (same extra weight, random directions): +0.07. tangent (camera directions): −1.93. *The camera directions cause the damage, not "any extra loss".*
3. **Flipped sign (invariant)?** At λ = 1, 4.80 worse on test: it erased camera information but also identity. Practice exam: λ = 0.1 → 73.16 vs jepa 72.27 (+0.9). *Might help at lower strength, but not checked on the real test; one seed, small practice set.*
4. **World-model averaging, laptop:** +2.65, +3.28, +2.22 over 3 seeds; average +2.72. *All seeds agree: the one solid positive result.*
5. **Same, on MSMT17:** 12.58 → 14.21, all 3 seeds improved. *Holds on cameras never seen.*
6. **Same, full training (Kaggle):** 90.21 → 86.74 on Market, 18.98 → 16.14 on MSMT17. *For a strong model it hurts; rows 4–5 don't scale up.*
7. **jepa vs baseline, full training:** 90.21 vs 89.49 (+0.7), one seed. *Laptop seeds varied by about 0.2–0.5, so one run can't show whether +0.7 is real.*

**One-sentence summary:** the proposal's loss hurts ReID because cameras are noise here, not signal; averaging with the world model helps a weak model but not a strong one.

---

# Part 3: Files, design choices and self-distillation

## 3.1 The `metrics.json` files

Every run folder has a `metrics.json`, the run's report card, written by `train.py` after training and testing. Calculations are in [reid/evaluate.py](reid/evaluate.py).

### One file explained: `results/jepa_s0/metrics.json`

```
① TEST SCORES, PLAIN FEATURE
  "mAP": 51.05,              quality of the whole ranked list (0–100, higher = better)
  "num_query": 3368,         search photos scored
  "num_gallery": 15913,      photos searched through
  "Rank-1": 73.49,           % of queries whose top result is the right person
  "Rank-5": 87.65,           % with a right person in the top 5
  "Rank-10": 91.81,          % with a right person in the top 10
  "cam_probe_acc": 80.05,    % of the time a simple classifier guesses the CAMERA from the feature
  "cam_probe_chance": 24.42, what always guessing the most common camera would get

② THE SAME TESTS, CANONICAL FEATURE (world model averages over 6 cameras)
  "canon_mAP": 53.89, "canon_Rank-1": 75.62, ... "canon_cam_probe_acc": 36.38, ...

③ LABELS
  "run": "jepa_s0", "method": "jepa",
  "split": "test (official Market-1501 query/gallery)",   real test, or practice (val)
  "seed": 0,
  "train_minutes": 14.55     training time only

④ "args": EVERY SETTING THE RUN USED (a full recipe, so the run can be repeated)
```

**How a score is computed:**
1. Each photo becomes a feature, computed for the photo and its mirror image, then averaged (makes features more stable).
2. For one query, every gallery photo gets a **cosine similarity** (1 = identical direction, 0 = unrelated), and the gallery is sorted from most to least similar.
3. **Same person + same camera gallery photos are removed first**, because finding them is too easy. Every match that counts is across cameras.
4. Rank-k and AP come from where the correct matches land; then they are averaged over queries.

- **mAP is lower than Rank-1** (51 vs 73) because Rank-1 only needs the first hit right, while mAP needs *all* matches near the top.
- **`num_query`** counts queries with at least one valid match. A query with none gets `NaN` and is skipped (the lines `if not hit.any(): aps.append(np.nan)` in `evaluate.py`). On Market's test set all 3,368 are valid.
- **`num_gallery` is 15,913, not 19,732**, because "junk" images (person −1) are dropped, as the benchmark requires. "Distractor" images (person 0) stay in to make the search harder.

### The "args" settings

| Setting | Value | Meaning |
|---|---|---|
| `method` | jepa | Which method |
| `data` | data/Market-1501-v15.09.15 | Dataset folder (a `/kaggle/input/...` path on Kaggle runs) |
| `out` | results | Where the run folder was written |
| `name` | null | `null` = the automatic name `<method>_s<seed>` |
| `iters` | 1500 | Number of training steps |
| `P`, `K` | 16, 4 | Each batch = 16 people × 4 photos |
| `unfreeze` | 2 | CLIP blocks trained (2 = laptop, 12 = Kaggle "u12") |
| `lr` | 1e-05 | Step size for CLIP blocks: small, to keep pretrained knowledge |
| `head_lr` | 0.00035 | Step size for new layers: larger, they start from scratch |
| `w_pred` | 1.0 | Weight of the prediction loss |
| `lam_t` | 1.0 | Tangent term weight. **Recorded for every run, used only by tangent and random** |
| `lam_inv` | 1.0 | Invariance weight. **Used only by invariant** |
| `ema` | 0.995 | How slowly the teacher follows the student |
| `tangent_warmup` | 0.1 | Extra terms switch on after 10% of training (iteration 150) |
| `seed` | 0 | Randomness starting number |
| `val_ids` | 0 | 0 = real test set; 100 = 100 hidden training people (practice exam) |
| `max_ids` | 0 | 0 = all 751 training people |

### How the other files differ

| File | Difference |
|---|---|
| `results/baseline_*/metrics.json` | **No `canon_*` lines**: the baseline has no predictor |
| `results/val_*/metrics.json` | `split` = val, `val_ids` = 100, `num_query = num_gallery = 1594` (each photo of the 100 hidden people searches all the others). Scores are much higher (~72 mAP). **Compare only with other val files** |
| `results/<run>/metrics_msmt17.json` | From [eval_cross.py](eval_cross.py): Market-trained model tested on MSMT17, no retraining. 11,659 queries, 82,161 gallery photos, 15 cameras (chance 14.4%). No `args` or `train_minutes`, because no training happened |
| `results/*_u12/metrics.json` | Same format, from Kaggle: `unfreeze` 12, `iters` 6000 |
| `results_check/check/metrics.json` | A **pipeline test**: 30 iterations, 0.31 minutes of training. Its numbers are meaningless; never report them |

**Worth noticing:** in `val_inv_l0.1`, `canon_cam_probe_acc` is 24.87, exactly the chance level, so the canonical feature erased the camera completely on the practice set. The same holds for every val run except `val_tangent_l1` (37.6%).

### Cautions

- **Round when reporting:** 51.049574981542435 → 51.05.
- **`train_minutes` is not always comparable:** `jepa_s1` shows 57.69 because two jobs shared the GPU for a while ([DECISIONS.md](DECISIONS.md) entry 27). Its scores are fine.
- **To compare runs, `split`, `unfreeze` and `iters` must match.**
- [make_report.py](make_report.py) collects all files into [results/summary.md](results/summary.md).

## 3.2 "Cameras are noise" and "averaging" explained

**Signal** = information that helps the task. **Noise** = information that gets in the way.

The ReID task is: *is this the same person?* Two photos of the same person, from camera 1 (sunlight, front view) and camera 5 (shade, side view), look different because of the **camera**: lighting, angle, background, colour tint. None of that says who the person is; it only makes the same person look like two people. So camera information is noise for ReID. Even before training, a camera change cut same-person similarity from 0.775 to 0.718, almost half the way to "different people" (0.654).

In the original proposal, the "action" was a robot's motor command, and what the action changes is exactly what the robot must understand. There, action information is signal.

**Why the proposal's loss hurts ReID:** the loss says "pay extra attention to action directions". In robotics that means extra attention to signal (helpful). In ReID the action became the camera, so it means extra attention to noise (harmful). Result: −1.93 mAP, and 49% of the feature described the camera instead of the person.

**Averaging with the world model:** the predictor can answer "how would this person look to camera c?". Ask it for all 6 cameras and take the mean:

```
feature of photo → "as camera 1 would see it"  ┐
                 → "as camera 2 would see it"  │
                 → ...                         ├→ average of the 6 = final feature
                 → "as camera 6 would see it"  ┘
```

The average keeps what the 6 answers share (the person) and washes out what differs (each camera's style). Like 6 recordings of one song on 6 different cheap speakers: averaged, each speaker's distortion fades and the song remains. Every photo ends up seen from the same "average camera" viewpoint: **canonicalisation**.

**Weak vs strong model:**
- **Weak** (laptop, 51 mAP): its features still hold a lot of camera noise. Averaging removes it, and the score rises about 2.7.
- **Strong** (Kaggle, 90 mAP): it has mostly learned to handle cameras itself, so little noise is left. The predictor's slightly imperfect answers blur fine details, and the score drops 3.5 (a best guess, not proven).

## 3.3 If the camera is noise, why use camera information?

**You have to know what the noise is before you can remove it.** Noise-cancelling headphones record the noise to cancel it.

| Where the camera label is used | What for |
|---|---|
| **Training only:** pick a partner from a *different* camera | Gives "same person, different camera" examples |
| **Training only:** the predictor gets the camera number | So it learns *what a camera change does* |
| **Training only:** the tangent field Q | Finds *which directions* are camera directions |
| **Test time** | **Not used at all** |

What matters is what you *do* with that knowledge:
- **tangent** told the model to pay *extra attention* to camera directions, using noise as if it were signal, and it hurt (−1.93).
- **invariant** told the feature to *stay out of* camera directions, and **canonicalisation** *averaged the camera away*. Both use the noise to remove it, the right way round. Canonicalisation helped the small model.

## 3.4 Why not change the model, since Kaggle is available?

**a) Why not a different backbone?**
- The research question was "does *this loss* help?", not "which backbone is best?". A fair test keeps everything else the same, so all methods share one backbone.
- CLIP ViT-B/16 is the backbone of CLIP-ReID (90.5 mAP). The Kaggle baseline reached 89.5, close to the published level.
- Changing the backbone means redoing every run.

**b) Why not run everything on Kaggle with full training?** A fair criticism.
- Kaggle gives a **limited number of GPU hours per week** and at most **12 hours per session**. All five methods at full training were estimated at about 10 GPU hours, so only baseline and jepa were run there.
- That check showed canonicalisation **reverses** at full training, so **laptop results don't tell you what happens at full strength**.

**Recommendation:** with quota left, run the remaining three methods at full training:

```
python kaggle/kgl.py push --method tangent random invariant --unfreeze 12 --iters 6000 --name u12
```

This gives the full five-way comparison at full strength (roughly 5–6 GPU hours; check the quota first).

## 3.5 Why use the 4 GB laptop GPU at all?

The project started on the laptop; Kaggle was added later (set up Nov 22, real runs Nov 28).

| | Laptop (RTX 2050, 4 GB) | Kaggle (T4, 16 GB) |
|---|---|---|
| Cost | Free, unlimited | Weekly hour limit |
| Time per run | ~15 min | ~40–55 min |
| Debugging | Instant | Push, wait, download logs |
| Good for | Many cheap runs: seeds, λ sweeps, code tests | A few decisive full-strength runs |

About 20 runs were done on the laptop; that many on Kaggle would have used several weeks of quota.

**Honest weakness:** the laptop trains only 2 of 12 blocks, so its model is weak (51 vs 89.5 mAP), and its results may not hold for a strong model, as happened with canonicalisation. **Present laptop results as "small-scale" and Kaggle results as the real-scale check.**

## 3.6 Is this work like a JEPA-style world model?

The JEPA idea: (1) **encode** real frames into a latent space, (2) **predict** future scenes in that latent space, not in pixels, (3) **run downstream tasks** on those latent features.

### a) Were the real images encoded into a latent space? With what model?

**Yes.**
- **Images:** real Market-1501 pedestrian photos, resized to 256×128.
- **Encoder:** **CLIP ViT-B/16**, pretrained by OpenAI on 400 million image–text pairs ([reid/model.py](reid/model.py)). 12 transformer blocks; laptop trains the last 2, Kaggle all 12.
- **Latent:** 768 numbers per photo (`z`, the CLS token output).
- **Two encoders, as in JEPA:** the **student** makes the latent used for prediction and ReID; the **teacher** (EMA copy of the student) makes the target latents.

**Difference:** JEPA's encoder is trained *only* by prediction, with no labels. This encoder is trained mainly by **ID + triplet loss** (person labels), with prediction added on top.

### b) Were future scenes generated or predicted from those latents?

**Predicted in latent space: yes. Future scenes: no.**

| | JEPA / world model | This repo |
|---|---|---|
| Predicts in latent space, not pixels? | Yes | **Yes**: 768 numbers, no image is generated |
| What is predicted? | The **future** or hidden image parts | **The same person seen by another camera** |
| Predictor input | Latent of current frames (+ action in a world model) | Latent of one photo **+ target camera number** |
| Time? | Yes: frame t → t+1 | **No**: still photos, camera → camera |
| Multi-step rollout / planning? | Yes in world models | **No**: one step |
| Generates pictures? | No | **No** |

```
student latent of person 2 in camera 1  +  "camera 5"
        → predictor g(z, 5)
        → predicted latent
compared with: teacher latent of a REAL photo of person 2 taken by camera 5
```

The predictor has the *form* of a world model's dynamics, `z' = f(z, a)`, but no time, no future and no rollout. It is a **one-step, camera-conditioned latent predictor**. For presentations, the accurate wording is **"a JEPA-style cross-camera latent predictor"**.

### c) Was detection and/or re-identification run on those features?

**Detection: no.** Market-1501 already comes as cropped person boxes, made by the dataset authors with a detector (DPM). Nothing in this repo detects people.

**Re-identification: yes, two ways:**
1. **On the encoder's latent (plain):** `z` → BNNeck → normalise → search. The main result for every method.
2. **On the predictor's outputs (canonical):** `z` → predictor for 6 cameras → average → BNNeck → search. The closest thing to "downstream task on predicted latents".

**Difference:** JEPA papers usually *freeze* the encoder and train a small probe (Human-JEPA: 46.4 mAP on ReID). This project *fine-tunes* the encoder with ReID labels, which is a big part of why it reaches 89–90 mAP.

### Summary

| JEPA step | This repo | Match? |
|---|---|---|
| Encode real images into a latent | CLIP ViT-B/16 → 768 numbers, student + EMA teacher | **Yes** |
| Predict in latent space, not pixels | `g(z, camera)` outputs a latent, never an image | **Yes** |
| Predict the *future* | Predicts another *camera's view* | **No** |
| Encoder trained by prediction alone | Mainly ID + triplet labels, prediction added | **Partly** |
| Downstream task on the latents | ReID on encoder latent and on predicted latents | **Yes, ReID**; no detection |

**In one line:** the project borrows JEPA's *tools* (latent prediction, EMA teacher, no pixels) but swaps *time* for *camera*. Real future prediction would need video ReID data such as MARS, considered and rejected as too large ([DECISIONS.md](DECISIONS.md) entry 1, option c).

## 3.7 Backbone and options for a stronger world-model approach

**Name check:** the backbone (image encoder) is the **CLIP image encoder**, trained with ID and triplet loss. **CLIP-ReID** is a published method built on the same encoder, with an extra text-prompt stage this project leaves out ([DECISIONS.md](DECISIONS.md) entry 5).

**Why the world model stayed small:**
- The proposal's world model was small by design: TD-MPC2's dynamics network `z' = f(z, a)` on top of an encoder. The predictor `g(z, camera)` translates that faithfully. V-JEPA was never part of the proposal.
- The project was planned for a 4 GB laptop and a short deadline. Real world-model encoders are large: the smallest V-JEPA 2 is a ViT-L, about 3.5 times the size of the CLIP encoder.
- Evidence for JEPA encoders in ReID is weak: Human-JEPA got 46.4 mAP frozen, below DINOv3 (51.5).

**Options to make it more of a world-model project:**

| Option | What it means | Cost | Novelty | Risk |
|---|---|---|---|---|
| **1. Imagine the query in the gallery's camera** | At test time, move each query's latent into the camera of each gallery photo with the predictor, then compare. Uses the world model for *imagination* | Evaluation only, on existing checkpoints | Good: no ReID paper found doing this with a self-distilled predictor | Needs the gallery photo's camera label at test time (realistic, but must be stated) |
| **2. Prediction-first training** | Stage 1: train the encoder only with cross-camera prediction, no labels (as JEPA does). Stage 2: add ReID losses | A few Kaggle runs, small code change | Medium | May collapse without the ID loss |
| **3. A real JEPA encoder as backbone** | Replace CLIP with V-JEPA 2 or I-JEPA weights | Heavy: new model code, large model on a T4, all baselines redone | Medium: Human-JEPA partly covers it | High |
| **4. Add time (video ReID)** | Use MARS and predict the next frame's latent: a true world model | Largest | Highest | Likely too big for the time left |

**Recommendation:** option 1 first: no training, runs on the existing `jepa_s0–s2` and `jepa_u12` checkpoints, uses the world model for its real purpose, and gives a new full-scale result. Option 2 next if it shows promise and quota remains. New does not mean better: option 1 may also come out negative, which would still be a legitimate finding.

## 3.8 Where does self-distillation happen, and how does it work?

**Distillation:** a "student" model learns by copying a "teacher" model's outputs instead of learning only from labels. Normally the teacher is a separate, bigger, already-trained model.
**Self-distillation:** the teacher is **a copy of the student itself**, so the model learns from its own older, smoother version. In the proposal this was the key point: ΔWAM needed an external 16B teacher, replaced here by the model's own copy.

### Where it is

It exists in `jepa`, `tangent`, `random` and `invariant`. **The baseline has none.**

| Piece | Where in the code | What it is |
|---|---|---|
| The teacher | `ema_head`, `ema_predictor` in [reid/model.py](reid/model.py) | Copies of the trainable encoder blocks and the predictor; identical to the student at the start |
| Teacher update | `update_ema` in [reid/model.py](reid/model.py), called every step in [train.py](train.py) | `teacher = 0.995 × teacher + 0.005 × student` |
| Teacher's targets | `z_t = model.ema_head(tokens)` in [train.py](train.py) | The teacher's latent for every image in the batch |
| The distillation loss | `prediction_loss(z_hat, z_t[j], ...)` in [reid/losses.py](reid/losses.py) | Pushes the student to match the teacher's latent |
| Teacher's tangent field | `camera_tangent_basis(model.ema_predictor, z_t, ...)` in [reid/losses.py](reid/losses.py) | The teacher supplies the camera directions Q |

### How it works (one step, person 2, camera 1)

1. **The student encodes the image** into a latent `z`.
2. **The teacher encodes the whole batch too**, producing `z_t`. It gets no gradients and is never trained directly.
3. **A partner is picked:** person 2, camera 5.
4. **The student predicts:** `ẑ = g(z, camera 5)`, its guess of the teacher's latent for the partner.
5. **The loss compares** `ẑ` with `z_t[partner]`. The error trains the student's predictor *and* encoder blocks. **The teacher's output is the answer the student must copy**: this is the distillation.
6. **The teacher is updated**, moving 0.5% of the way toward the student.

With 0.995, a weight's influence halves after about 138 steps, so the teacher is roughly "the student averaged over the last few hundred steps".

### Why learning from your own copy isn't pointless

- **The teacher is steadier.** The student jumps at every step; the averaged teacher gives stable targets.
- **Student and teacher see different photos.** The student sees camera 1 and must match the teacher's latent of camera 5, so it learns "a person's latent should be predictable across cameras".
- **The slow teacher prevents collapse.** A fast-moving target would let both agree on a useless answer (the same latent for everyone). The ID and triplet losses also guard against it.

### The teacher's two jobs

1. **Supply targets** (steps 2–5): the standard use, as in BYOL, DINO and JEPA.
2. **Supply the tangent field Q:** the teacher's predictor is asked about cameras 1–6, and the differences give the camera directions. This is the "self-distilled tangent field" in the title, the part that can be called new.

### What isn't self-distillation

- **ID and triplet losses** learn from person labels, not from the teacher.
- **Test time:** the teacher is discarded; only the student is used. Its weights are still saved in `ckpt.pt`, which roughly doubles checkpoint size.

### How much it mattered

`jepa` = baseline + self-distillation: −0.13 mAP on the laptop (3 seeds), +0.7 on Kaggle (1 seed). Both within noise. The person labels do nearly all the teaching.

## 3.9 What is the camera probe? Is it guessing faces? Is the chance value a penalty?

### Guessing the camera

A **separate test, done after training**, unrelated to recognising people. It asks: **"Can you tell which of the 6 cameras took this photo, just from its feature?"**

How it works (`camera_probe` in [reid/evaluate.py](reid/evaluate.py)):
1. Take up to 6,000 gallery features of the trained model.
2. Split the **people** into two halves.
3. Train a simple classifier (logistic regression) on the first half: feature → camera number.
4. Test it on the second half, people it has never seen. The % correct is `cam_probe_acc`.

Splitting by people stops the classifier from cheating ("person 2 was mostly in camera 1"). It must find real camera traces: lighting, colour tint, background, angle.

ReID wants features about the *person*, not the *camera*. High probe accuracy = the feature remembers the camera (bad); close to chance = it has forgotten the camera (good).

### Is it guessing faces?

No:
- **The probe guesses the camera**, always one of 6 numbers.
- **ReID itself doesn't use faces.** Market-1501 photos are small whole-body crops (256×128) from surveillance cameras, where faces are tiny, blurry or turned away. The model recognises people mostly by **clothes, colours, body shape and carried items**.

| | ReID (mAP, Rank-1) | Camera probe |
|---|---|---|
| Question | Which gallery photos show the same **person**? | Which **camera** took this photo? |
| Answer | A ranked list of photos | One of 6 camera numbers |
| Higher is | Better | **Worse** (more camera noise left) |

### Is `cam_probe_chance` a penalty or a reward?

**Neither.** It isn't used in training and doesn't change the model. It is a **reference number**: the accuracy of a dumb guesser that ignores the feature and always says the most common camera.

**Example:** the probe's test half has 1,000 photos and the busiest camera took 244 of them. Always answering "that camera" is right 244/1,000 = **24.4%**. It isn't 1/6 = 16.7% because cameras took different numbers of photos (camera 4 has only 7%).

| `cam_probe_acc` | Meaning |
|---|---|
| 80% (plain jepa) | Far above 24.4%: strongly remembers the camera |
| 36% (jepa, canonical) | Much closer to 24.4%: most camera information removed |
| 24.4% (some val runs, canonical) | Equal to chance: camera information essentially gone |

**Warning:** a low probe score doesn't guarantee better ReID. `invariant` lowered the probe from 80% to 70% but lost 4.8 mAP, because it removed identity information too.

## 3.10 What is the `data/fake` folder?

A **tiny fake dataset made only to test the code**, generated by [tests/make_fake_market.py](tests/make_fake_market.py):

```
python tests/make_fake_market.py data/fake
```

It copies Market-1501's folder layout and filename format, so the code can't tell it is fake:

| Folder | Images | Fake "people" |
|---|---|---|
| `bounding_box_train` | 240 | 20 people (odd numbers 1–39) × 6 cameras × 2 photos |
| `query` | 120 | 20 other people (even numbers 2–40) × 6 cameras × 1 photo |
| `bounding_box_test` | 240 | the same 20 even-numbered people × 6 cameras × 2 photos |

**Why solid colours:**
- **Each fake person is one colour.**
- **Each fake camera shifts the brightness** (camera 1 darker, camera 6 brighter), imitating "same person, different camera".
- **Random speckle noise** makes every photo slightly different.

**Why it exists:** to check that every script runs end to end, in seconds, without the real dataset. It is used after code changes, before spending laptop time or Kaggle GPU hours (README section 3):

```
python train.py --method tangent --data data/fake --out results_fake --iters 30 --P 8
python make_report.py results_fake
```

Results go to `results_fake/`, separate from `results/`.

**Its accuracy numbers mean nothing**, because the "people" are colours. It was only used for mechanical checks, for example that the tangent term reduces error in the camera directions as designed ([DECISIONS.md](DECISIONS.md) entry 11). Never report numbers from `results_fake/`.

---

# Part 4: The source paper and the design, explained again

## 4.1 What did the ΔWAM paper tell us?

Source: *"ΔWAM: Distilling Action Tangent Fields into World Action Models"*, Ke Wu and 8 co-authors, arXiv:2610.09734, October 2026. The full text was read except the appendix, which is not online. The "Δ" (delta) stands for "change".

**In one sentence:** ΔWAM teaches a robot model to focus on the parts of the future that its own action actually changes, instead of the parts that stay the same anyway.

### What is a WAM?

A **World Action Model** is a robot policy (the part that decides what the robot does) trained to do two things:
1. **Output actions:** the next few robot movements, from the current camera image, the instruction (e.g. "put the bowl on the plate") and the robot's joint positions.
2. **Predict the future video:** what the scene will look like next.

The video prediction is extra homework that gives the model far more to learn from than actions alone. At deployment only the actions are used; no video is generated. Their base model is **Fast-WAM**, built on a 5-billion-parameter video model.

### The problem they found

Most of a predicted future is easy: the background, the camera view and untouched objects look almost exactly like the current frame. A model can get a low video error by copying those parts **without learning what its own action does**. In their words, video prediction "rewards predictability rather than control relevance."

### Their fix: the action tangent field

A single demonstration has one action and one outcome, so it never shows what would have happened with a slightly different action. So they ask a separate model:

1. A large **action-conditioned world model** (16 billion parameters, from NVIDIA's Cosmos family) generates the future for the real action.
2. It generates the future again **8 times with slightly changed actions**.
3. Each change in the future is divided by the change in the action: a "tangent", the direction of change per unit of action.
4. The 8 change directions are combined into an orthonormal basis **Q** (at most 8 directions), pointing along "the parts of the future the action controls".

This is computed **once, offline, before training**. The big model isn't needed during training or deployment.

### The loss (the formula this project kept)

```
L = (λ_R / D)·‖e‖²  +  (λ_T / r)·‖Qᵀe‖²
```

- **e** = predicted future minus real future.
- **First term:** the normal error, spread over all D numbers of the future.
- **Second term:** extra penalty on the error along the Q directions (r = number of directions).
- In plain words: "predict everything, but be especially accurate about what the action changes".

It is added to the normal action loss. The paper's main text does not give the λ values.

### Results

| Benchmark | Fast-WAM (before) | ΔWAM | Note |
|---|---|---|---|
| LIBERO-Plus (robustness test, success rate) | 51.5% | **87.8%** | 2.1 points above the strongest baseline, π0.5 (85.7%) |
| Same, **without** the tangent term (0 perturbations) | – | 79.0% | 4 perturbations → 85.1%, 8 → 87.8% |
| RoboTwin 2.0-Plus | 72.7% | 79.3% | |
| Real robots (4 tasks) | – | best on all 4 | e.g. tube insertion 0.79 vs 0.58 for π0.5 |

The ablation is the key evidence: switching off the tangent term loses 8.8 points.

**Their stated weakness: camera and layout changes.** On LIBERO-Plus the camera-change score is only 60.9% and layout 58.4%, against 86–96% for other perturbation types. On RoboTwin 2.0-Plus camera is 19.1%, "the clearest weakness". Their reason: a big viewpoint change takes the input outside the small neighbourhood the tangent estimate covers.

### How this project follows it, and where it differs

| | ΔWAM | This project |
|---|---|---|
| Task | Robot control | Person ReID |
| "Action" | Robot motor command | Change of camera |
| Who finds Q | An **external** 16B world model | The model's **own EMA copy** (self-distilled) |
| How Q is found | 8 small action perturbations | Ask the predictor for all 6 cameras |
| When Q is computed | Once, offline, cached | Every training step, live |
| What is predicted | The future video (as latents) | The latent of the same person in another camera |
| Loss | λ_R/D·‖e‖² + λ_T/r·‖Qᵀe‖² | **The same formula** |
| Are the Q directions useful? | Yes: what the robot controls | **No: camera effects are noise** |
| Result of the tangent term | +8.8 points | −1.93 mAP |

ΔWAM works because what the action changes is what a robot must learn. In ReID, what the camera changes is what the model should *ignore*, so the same loss hurts. ΔWAM's own weakest case is also camera change, the very variation this project studies.

### A 30-second version to say out loud

> "ΔWAM trains robot models that also predict future video. Its authors noticed most of the future is static background, so the model learns little about its own actions. They used a large external world model to find which parts of the future change when the action changes, the 'action tangent field', and put extra loss weight on errors there. That took success on LIBERO-Plus from 51.5% to 87.8%, and removing the tangent term drops it to 79%. My proposal was to remove the external 16-billion-parameter model and let the model's own EMA copy estimate those directions. In ReID the 'action' is the camera, and I found the same loss hurts, because camera directions are noise for identity, not signal."

Not in the paper's main text, in case you are asked: the λ values and the GPU count.

## 4.2 What is BNNeck?

**BNNeck ("Batch-Normalisation neck") is one BatchNorm layer between the encoder's output `z` and the ID classifier, so that the two ReID losses each get the version of the feature that suits them.** It comes from *"Bag of Tricks and a Strong Baseline for Deep Person Re-identification"* (Luo et al., 2019) and is part of the standard ReID recipe.

### Where it sits

```
image → CLIP encoder → z (768 numbers)
                        │
                        ├──► triplet loss (uses z directly)
                        │
                        └──► BNNeck → f = BNNeck(z)
                                       │
                                       ├──► classifier → ID loss (uses f)
                                       └──► test time: normalize(f) = the search feature
```

In the code ([reid/model.py](reid/model.py)) it is `nn.BatchNorm1d(768)`, with its shift term frozen.

### What it does to the numbers

For each of the 768 dimensions, BatchNorm:
1. **subtracts the mean** of that dimension (over the batch during training),
2. **divides by its standard deviation**, so every dimension has a similar spread,
3. **multiplies by a learned scale** γ (the shift β is frozen at 0 here).

**Example:** dimension 17 has values around 5.0 ± 2.0 in the batch. A value of 7.0 becomes (7.0 − 5.0) / 2.0 = 1.0, times γ. A dimension with values around 0.01 ± 0.001 is also rescaled to roughly ±1, so no dimension dominates just because its raw numbers are large.

At test time there is no batch, so it uses the **running mean and variance** saved during training.

### Why ReID needs it

| Loss | Measures | Wants |
|---|---|---|
| Triplet loss | **Euclidean distance** between features | Features free to spread anywhere, same-person features close together |
| ID loss (classifier) | **Angles**: which class direction the feature points to | Features centred and evenly scaled, separated by direction |

On the same vector the two losses pull against each other. BNNeck gives each its own view: triplet on `z`, ID on the normalised `f`. Search with normalised `f` and cosine similarity then works well, because `f` was trained to be separated by direction.

### Where it matters in this project

- **Every method uses it**, including the baseline; it is not new.
- **The invariance loss** penalises `f`, not `z`. BNNeck rescales each dimension, so the camera directions Q (found in `z`-space) are converted into `f`-space first: `basis_to_bnneck` in [reid/losses.py](reid/losses.py).
- **A possible cause of the canonicalisation drop at full scale:** BNNeck's saved mean and variance were measured on `z`, but canonicalisation feeds it the predictor's averaged output. If that output's scale differs, BNNeck distorts it. An untested guess, listed in section 10.3 of the project report.

## 4.3 Why five methods?

Each method answers **one yes/no question**, and each is the previous one with **one thing added or changed**, so any difference in score has a single cause.

### The analogy: testing a new fertiliser

| Pot | What it gets | Question it answers |
|---|---|---|
| 1 | Soil + water only | How tall do plants grow normally? |
| 2 | + plain plant food | Does feeding at all help? |
| 3 | + **my special fertiliser** | Does my idea help? |
| 4 | + the same amount of a **random powder** | Is it my ingredient, or just "adding more stuff"? |
| 5 | + my fertiliser used the **opposite way** | What if I used it the other way round? |

### The five methods

| Method | What it adds | Question | Compared with |
|---|---|---|---|
| **baseline** | Normal ReID training (ID + triplet loss) | What score with no new idea? | – (the reference) |
| **jepa (A)** | + predict the person's latent in another camera, with the EMA teacher | Does the self-distillation part alone help? | baseline |
| **tangent (B)** | + **the proposal's extra weight** along the camera directions Q | Does the proposal's loss help? | jepa |
| **random (control)** | + the **same amount** of extra weight along **random** directions | Is it the *camera* directions, or just extra loss? | tangent |
| **invariant (D)** | jepa + a penalty that pushes the feature **away** from the camera directions | Does the opposite use work better? | jepa |

### Why each one is needed

- **Without baseline**, there is nothing to compare against.
- **Without jepa**, a change in tangent could come from the prediction part or the tangent part; jepa separates them.
- **Without random**, a skeptic could say "any extra loss would do that". random gets exactly the same extra weight in meaningless directions. This is the most important comparison for the claim.
- **Without invariant**, only one direction of the idea would be tested. In robotics the action directions are useful; in ReID the camera directions are noise, so the opposite version had to be tested too.

### What they showed

| Comparison | Result | Answer |
|---|---|---|
| jepa vs baseline | −0.19 mAP | Self-distillation alone: **no change** |
| tangent vs jepa | 49.31 vs 51.05 | Proposal's loss: **hurts** |
| tangent vs random | 49.31 vs 51.31 | The **camera directions** cause the harm, not the extra weight |
| invariant vs jepa | 46.44 vs 51.05 | Opposite way, at full strength: **also hurts** (it removes identity too) |

With only "tangent scored lower" you cannot say why. With all five you can: the camera directions specifically make the model attend to camera noise.

### Why the letters skip C

A, B, C and D were the four candidate ideas planned at the start ([METHOD.md](METHOD.md)). **C**, "remove the camera directions from the features at test time", was not built: choosing how many directions to remove could only be tuned on the test set, which would be unfair. The others kept their original letters.

## 4.4 The tangent field, explained again

**For one photo, the tangent field is the set of directions in which the model's description of that person moves when only the camera changes.**

### A picture to keep in mind

The 768 numbers describing a photo are like a point on a giant map, and photos of the same person should land close together. Ask: *"Where would this point move if the same person were seen by camera 1? 2? … 6?"*

```
                 • cam 3
      • cam 1         
            ★  ← the person's average position
   • cam 6         • cam 2
        • cam 5   • cam 4
```

The six answers spread around a centre. **The directions of that spread are the tangent field**: which way the point slides when only the camera changes and the person stays the same.

### How it is computed (4 steps)

1. Take the teacher's description of the photo (768 numbers).
2. Ask the teacher's predictor 6 times: "what would this look like in camera 1 … 6?" → 6 points.
3. Subtract their average → 6 arrows pointing out from the centre.
4. 6 arrows that add up to zero cover only **5 independent directions**, cleaned up into the set **Q** (768 × 5).

It is recomputed for every photo, because a person in a white shirt may change with the camera differently from a person in black. A different set of directions for every photo is why it is a **field**.

### Why "tangent"?

In maths a tangent is the **direction of change**: turn a knob slightly and see which way the result moves. Here the knob is the camera. Strictly, cameras are 6 separate choices, not a smooth knob, so this is a "difference between cameras" rather than a true tangent.

### Why build it?

- **Origin (ΔWAM, robots):** most of a robot's predicted future does not depend on its action. The tangent field shows which parts do, and the loss puts extra weight there. That took robot success from 51.5% to 87.8%.
- **The new idea:** ΔWAM needed a separate 16-billion-parameter model to find those directions. Here the model's **own EMA copy** finds them: the self-distilled part.

| Use in ReID | Method | Result |
|---|---|---|
| **Extra weight** on prediction error along the camera directions (the proposal's loss) | tangent | −1.93 mAP: the model started *paying attention* to the camera |
| **Push the feature away** from the camera directions | invariant | −4.80 mAP at full strength: it also removed identity |
| **Measure** how much of the feature lies in the camera directions | all methods | tangent 49%, jepa 12.5%, chance 0.65% |

### The key point

The tangent field itself works: it really finds the camera directions. The problem is what the proposal's loss does with them. In robotics those directions are **useful** (what the robot controls); in ReID they are **noise** (light, angle, background). Telling the model to focus on them made person matching worse.

## 4.5 How does the world model help ReID?

**Honest answer: only in one specific case.**

### What "world model" means here

The small predictor **g(z, camera)**. Given a person's description (768 numbers) and a camera number, it predicts how that person would be described if seen by that camera: *"This is person A seen by camera 1. What would they look like from camera 5?"* The "world" is the six cameras; the "action" is switching cameras.

### The three ways it was meant to help

**1. As extra training homework (jepa).** Idea: if the encoder must make each person predictable across cameras, its features should hold up when the camera changes. Result: **no measurable help**: −0.13 mAP against the baseline over 3 seeds, +0.7 at full scale with one seed, both within noise. The person labels already do almost all the teaching.

**2. By finding the camera directions (tangent, invariant).** Idea: the world model's EMA copy shows which feature directions are camera effects, and the loss uses them. Result: **it hurt**: tangent −1.93 mAP, invariant (full strength) −4.80 mAP.

**3. At test time, by averaging out the camera (canonicalisation): the one place it helped.** For each test photo, ask the world model for all 6 cameras and average the answers. Each camera's style differs, so averaging washes it out and the person stays. It needs no camera label for the test photo.

```
photo of person A → world model → as camera 1 ┐
                                → as camera 2 │
                                → ...         ├→ average → search with this
                                → as camera 6 ┘
```

| Setting | Normal search | With world-model averaging | Effect |
|---|---|---|---|
| Small model (laptop), 3 seeds | 51.13 mAP | 53.97 mAP | **+2.72, helped** |
| Small model, new dataset (MSMT17) | 12.51 | 14.12 | **+1.6, helped** |
| Fully trained model (Kaggle) | 90.21 | 86.74 | **−3.47, hurt** |
| Fully trained model, MSMT17 | 18.98 | 16.14 | **−2.84, hurt** |

In every case it removed camera information: the camera could be guessed 80% of the time before and only about 36% after (laptop model).

### Summary

| Role of the world model | Helped ReID? |
|---|---|
| Extra training homework | No (no change) |
| Finding camera directions for the loss | No (hurt) |
| Averaging away the camera at test time, weak model | **Yes (+2.72 mAP)** |
| Same, fully trained model | No (−3.47 mAP) |

**Why only the weak model (best guess, not tested):** the weak model still carries a lot of camera noise, so removing it helps. The fully trained model already ignores most camera effects, so averaging mainly blurs small details that identify the person.

**One untested way it could still help: imagination.** Before comparing a query with a gallery photo, move the query into that gallery photo's camera, so both are compared "as seen by the same camera". This is next step 3 in the project report.

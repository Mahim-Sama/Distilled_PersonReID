# EDA of Market-1501

Run with `python eda.py --features` (2026-11-21). Figures are in `results/eda/`, and every number is in `results/eda/eda_numbers.json`. The dataset is the Kaggle copy at `data/Market-1501-v15.09.15`.

## The short version

1. **The dataset is complete and clean.** Every count matches the published numbers, no image is corrupt, and no identity leaks between train and test. One quirk: 24 files end in `.jpg.jpg`. The training code reads them correctly.
2. **The training data feed the camera predictor well.** Every training identity appears in at least 2 cameras. In simulated training batches, 97.7% of images get a prediction partner from a *different* camera. No change to the sampler is needed.
3. **Camera 4 is the weak spot.** It has only 7% of the images and the fewest shared identities with every other camera. The predictor learns camera-4 effects from the least data.
4. **Untrained CLIP features already encode the camera strongly.**
   - A linear probe recovers the camera 68.6% of the time, against 23.9% chance.
   - Two photos of the same person from different cameras are clearly less similar than two from the same camera. The drop is about half the gap between "same person" and "different people".
   - This supports the project's premise that camera is a real nuisance to remove.

## A. Integrity

| Split | Images | Identities | Junk (-1) | Distractors (0) | Published |
|---|---|---|---|---|---|
| train | 12,936 | 751 | 0 | 0 | 12,936 / 751 ✓ |
| query | 3,368 | 750 | 0 | 0 | 3,368 / 750 ✓ |
| gallery | 19,732 | 750 | 3,819 | 2,798 | 19,732 ✓ |

- **Leakage:** 0 identities are shared between train and test. Every query identity is in the gallery.
- **Files:** all 36,036 images open without error, and all are 64×128 pixels. The code upscales them to 128×256, twice the original size, so fine detail cannot be recovered.
- **Doubled extension:** 24 files end in `.jpg.jpg` (6 query, 18 gallery; 19 of them are person 1488). The loader in `reid/data.py` matches `*.jpg` and parses the name from the start, so it already counts them correctly: `[12936, 3368, 15913]`. Only the stricter pattern in `eda.py` had to be widened.

## B. Identities

- **Images per training identity** (`B4_images_per_identity.png`): min 2, median 15, max 72.
  - 15 identities (2%) have fewer than K=4 images, so the batch sampler repeats an image for them.
  - *Takeaway:* repetition is rare and doesn't matter.
- **Correct matches per query** (`B5_matches_per_query.png`): after the protocol removes same-camera matches, each query has 1 to 68 correct gallery images (median 13). No query has zero, and 18 have exactly one.
  - *Takeaway:* mAP rewards ranking *all* of a median 13 correct images highly, while Rank-1 needs only one. Expect mAP to be clearly lower than Rank-1, and to react more to camera invariance.

## C. Cameras

- **Images per camera** (`C6_images_per_camera.png`): the split shares are similar across train, query and gallery. Camera 6 is the largest (25% of train) and camera 4 the smallest (7%).
- **Cameras per training identity** (`C7_cameras_per_identity.png`):

  | Cameras | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|
  | Identities | 50 | 105 | 214 | 301 | 81 |

  None appears in only 1 camera; the mean is 4.3.
  - *Takeaway:* every identity can supply a cross-camera prediction target.
- **Camera pairs** (`C8_camera_pair_matrix.png`): the number of identities seen in both cameras of a pair ranges from 141 (cameras 4 and 6) to 605 (cameras 1 and 3). Every pair involving camera 4 has 228 or fewer.
- **Simulated training batches** (`C9_sampler_partner_pairs.png`): 1,000 batches with the real sampler (P=16, K=4) and the real partner choice from `train.py`.
  - 97.7% of images get a partner from another camera.
  - In 2.3% of identity slots, all 4 images come from one camera, and the code falls back to a same-camera partner.
  - Camera 4 is the *target* of only 4% to 15% of partners from each other camera.
  - *Takeaway:* the predictor gets plenty of cross-camera signal, except into camera 4.

## D. Appearance

- **Identity grid** (`D10_identity_camera_grid.png`): six random identities (seed 0, not hand-picked) with one image per camera. It shows changes in viewpoint, lighting and background for the same person. Use it in the demo to show what "camera change" means.
  - One case to mention: id 516's camera-6 image shows a different outfit colour (yellow top). That is either a label error or strong lighting, and either way ReID has to cope with it.
- **Brightness and contrast per camera** (`D11_per_camera_brightness_contrast.png`): medians differ by about 13 grey levels in brightness (camera 1 darkest) and about 9 in contrast. Camera 6 has by far the widest spread.
  - *Takeaway:* the global colour differences between cameras are real but modest next to the variation within a camera. This chart cannot say whether the camera effect in the features below comes from colour, background or viewpoint.

## E. Raw CLIP features, before any ReID training

3,000 random training images, CLIP ViT-B/16 latent `z` (the input the predictor sees), L2-normalised.

| Measure | Value |
|---|---|
| Camera probe accuracy (trained on half the identities, tested on the other half) | **68.6%** (chance 23.9%) |
| Share of feature variance explained by camera | 5.4% |
| Mean cosine similarity, same person, same camera | 0.775 |
| Mean cosine similarity, same person, other camera | 0.718 |
| Mean cosine similarity, different people | 0.654 |

- **Similarity drop** (`E12_similarity_by_pair_type.png`): a camera change lowers same-person similarity by 0.057. That is 47% of the 0.121 gap between "same person, same camera" and "different people". To pretrained CLIP, a person seen by another camera looks almost halfway like a stranger.
- **t-SNE map** (`E12_tsne_by_camera.png`): camera 6 forms its own clear cluster, and cameras 3 and 5 are partly grouped. Camera 6 also had the widest brightness spread in D11.
- *Takeaway:* camera is a strong signal in the features at the start of training, which supports the premise of the camera predictor, the invariance penalty and canonicalisation. 68.6% is the "before training" reference for the camera probe.
  - It is only roughly comparable with the probe in `metrics.json`. That probe uses gallery images and the trained BNNeck feature; this one uses training images and the raw latent.

## Limits of this EDA

- The camera probe and t-SNE use one random sample of 3,000 images (seed 0). The t-SNE layout itself carries no meaning beyond which points group together.
- Variance explained by camera is a simple between-group measure. It does not separate camera from the identities each camera happens to see.

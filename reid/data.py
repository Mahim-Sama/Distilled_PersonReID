"""Market-1501 loading, identity-balanced batch sampling, and GPU augmentation.

Market-1501 file names look like  0002_c1s1_000451_03.jpg
    0002 -> person ID        c1 -> camera 1 (of 6)
IDs of -1 are "junk" detections and are dropped. ID 0 marks distractors
(background / wrong detections) that stay in the gallery, as in the standard protocol.
"""
import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

H, W = 256, 128  # standard ReID input size (tall and narrow, like a pedestrian)
# CLIP's own normalisation constants.
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
_NAME = re.compile(r"([-\d]+)_c(\d)")

TRAIN, QUERY, GALLERY = "bounding_box_train", "query", "bounding_box_test"


def list_split(root, split):
    """Return [(path, person_id, camera_id 0..5), ...] for one dataset folder."""
    folder = os.path.join(root, split)
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    if not files:
        raise FileNotFoundError(
            f"No .jpg files in {folder}. Expected Market-1501 at {root} "
            f"with sub-folders {TRAIN}, {QUERY}, {GALLERY}. See README.md."
        )
    items = []
    for f in files:
        pid, cam = map(int, _NAME.search(os.path.basename(f)).groups())
        if pid == -1:  # junk image, ignored by the benchmark
            continue
        items.append((f, pid, cam - 1))
    return items


def _load_one(path):
    img = Image.open(path).convert("RGB").resize((W, H), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def load_images(paths):
    """Load images into one uint8 tensor [N, 3, H, W] (kept on the CPU)."""
    with ThreadPoolExecutor(8) as pool:
        arr = np.stack(list(pool.map(_load_one, paths)))
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def split_train_val(items, num_val_ids, seed=0):
    """Hold out some TRAIN identities as a validation set (never touches the test set)."""
    pids = sorted({p for _, p, _ in items})
    rng = np.random.RandomState(seed)
    val = set(rng.choice(pids, num_val_ids, replace=False).tolist())
    return [it for it in items if it[1] not in val], [it for it in items if it[1] in val]


class PKSampler:
    """Yields batches with P identities x K images each.

    Triplet loss and the cross-camera predictor both need several images of the
    same person in every batch, which plain random sampling would not give.
    """

    def __init__(self, labels, P, K, seed):
        self.P, self.K = P, K
        self.rng = np.random.RandomState(seed)
        self.by_pid = {}
        for i, p in enumerate(labels):
            self.by_pid.setdefault(int(p), []).append(i)
        self.pids = sorted(self.by_pid)

    def batch(self):
        idx = []
        for p in self.rng.choice(self.pids, self.P, replace=False):
            pool = self.by_pid[int(p)]
            idx += self.rng.choice(pool, self.K, replace=len(pool) < self.K).tolist()
        return idx


def normalize(x_uint8):
    """uint8 [B,3,H,W] on any device -> float, CLIP-normalised."""
    x = x_uint8.float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x_uint8, gen):
    """Standard ReID augmentation, done on the GPU: flip, pad+crop, random erasing."""
    x = normalize(x_uint8)
    B = x.shape[0]
    # 1) horizontal flip with probability 0.5
    flip = torch.rand(B, device=x.device, generator=gen) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    # 2) pad 10 pixels then take a random crop of the original size
    pad = 10
    xp = F.pad(x, (pad, pad, pad, pad))
    out = torch.empty_like(x)
    oy = torch.randint(0, 2 * pad + 1, (B,), generator=gen, device=x.device).tolist()
    ox = torch.randint(0, 2 * pad + 1, (B,), generator=gen, device=x.device).tolist()
    for i in range(B):
        out[i] = xp[i, :, oy[i]:oy[i] + H, ox[i]:ox[i] + W]
    # 3) random erasing (p=0.5): blank a random rectangle, imitating occlusion
    r = torch.rand(B, 4, generator=gen, device=x.device).tolist()
    for i in range(B):
        if r[i][0] < 0.5:
            area = (0.02 + 0.38 * r[i][1]) * H * W
            ratio = 0.3 + 3.0 * r[i][2]
            eh, ew = int(round((area * ratio) ** 0.5)), int(round((area / ratio) ** 0.5))
            if 0 < eh < H and 0 < ew < W:
                y0 = int(r[i][3] * (H - eh))
                x0 = int(torch.rand(1, generator=gen, device=x.device).item() * (W - ew))
                out[i, :, y0:y0 + eh, x0:x0 + ew] = 0.0  # 0 == dataset mean after normalising
    return out

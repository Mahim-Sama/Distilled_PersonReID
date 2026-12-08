"""Create a tiny fake dataset in Market-1501 folder format, to test the code
without the real data.   python tests/make_fake_market.py <output folder>

Each fake "person" is a colour; each "camera" adds a brightness shift. Not meaningful
for accuracy, only for checking that every script runs end to end.
"""
import os
import sys

import numpy as np
from PIL import Image

root = sys.argv[1]
rng = np.random.RandomState(0)


def make(split, pids, per_cam):
    os.makedirs(os.path.join(root, split), exist_ok=True)
    for pid in pids:
        colour = np.random.RandomState(pid).randint(40, 215, 3)
        for cam in range(1, 7):
            for k in range(per_cam):
                img = np.clip(colour + (cam - 3) * 12 + rng.randint(-25, 25, (128, 64, 3)), 0, 255)
                name = f"{pid:04d}_c{cam}s1_{k:06d}_00.jpg"
                Image.fromarray(img.astype(np.uint8)).save(os.path.join(root, split, name))


make("bounding_box_train", range(1, 41, 2), 2)   # 20 identities
make("query", range(2, 41, 2), 1)                # 20 other identities
make("bounding_box_test", range(2, 41, 2), 2)
print("fake dataset written to", root)

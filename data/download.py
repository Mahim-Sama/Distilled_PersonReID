"""Download Market-1501 from Kaggle and put it where the project expects it.

    python data/download.py

Needs:  pip install kagglehub    and your kaggle.json in ~/.kaggle/
Result: data/Market-1501-v15.09.15/{bounding_box_train, bounding_box_test, query}
"""
import os
import shutil

import kagglehub

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "Market-1501-v15.09.15")
NEEDED = ("bounding_box_train", "bounding_box_test", "query")

if all(os.path.isdir(os.path.join(DEST, d)) for d in NEEDED):
    print("Already in place:", DEST)
else:
    # Downloads into kagglehub's cache (~/.cache/kagglehub) and returns that path.
    cache = kagglehub.dataset_download("iiierie/market-1501-v15-09-15")
    print("Downloaded to cache:", cache)

    # Different Kaggle uploads nest the folders differently, so search for them.
    src = None
    for root, dirs, _ in os.walk(cache):
        if all(d in dirs for d in NEEDED):
            src = root
            break
    if src is None:
        raise SystemExit(f"Could not find {NEEDED} anywhere under {cache}. "
                         "Look at that folder and tell me how it is laid out.")
    os.makedirs(DEST, exist_ok=True)
    for d in NEEDED:
        shutil.copytree(os.path.join(src, d), os.path.join(DEST, d), dirs_exist_ok=True)
    print("Copied from", src, "to", DEST)

for d in NEEDED:
    n = len([f for f in os.listdir(os.path.join(DEST, d)) if f.endswith(".jpg")])
    print(f"{d:>20}: {n} images")
print("Expected: bounding_box_train 12936, bounding_box_test 19732, query 3368")

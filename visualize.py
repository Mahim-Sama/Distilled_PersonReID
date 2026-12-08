"""Retrieval pictures: each query image with its top-5 retrieved gallery images.
Green border = correct person, red border = wrong person.

    python visualize.py --a baseline_s0 --b tangent_s0

Uses the cached rankings in results/<run>/feats.npz, so it needs no GPU.
Writes to results/vis/ :
    random_<run>.png      8 queries chosen by a fixed random seed (NOT hand-picked)
    <B>_fixes_<A>.png            queries where run A's top-1 is wrong and run B's is right
    <B>_breaks_<A>.png           queries where run A's top-1 is right and run B's is wrong
    compare_counts_<B>_vs_<A>.txt  how many queries fall in each of those groups
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from reid import data


def draw(rows, path, title):
    """rows: list of rows; each row is a list of (image path, colour or None, caption)."""
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(1.25 * ncol, 2.7 * len(rows)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, row in enumerate(rows):
        for j, (img, colour, cap) in enumerate(row):
            ax = axes[i, j]
            ax.imshow(Image.open(img).convert("RGB").resize((64, 128)))
            ax.set_title(cap, fontsize=7)
            if colour:
                ax.axis("on")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_edgecolor(colour); s.set_linewidth(3)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", default="baseline_s0")
    p.add_argument("--b", default="tangent_s0")
    p.add_argument("--data", default="data/Market-1501-v15.09.15")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    vis = os.path.join(a.out, "vis")
    os.makedirs(vis, exist_ok=True)
    query = data.list_split(a.data, data.QUERY)
    gallery = data.list_split(a.data, data.GALLERY)
    top = {r: np.load(os.path.join(a.out, r, "feats.npz"))["top_idx"] for r in (a.a, a.b)}

    def cells(run, qi, tag=""):
        qpid = query[qi][1]
        return [(gallery[g][0], "green" if gallery[g][1] == qpid else "red", f"{tag}#{k + 1}")
                for k, g in enumerate(top[run][qi][:5])]

    rng = np.random.RandomState(0)
    sample = rng.choice(len(query), 8, replace=False)
    for r in (a.a, a.b):
        rows = [[(query[q][0], None, f"query id {query[q][1]}")] + cells(r, q) for q in sample]
        draw(rows, os.path.join(vis, f"random_{r}.png"), f"{r}: 8 random queries (seed 0), top-5 retrieved")

    right = {r: np.array([gallery[top[r][q][0]][1] == query[q][1] for q in range(len(query))]) for r in top}
    fixes = np.flatnonzero(~right[a.a] & right[a.b])
    breaks = np.flatnonzero(right[a.a] & ~right[a.b])
    both_wrong = int((~right[a.a] & ~right[a.b]).sum())
    tag = f"{a.b}_vs_{a.a}"          # so comparing several pairs does not overwrite files
    with open(os.path.join(vis, f"compare_counts_{tag}.txt"), "w") as f:
        f.write(f"A = {a.a}, B = {a.b}, {len(query)} queries\n"
                f"top-1 wrong in A, right in B (B fixes): {len(fixes)}\n"
                f"top-1 right in A, wrong in B (B breaks): {len(breaks)}\n"
                f"top-1 wrong in both: {both_wrong}\n")
    print(open(os.path.join(vis, f"compare_counts_{tag}.txt")).read())
    for name, group in ((f"{a.b}_fixes_{a.a}", fixes), (f"{a.b}_breaks_{a.a}", breaks)):
        if len(group) == 0:
            continue
        pick = rng.choice(group, min(6, len(group)), replace=False)   # random within the group
        rows = [[(query[q][0], None, f"query id {query[q][1]}")] + cells(a.a, q, "A") + cells(a.b, q, "B")
                for q in pick]
        draw(rows, os.path.join(vis, f"{name}.png"),
             f"{name}: A={a.a} (cols 2-6), B={a.b} (cols 7-11). {len(group)} such queries in total")
    print("images written to", vis)


if __name__ == "__main__":
    main()

"""Exploratory data analysis of Market-1501, aimed at this project.

    python eda.py              # A-D: integrity, identities, cameras, appearance (CPU, a few minutes)
    python eda.py --features   # also E: camera information in raw (untrained) CLIP features (GPU)

Writes results/eda/: one PNG per figure, eda_numbers.json (every number below) and
eda_numbers.md (the same numbers as tables). Interpretation is in EDA.md.

File names: 0002_c1s1_000451_03.jpg = person 0002, camera 1, sequence 1, frame 451, box 3.
Person -1 = junk (ignored by the benchmark), person 0 = distractor (kept in the gallery).
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from reid import data

SPLITS = {"train": data.TRAIN, "query": data.QUERY, "gallery": data.GALLERY}
PUBLISHED = {"train": {"images": 12936, "identities": 751}, "query": {"images": 3368, "identities": 750},
             "gallery": {"images": 19732}}   # Zheng et al., ICCV 2015
# "(\.jpg)+": the Kaggle copy used here has 24 files ending in ".jpg.jpg" (counted in A1).
NAME = re.compile(r"^(-?\d+)_c(\d)s(\d)_(\d+)_(\d+)(?:\.jpg)+$")
CAMS = np.arange(1, 7)
K = 4                                          # images per identity in a training batch

# Chart styling: reference palette from the dataviz guidance (light mode).
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]     # slots 1-3 (validated all-pairs)
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "font.size": 9,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

NUM = {}   # every number reported, written to eda_numbers.json


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=130)
    plt.close(fig)
    print("  wrote", name)


def parse(root):
    """All images of all splits, junk included: list of dicts."""
    rows = []
    for split, folder in SPLITS.items():
        for f in sorted(os.listdir(os.path.join(root, folder))):
            m = NAME.match(f)
            if not m:
                if f.endswith(".jpg"):
                    rows.append({"split": split, "path": os.path.join(root, folder, f), "bad_name": True})
                continue
            pid, cam, seq, frame, box = map(int, m.groups())
            rows.append({"split": split, "path": os.path.join(root, folder, f), "pid": pid, "cam": cam,
                         "seq": seq, "frame": frame, "bad_name": False})
    return rows


# ---------------------------------------------------------------- A. integrity
def integrity(rows, out):
    print("A. integrity")
    bad_names = [r["path"] for r in rows if r["bad_name"]]
    rows = [r for r in rows if not r["bad_name"]]
    per = {}
    for s in SPLITS:
        rs = [r for r in rows if r["split"] == s]
        ids = {r["pid"] for r in rs if r["pid"] > 0}
        per[s] = {"images": len(rs), "junk_-1": sum(r["pid"] == -1 for r in rs),
                  "distractor_0": sum(r["pid"] == 0 for r in rs), "identities": len(ids),
                  "cameras": sorted({r["cam"] for r in rs})}
        for k, v in PUBLISHED[s].items():
            per[s][f"{k}_published"] = v
            per[s][f"{k}_matches_published"] = per[s][k] == v
    NUM["A1_counts"] = per
    NUM["A1_unparseable_names"] = bad_names
    double = [os.path.basename(r["path"]) for r in rows if r["path"].endswith(".jpg.jpg")]
    NUM["A1_double_extension_files"] = {"count": len(double),
                                        "by_split": dict(Counter(r["split"] for r in rows
                                                                 if r["path"].endswith(".jpg.jpg"))),
                                        "person_ids": dict(Counter(int(n.split("_")[0]) for n in double))}

    ids = {s: {r["pid"] for r in rows if r["split"] == s and r["pid"] > 0} for s in SPLITS}
    NUM["A2_overlap"] = {
        "train_and_test_identities_shared": len(ids["train"] & (ids["query"] | ids["gallery"])),
        "query_identities_missing_from_gallery": len(ids["query"] - ids["gallery"]),
        "gallery_identities_not_in_query": len(ids["gallery"] - ids["query"]),
    }

    def check(path):
        try:
            with Image.open(path) as im:
                size = im.size
            with Image.open(path) as im:
                im.verify()
            return size, None
        except Exception as e:  # noqa: BLE001 - any failure means a broken file
            return None, f"{os.path.basename(path)}: {e}"
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(check, [r["path"] for r in rows]))
    sizes = Counter(f"{w}x{h}" for (sz, _) in res if sz for (w, h) in [sz])
    NUM["A3_images"] = {"checked": len(res), "corrupt": [e for (_, e) in res if e],
                        "sizes_WxH": dict(sizes.most_common(5))}
    return rows


# ---------------------------------------------------------------- B. identities
def identities(rows, out):
    print("B. identities")
    train = [r for r in rows if r["split"] == "train"]
    per_id = np.array(sorted(Counter(r["pid"] for r in train).values()))
    NUM["B4_images_per_train_identity"] = {
        "min": int(per_id.min()), "median": float(np.median(per_id)), "mean": round(float(per_id.mean()), 2),
        "max": int(per_id.max()), f"identities_with_fewer_than_K={K}": int((per_id < K).sum()),
        f"share_fewer_than_K={K}_%": round(100 * float((per_id < K).mean()), 2)}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(per_id, bins=np.arange(per_id.min(), per_id.max() + 2) - 0.5, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    ax.axvline(K - 0.5, color=INK2, linewidth=1, linestyle="--")
    ax.text(K + 0.5, ax.get_ylim()[1] * 1.02, f"K = {K}: identities left of this line repeat images in a batch",
            color=INK2, fontsize=8, va="bottom")
    ax.set(title="Images per training identity", xlabel="images of the identity", ylabel="identities")
    save(fig, out, "B4_images_per_identity.png")

    gal = defaultdict(list)
    for r in rows:
        if r["split"] == "gallery" and r["pid"] > 0:
            gal[r["pid"]].append(r["cam"])
    valid, same_cam = [], []
    for r in rows:
        if r["split"] == "query":
            cams = np.array(gal.get(r["pid"], []))
            valid.append(int((cams != r["cam"]).sum()))
            same_cam.append(int((cams == r["cam"]).sum()))
    valid, same_cam = np.array(valid), np.array(same_cam)
    NUM["B5_matches_per_query"] = {
        "valid_cross_camera_min": int(valid.min()), "valid_median": float(np.median(valid)),
        "valid_mean": round(float(valid.mean()), 2), "valid_max": int(valid.max()),
        "queries_with_no_valid_match": int((valid == 0).sum()),
        "queries_with_exactly_1_valid_match": int((valid == 1).sum()),
        "same_camera_matches_removed_mean": round(float(same_cam.mean()), 2)}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(valid, bins=np.arange(0, valid.max() + 2) - 0.5, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    ax.set(title="Correct gallery matches per query (other cameras only, as scored)",
           xlabel="correct cross-camera gallery images", ylabel="queries")
    save(fig, out, "B5_matches_per_query.png")


# ---------------------------------------------------------------- C. cameras
def cameras(rows, out):
    print("C. cameras")
    labelled = [r for r in rows if r["pid"] > 0]
    counts = {s: [sum(1 for r in labelled if r["split"] == s and r["cam"] == c) for c in CAMS] for s in SPLITS}
    NUM["C6_images_per_camera"] = {s: {f"c{c}": v for c, v in zip(CAMS, counts[s])} for s in SPLITS}
    NUM["C6_largest_camera_share_%"] = {s: round(100 * max(v) / sum(v), 1) for s, v in counts.items()}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    w = 0.26
    for i, s in enumerate(SPLITS):
        share = 100 * np.array(counts[s]) / sum(counts[s])
        ax.bar(CAMS + (i - 1) * w, share, w * 0.92, color=SERIES[i], label=f"{s} ({sum(counts[s])} images)")
    ax.set(title="Share of each split's labelled images per camera", xlabel="camera", ylabel="% of split",
           xticks=CAMS)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    save(fig, out, "C6_images_per_camera.png")

    train = [r for r in labelled if r["split"] == "train"]
    cams_of = defaultdict(set)
    for r in train:
        cams_of[r["pid"]].add(r["cam"])
    n_cams = np.array([len(v) for v in cams_of.values()])
    NUM["C7_cameras_per_train_identity"] = {
        "histogram": {str(k): int((n_cams == k).sum()) for k in CAMS},
        "identities_in_one_camera_only": int((n_cams == 1).sum()), "mean": round(float(n_cams.mean()), 2)}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(CAMS, [(n_cams == k).sum() for k in CAMS], 0.7, color=SERIES[0])
    ax.set(title="Number of cameras each training identity appears in", xlabel="cameras", ylabel="identities",
           xticks=CAMS)
    save(fig, out, "C7_cameras_per_identity.png")

    co = np.zeros((6, 6), int)
    for cs in cams_of.values():
        for i in cs:
            for j in cs:
                co[i - 1, j - 1] += 1
    NUM["C8_identities_shared_by_camera_pair"] = co.tolist()
    off = co[~np.eye(6, dtype=bool)]
    NUM["C8_offdiagonal_min_max"] = [int(off.min()), int(off.max())]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    from matplotlib.colors import LinearSegmentedColormap
    im = ax.imshow(co, cmap=LinearSegmentedColormap.from_list("seq", SEQ))
    for i in range(6):
        for j in range(6):
            ax.text(j, i, co[i, j], ha="center", va="center", fontsize=8,
                    color="#ffffff" if co[i, j] > co.max() * 0.55 else INK)
    ax.set(title="Training identities seen in both cameras", xticks=range(6), yticks=range(6),
           xticklabels=[f"c{c}" for c in CAMS], yticklabels=[f"c{c}" for c in CAMS])
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("identities (diagonal: identities in that camera)")
    save(fig, out, "C8_camera_pair_matrix.png")

    # C9: simulate the training sampler and partner choice used by train.py.
    import torch
    from reid.losses import pick_positives
    pid_list = [r["pid"] for r in train]
    cam_list = [r["cam"] - 1 for r in train]
    sampler = data.PKSampler(pid_list, 16, K, seed=0)
    gen = torch.Generator().manual_seed(0)
    lab_t, cam_t = torch.tensor(pid_list), torch.tensor(cam_list)
    cross = total = no_cross_id = 0
    pairs = np.zeros((6, 6), int)
    for _ in range(1000):
        idx = torch.tensor(sampler.batch())
        y, c = lab_t[idx], cam_t[idx]
        j = pick_positives(y, c, gen)
        is_cross = c[j] != c
        cross += int(is_cross.sum())
        total += len(idx)
        no_cross_id += int(sum(len(set(c[y == p].tolist())) == 1 for p in y.unique()))
        for a, b in zip(c.tolist(), c[j].tolist()):
            pairs[a, b] += 1
    NUM["C9_sampler_simulation"] = {
        "batches": 1000, "P": 16, "K": K,
        "partner_from_other_camera_%": round(100 * cross / total, 2),
        "identity_slots_with_all_K_images_from_one_camera_%": round(100 * no_cross_id / (1000 * 16), 2),
        "partner_camera_pairs_source_rows": pairs.tolist()}
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    share = 100 * pairs / pairs.sum(1, keepdims=True)
    im = ax.imshow(share, cmap=LinearSegmentedColormap.from_list("seq", SEQ), vmin=0)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if share[i, j] > share.max() * 0.55 else INK)
    ax.set(title="Prediction partners in training batches", xlabel="partner's camera (target)",
           ylabel="image's camera (source)", xticks=range(6), yticks=range(6),
           xticklabels=[f"c{c}" for c in CAMS], yticklabels=[f"c{c}" for c in CAMS])
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("% of the row (diagonal = same-camera fallback)")
    save(fig, out, "C9_sampler_partner_pairs.png")
    return cams_of


# ---------------------------------------------------------------- D. appearance
def appearance(rows, cams_of, out):
    print("D. appearance")
    train = [r for r in rows if r["split"] == "train"]
    rng = np.random.RandomState(0)
    pick = rng.choice(sorted(cams_of), 6, replace=False)          # random identities, not hand-picked
    fig, axes = plt.subplots(6, 6, figsize=(6.2, 8.2))
    for i, pid in enumerate(pick):
        for c in CAMS:
            ax = axes[i, c - 1]
            ax.axis("off")
            imgs = sorted(r["path"] for r in train if r["pid"] == pid and r["cam"] == c)
            if imgs:
                ax.imshow(Image.open(imgs[0]).convert("RGB"))
            if i == 0:
                ax.set_title(f"camera {c}", fontsize=9, fontweight="normal", color=INK2)
        axes[i, 0].text(-0.08, 0.5, f"id {pid}", rotation=90, va="center", ha="right", fontsize=8, color=INK2,
                        transform=axes[i, 0].transAxes)
    fig.suptitle("Six random training identities, first image per camera (blank = not seen)", fontsize=10)
    save(fig, out, "D10_identity_camera_grid.png")

    def stats(path):
        a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        luma = a @ np.array([0.299, 0.587, 0.114], np.float32)
        return a.reshape(-1, 3).mean(0), luma.mean(), luma.std()
    with ThreadPoolExecutor(8) as pool:
        st = list(pool.map(stats, [r["path"] for r in train]))
    cam = np.array([r["cam"] for r in train])
    rgb = np.stack([s[0] for s in st])
    bright = np.array([s[1] for s in st])
    contrast = np.array([s[2] for s in st])
    NUM["D11_per_camera_colour"] = {
        f"c{c}": {"mean_R": round(float(rgb[cam == c, 0].mean()), 1), "mean_G": round(float(rgb[cam == c, 1].mean()), 1),
                  "mean_B": round(float(rgb[cam == c, 2].mean()), 1),
                  "brightness_mean": round(float(bright[cam == c].mean()), 1),
                  "contrast_mean": round(float(contrast[cam == c].mean()), 1)} for c in CAMS}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, vals, title in ((axes[0], bright, "Brightness (mean luma, 0-255)"),
                            (axes[1], contrast, "Contrast (std of luma)")):
        ax.boxplot([vals[cam == c] for c in CAMS], labels=[f"c{c}" for c in CAMS], showfliers=False,
                   widths=0.55, patch_artist=True, boxprops=dict(facecolor=SEQ[1], edgecolor=SERIES[0]),
                   medianprops=dict(color=INK, linewidth=1.5), whiskerprops=dict(color=MUTED),
                   capprops=dict(color=MUTED))
        ax.set(title=title, xlabel="camera")
    fig.suptitle("Training images per camera (boxes: middle 50%, line: median)", fontsize=10)
    save(fig, out, "D11_per_camera_brightness_contrast.png")


# ---------------------------------------------------------------- E. raw CLIP features
def features(rows, out, n=3000):
    print("E. raw CLIP features (untrained model)")
    import torch
    import torch.nn.functional as F
    from sklearn.manifold import TSNE

    from reid.evaluate import camera_probe
    from reid.model import ClipReID

    train = [r for r in rows if r["split"] == "train"]
    rng = np.random.RandomState(0)
    sub = [train[i] for i in rng.choice(len(train), n, replace=False)]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClipReID(1, 6, unfreeze=2, use_predictor=False).to(dev).eval()
    imgs = data.load_images([r["path"] for r in sub])
    feats = []
    with torch.no_grad():
        for b in range(0, n, 128):
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                z = model.head(model.trunk(data.normalize(imgs[b:b + 128].to(dev))))
            feats.append(F.normalize(z.float(), dim=-1).cpu())   # raw CLIP latent z, as the predictor sees it
    f = torch.cat(feats).numpy()
    pid = np.array([r["pid"] for r in sub])
    cam = np.array([r["cam"] for r in sub])

    probe = camera_probe(f, pid, cam - 1)
    centred = f - f.mean(0)
    cam_means = np.stack([f[cam == c].mean(0) for c in CAMS])
    between = sum((cam == c).sum() * ((cam_means[i] - f.mean(0)) ** 2).sum() for i, c in enumerate(CAMS))
    explained = float(between / (centred ** 2).sum())

    sim = f @ f.T
    same_id = pid[:, None] == pid[None, :]
    same_cam = cam[:, None] == cam[None, :]
    off = ~np.eye(n, dtype=bool)
    groups = {"same person, same camera": sim[same_id & same_cam & off],
              "same person, other camera": sim[same_id & ~same_cam],
              "different people": sim[~same_id][rng.choice((~same_id).sum(), 200000, replace=False)]}
    NUM["E12_raw_clip"] = {
        "images": n, **probe, "share_of_feature_variance_explained_by_camera_%": round(100 * explained, 2),
        "cosine_mean": {k: round(float(v.mean()), 4) for k, v in groups.items()},
        "pairs": {k: int(len(v)) for k, v in groups.items()}}

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(min(v.min() for v in groups.values()), 1, 60)
    for i, (k, v) in enumerate(groups.items()):
        ax.hist(v, bins=bins, density=True, histtype="step", linewidth=2, color=SERIES[i],
                label=f"{k} (mean {v.mean():.3f})")
    ax.set(title="Cosine similarity of raw CLIP features (no ReID training)", xlabel="cosine similarity",
           ylabel="density")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.45)   # headroom so the legend does not cover the curves
    ax.legend(loc="upper left", ncol=1)
    save(fig, out, "E12_similarity_by_pair_type.png")

    xy = TSNE(2, init="pca", random_state=0, perplexity=30).fit_transform(f)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), CAMS):    # one panel per camera: 6 colours in one scatter are not separable
        ax.scatter(xy[:, 0], xy[:, 1], s=3, color=GRID, linewidths=0)
        ax.scatter(xy[cam == c, 0], xy[cam == c, 1], s=4, color=SERIES[0], linewidths=0)
        ax.set_title(f"camera {c} ({(cam == c).sum()} images)", fontsize=9, fontweight="normal")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"t-SNE of raw CLIP features of {n} training images; blue = images from the named camera",
                 fontsize=10)
    save(fig, out, "E12_tsne_by_camera.png")


def write_md(out):
    lines = ["# EDA numbers (generated by eda.py; interpretation in EDA.md)", ""]
    for k, v in NUM.items():
        lines += [f"## {k}", "", "```", json.dumps(v, indent=2), "```", ""]
    with open(os.path.join(out, "eda_numbers.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(out, "eda_numbers.json"), "w") as f:
        json.dump(NUM, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/Market-1501-v15.09.15")
    p.add_argument("--out", default="results/eda")
    p.add_argument("--features", action="store_true", help="also run E (raw CLIP features, GPU)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = integrity(parse(a.data), a.out)
    identities(rows, a.out)
    cams_of = cameras(rows, a.out)
    appearance(rows, cams_of, a.out)
    if a.features:
        features(rows, a.out)
    write_md(a.out)
    print("numbers:", os.path.join(a.out, "eda_numbers.json"))


if __name__ == "__main__":
    main()

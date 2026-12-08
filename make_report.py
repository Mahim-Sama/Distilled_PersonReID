"""Collect every results/<run>/metrics.json into one table, and plot training curves.

    python make_report.py              # reads results/
    python make_report.py results_fake # or another results folder

Writes <folder>/summary.md, summary.csv and curves.png, and seeds.md (mean ± std over
seeds) when a setting has been run with more than one seed
"""
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
# Each plain metric is followed by its camera-canonicalised version ("canon_", see
# eval_canonical.py). Runs without a predictor (baseline) show "-" there.
COLS = ["run", "method", "split",
        "mAP", "canon_mAP", "Rank-1", "canon_Rank-1", "Rank-5", "canon_Rank-5",
        "Rank-10", "canon_Rank-10", "cam_probe_acc", "canon_cam_probe_acc",
        "cam_probe_chance", "train_minutes"]

runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*", "metrics.json")))]
runs.sort(key=lambda m: (m["split"], m["run"]))
fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
cell = lambda m, c: fmt(m[c]) if c in m else "-"

with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(COLS)
    for m in runs:
        w.writerow([cell(m, c) for c in COLS])
with open(os.path.join(OUT, "summary.md"), "w") as f:
    f.write("| " + " | ".join(COLS) + " |\n|" + "---|" * len(COLS) + "\n")
    for m in runs:
        f.write("| " + " | ".join(cell(m, c) for c in COLS) + " |\n")
print(open(os.path.join(OUT, "summary.md")).read())

# ---------------------------------------------------------------- seeds
# Test-split runs that differ only in the seed are one group. For each group: mean and
# sample standard deviation over seeds, and the per-seed difference against the baseline
# of the same seed and setting (a paired comparison, which removes seed-to-seed noise that
# both runs share).
IGNORE = {"seed", "name", "data", "out"}
# Settings that only one method reads; ignored when matching a run to its baseline.
METHOD_ONLY = {"method", "lam_t", "lam_inv", "w_pred", "ema", "tangent_warmup"}
setting = lambda m, drop: tuple(sorted((k, v) for k, v in m["args"].items() if k not in drop))
mean = lambda v: sum(v) / len(v)
std = lambda v: (sum((x - mean(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else float("nan")
pm = lambda v: f"{mean(v):.2f} ± {std(v):.2f}" if len(v) > 1 else f"{mean(v):.2f}"

# Runs named "check_*" repeat an existing run in another environment (laptop vs Kaggle).
# They stay in summary.md but not here: they would count one seed twice.
counted = [m for m in runs if not m["run"].startswith("check_")]
groups = {}
for m in counted:
    if m["split"].startswith("test"):
        groups.setdefault(setting(m, IGNORE), []).append(m)
base = {(setting(m, IGNORE | METHOD_ONLY), m["seed"]): m for m in counted
        if m["split"].startswith("test") and m["method"] == "baseline"}
lines = ["| method | setting | seeds | mAP | Rank-1 | canonical mAP | canonical Rank-1 "
         "| paired Δ mAP vs baseline (plain) | paired Δ mAP vs baseline (canonical) |", "|" + "---|" * 9]
for g in sorted(groups.values(), key=lambda g: (g[0]["args"]["unfreeze"], g[0]["method"])):
    if len(g) < 2:
        continue
    a = g[0]["args"]
    col = lambda k: pm([m[k] for m in g]) if all(k in m for m in g) else "-"
    pairs = [(m, base.get((setting(m, IGNORE | METHOD_ONLY), m["seed"]))) for m in g]
    pairs = [(m, b) for m, b in pairs if b is not None and b is not m]
    d = lambda k: (pm([m[k] - b["mAP"] for m, b in pairs]) + "  (" +
                   ", ".join(f"{m[k] - b['mAP']:+.2f}" for m, b in pairs) + ")"
                   if pairs and all(k in m for m, _ in pairs) else "-")
    lines.append(f"| {g[0]['method']} | unfreeze {a['unfreeze']}, {a['iters']} it, λ_T {a['lam_t']}, "
                 f"λ_inv {a['lam_inv']} | {', '.join(str(m['seed']) for m in g)} | {col('mAP')} | {col('Rank-1')} "
                 f"| {col('canon_mAP')} | {col('canon_Rank-1')} | {d('mAP')} | {d('canon_mAP')} |")
if len(lines) > 2:
    with open(os.path.join(OUT, "seeds.md"), "w", encoding="utf-8") as f:
        f.write("Mean ± sample standard deviation over seeds. Paired Δ: per-seed difference against "
                "the baseline of the same seed, with the individual differences in brackets.\n\n"
                + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", os.path.join(OUT, "seeds.md"))

# Training curves for the test-split runs.
fig, axes = plt.subplots(1, 4, figsize=(19, 3.8))
for m in runs:
    if not m["split"].startswith("test"):
        continue
    rows = list(csv.DictReader(open(os.path.join(OUT, m["run"], "log.csv"))))
    it = [int(r["iter"]) for r in rows]
    for ax, key in zip(axes, ["triplet", "pred", "tangent_frac", "embed_tangent_frac"]):
        ax.plot(it, [float(r.get(key) or "nan") for r in rows], label=m["run"], linewidth=1)
axes[0].set_title("triplet loss")
axes[1].set_title("prediction loss (0 for baseline)")
axes[2].set_title("share of prediction error in camera subspace", fontsize=10)
axes[3].set_title("share of retrieval feature in camera subspace", fontsize=10)
for ax in axes:
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "curves.png"), dpi=110)
print("wrote", os.path.join(OUT, "curves.png"))

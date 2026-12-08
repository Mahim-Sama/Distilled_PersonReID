"""Cross-domain test: models trained on Market-1501, evaluated on MSMT17 with no retraining.

    python eval_cross.py --runs baseline_s0 jepa_s0
    python eval_cross.py --runs baseline_s0 --limit 500      # quick check on a subset
    python eval_cross.py                                      # only rebuild results/cross_msmt17.md

For each run, the MSMT17 query and gallery images (the official test lists) are embedded
with the saved checkpoint and scored with the same protocol as Market-1501 (reid/evaluate.py):
plain features, and camera-canonicalised features for runs with a predictor. The predictor
only knows the 6 Market cameras; canonicalisation averages over those 6, and no MSMT17
camera label is used to build a feature. MSMT17 camera labels are used only by the
protocol (to drop same-camera matches) and by the camera probe (15 cameras).

Writes results/<run>/metrics_msmt17.json and results/cross_msmt17.md (all runs found).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from reid.data import load_images, normalize
from reid.evaluate import camera_probe, evaluate
from reid.model import ClipReID


def list_msmt(root, which):
    """[(path, person_id, camera 0..14), ...] from list_query.txt / list_gallery.txt.
    A line is "0000/0000_000_01_0303morning_0015_0.jpg 0"; the third field of the file
    name is the camera (01..15)."""
    items = []
    with open(os.path.join(root, f"list_{which}.txt")) as f:
        for line in f:
            rel, pid = line.split()
            cam = int(os.path.basename(rel).split("_")[2])
            items.append((os.path.join(root, "test", rel), int(pid), cam - 1))
    return items


@torch.no_grad()
def extract_both(model, items, dev, bs=128, chunk=2048):
    """Plain and canonical features from ONE pass through the encoder. Same definitions as
    model.embed / model.embed_canonical, including the average with the mirrored image."""
    model.eval()
    C = model.predictor.cam.num_embeddings if model.predictor is not None else 0
    cams = torch.arange(C, device=dev)

    def feats(x):
        z = model.head(model.trunk(x)).float()
        plain = F.normalize(model.bnneck(z), dim=-1)
        if not C:
            return plain, None
        B, D = z.shape
        g = model.predictor(z[:, None, :].expand(B, C, D).reshape(-1, D), cams.repeat(B))
        return plain, F.normalize(model.bnneck(g.float().view(B, C, D).mean(1)), dim=-1)

    plain, canon = [], []
    for s in range(0, len(items), chunk):
        imgs = load_images([p for p, _, _ in items[s:s + chunk]])
        for b in range(0, len(imgs), bs):
            x = normalize(imgs[b:b + bs].to(dev))
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                p1, c1 = feats(x)
                p2, c2 = feats(x.flip(3))
            plain.append(F.normalize(p1 + p2, dim=-1).float().cpu())
            if C:
                canon.append(F.normalize(c1 + c2, dim=-1).float().cpu())
    pids = np.array([p for _, p, _ in items])
    camids = np.array([c for _, _, c in items])
    return torch.cat(plain).numpy(), (torch.cat(canon).numpy() if C else None), pids, camids


def evaluate_chunked(qf, qp, qc, gf, gp, gc, step=500):
    """reid.evaluate.evaluate on slices of the queries (the full 11,659 x 82,161 similarity
    matrix would need about 4 GB), merged into the same metrics."""
    aps, hits, n = [], {1: 0.0, 5: 0.0, 10: 0.0}, 0
    for s in range(0, len(qf), step):
        m, a, _ = evaluate(qf[s:s + step], qp[s:s + step], qc[s:s + step], gf, gp, gc)
        aps.append(a)
        n += m["num_query"]
        for k in hits:
            hits[k] += m[f"Rank-{k}"] / 100 * m["num_query"]
    out = {"mAP": float(np.nanmean(np.concatenate(aps))) * 100, "num_query": n, "num_gallery": int(len(gf))}
    out.update({f"Rank-{k}": hits[k] / n * 100 for k in hits})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[],
                   help="runs to evaluate; with none, only results/cross_msmt17.md is rebuilt")
    p.add_argument("--data", default="data/MSMT17/MSMT17_V1")
    p.add_argument("--out", default="results")
    p.add_argument("--limit", type=int, default=0,
                   help=">0: quick check on the first N query identities only (not a benchmark number)")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.runs:
        q_items, g_items = list_msmt(a.data, "query"), list_msmt(a.data, "gallery")
        if a.limit:
            keep = set(sorted({p for _, p, _ in q_items})[:a.limit])
            q_items = [it for it in q_items if it[1] in keep]
            g_items = [it for it in g_items if it[1] in keep]
        print(f"MSMT17: {len(q_items)} query, {len(g_items)} gallery images")

    for r in a.runs:
        ck = torch.load(os.path.join(a.out, r, "ckpt.pt"), map_location="cpu")
        args = ck["args"]
        model = ClipReID(1, 6, args["unfreeze"], use_predictor="predictor" in ck["state"]).to(dev).eval()
        model.load_trained_state(ck["state"])
        qf, qfc, qp, qc = extract_both(model, q_items, dev)
        gf, gfc, gp, gc = extract_both(model, g_items, dev)
        metrics = evaluate_chunked(qf, qp, qc, gf, gp, gc)
        metrics.update(camera_probe(gf, gp + 1, gc))    # +1: MSMT17 IDs start at 0, the probe skips ID 0
        if qfc is not None:
            canon = evaluate_chunked(qfc, qp, qc, gfc, gp, gc)
            canon.update(camera_probe(gfc, gp + 1, gc))
            metrics.update({f"canon_{k}": v for k, v in canon.items()})
        metrics.update({"run": r, "method": args["method"], "seed": args["seed"],
                        "unfreeze": args["unfreeze"], "iters": args["iters"],
                        "split": "MSMT17 test (trained on Market-1501)" + (f", first {a.limit} ids" if a.limit else "")})
        if not a.limit:
            with open(os.path.join(a.out, r, "metrics_msmt17.json"), "w") as f:
                json.dump(metrics, f, indent=2)
        line = f"[{r}] MSMT17 plain: mAP {metrics['mAP']:.2f}  R1 {metrics['Rank-1']:.2f}  cam-probe {metrics['cam_probe_acc']:.1f}%"
        if "canon_mAP" in metrics:
            line += (f"   |   canonical: mAP {metrics['canon_mAP']:.2f}  R1 {metrics['canon_Rank-1']:.2f}  "
                     f"cam-probe {metrics['canon_cam_probe_acc']:.1f}%")
        print(line, flush=True)
        del model
        torch.cuda.empty_cache()

    # Table of every run evaluated so far.
    cols = ["run", "method", "seed", "unfreeze", "mAP", "canon_mAP", "Rank-1", "canon_Rank-1",
            "Rank-5", "canon_Rank-5", "Rank-10", "canon_Rank-10", "cam_probe_acc", "canon_cam_probe_acc",
            "cam_probe_chance"]
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "*", "metrics_msmt17.json")))]
    if rows:
        with open(os.path.join(a.out, "cross_msmt17.md"), "w", encoding="utf-8") as f:
            f.write("Trained on Market-1501, tested on MSMT17 (official test lists), no retraining.\n\n")
            f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
            for m in rows:
                f.write("| " + " | ".join(fmt(m[c]) if c in m else "-" for c in cols) + " |\n")
        print(open(os.path.join(a.out, "cross_msmt17.md")).read())


if __name__ == "__main__":
    main()

"""Live demo: a small evaluation from saved checkpoints, in under a minute.

    python demo.py                      # baseline_s0 vs tangent_s0
    python demo.py --runs baseline_s0 jepa_s0 tangent_s0 random_s0

1. Prints the SAVED full-test-set results (from results/<run>/metrics.json).
2. Re-runs the models live on a fixed random subset of the test set
   (60 queries + their gallery images + 500 other gallery images).
The subset has a much smaller gallery than the real benchmark, so its numbers are
HIGHER than the full results. It only shows that the checkpoints work; the numbers
to quote are the full-test ones.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from reid import data
from reid.evaluate import evaluate
from reid.model import ClipReID


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["baseline_s0", "tangent_s0"])
    p.add_argument("--data", default="data/Market-1501-v15.09.15")
    p.add_argument("--out", default="results")
    p.add_argument("--queries", type=int, default=60)
    a = p.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n=== Saved results on the FULL Market-1501 test set ===")
    for r in a.runs:
        m = json.load(open(os.path.join(a.out, r, "metrics.json")))
        print(f"{r:>14}:  mAP {m['mAP']:5.2f}  R1 {m['Rank-1']:5.2f}  R5 {m['Rank-5']:5.2f}  "
              f"R10 {m['Rank-10']:5.2f}  (queries {m['num_query']}, gallery {m['num_gallery']})")
        if "canon_mAP" in m:
            print(f"{'(canonical)':>14}:  mAP {m['canon_mAP']:5.2f}  R1 {m['canon_Rank-1']:5.2f}  "
                  f"R5 {m['canon_Rank-5']:5.2f}  R10 {m['canon_Rank-10']:5.2f}")

    # ---- fixed subset (seeded, so it is the same every time) ----
    rng = np.random.RandomState(0)
    query = data.list_split(a.data, data.QUERY)
    gallery = data.list_split(a.data, data.GALLERY)
    q_sub = [query[i] for i in rng.choice(len(query), a.queries, replace=False)]
    q_pids = {p for _, p, _ in q_sub}
    own = [g for g in gallery if g[1] in q_pids]
    rest = [g for g in gallery if g[1] not in q_pids]
    g_sub = own + [rest[i] for i in rng.choice(len(rest), min(500, len(rest)), replace=False)]
    print(f"\n=== Live mini-evaluation: {len(q_sub)} queries, {len(g_sub)} gallery images ===")
    q_img = data.load_images([x[0] for x in q_sub])
    g_img = data.load_images([x[0] for x in g_sub])
    arr = lambda items, k: np.array([it[k] for it in items])

    @torch.no_grad()
    def embed(model, imgs, canonical=False):
        fn = model.embed_canonical if canonical else model.embed
        out = []
        for b in range(0, len(imgs), 128):
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                out.append(fn(data.normalize(imgs[b:b + 128].to(dev))).float().cpu())
        return torch.cat(out).numpy()

    model, lines = None, []
    for r in a.runs:
        ck = torch.load(os.path.join(a.out, r, "ckpt.pt"), map_location="cpu")
        if model is None or model.unfreeze != ck["args"]["unfreeze"]:
            model = ClipReID(1, 6, ck["args"]["unfreeze"], use_predictor=True).to(dev).eval()
        model.load_trained_state(ck["state"])
        m, _, _ = evaluate(embed(model, q_img), arr(q_sub, 1), arr(q_sub, 2),
                           embed(model, g_img), arr(g_sub, 1), arr(g_sub, 2))
        line = f"{r:>14}:  mAP {m['mAP']:5.2f}  R1 {m['Rank-1']:5.2f}  R5 {m['Rank-5']:5.2f}  R10 {m['Rank-10']:5.2f}"
        print(line)
        lines.append(line)
        if "predictor" in ck["state"]:   # same subset, camera-canonicalised features
            m, _, _ = evaluate(embed(model, q_img, True), arr(q_sub, 1), arr(q_sub, 2),
                               embed(model, g_img, True), arr(g_sub, 1), arr(g_sub, 2))
            line = (f"{'(canonical)':>14}:  mAP {m['mAP']:5.2f}  R1 {m['Rank-1']:5.2f}  "
                    f"R5 {m['Rank-5']:5.2f}  R10 {m['Rank-10']:5.2f}")
            print(line)
            lines.append(line)
    with open(os.path.join(a.out, "demo_live.txt"), "w") as f:
        f.write(f"Live mini-evaluation ({len(q_sub)} queries, {len(g_sub)} gallery images; "
                f"easier than the full test set)\n" + "\n".join(lines) + "\n")
    print(f"\nDone in {time.time() - t0:.0f} s. Saved to {os.path.join(a.out, 'demo_live.txt')}")


if __name__ == "__main__":
    main()

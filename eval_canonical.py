"""Camera-canonicalised evaluation of runs that are already trained (no retraining).

    python eval_canonical.py --runs jepa_s0 tangent_s0 random_s0 invariant_s0

For each run with a camera predictor, every embedding is replaced by
BNNeck(mean over the 6 cameras of g(z, c)), L2-normalised, and mAP, Rank-1/5/10 and the
camera probe are recomputed on the same split the run was evaluated on (test set, or the
held-out validation identities for --val-ids runs). The results are ADDED to
results/<run>/metrics.json under keys starting with "canon_"; the plain numbers are kept.
The predictor needs only the latent and the target camera, not the image's own camera label.
"""
import argparse
import json
import os

import torch

from reid import data
from reid.evaluate import canonical_eval
from reid.model import ClipReID


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--data", default=None, help="dataset folder (default: the one the run was trained on)")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for r in a.runs:
        ck = torch.load(os.path.join(a.out, r, "ckpt.pt"), map_location="cpu")
        if "predictor" not in ck["state"]:
            print(f"[{r}] no predictor in ckpt.pt (baseline run?), skipped")
            continue
        args = ck["args"]
        root = a.data or args["data"]
        model = ClipReID(1, 6, args["unfreeze"], use_predictor=True).to(dev).eval()
        model.load_trained_state(ck["state"])
        if args.get("val_ids"):   # same held-out identities as in train.py
            _, val_items = data.split_train_val(data.list_split(root, data.TRAIN), args["val_ids"], seed=0)
            canon = canonical_eval(model, val_items, None, dev)
        else:
            canon = canonical_eval(model, data.list_split(root, data.QUERY),
                                   data.list_split(root, data.GALLERY), dev)
        path = os.path.join(a.out, r, "metrics.json")
        metrics = json.load(open(path))
        metrics.update(canon)     # only "canon_*" keys: plain numbers are untouched
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"[{r}] plain: mAP {metrics['mAP']:.2f}  R1 {metrics['Rank-1']:.2f}   |   "
              f"canonicalised: mAP {canon['canon_mAP']:.2f}  R1 {canon['canon_Rank-1']:.2f}  "
              f"R5 {canon['canon_Rank-5']:.2f}  R10 {canon['canon_Rank-10']:.2f}  "
              f"cam-probe {canon['canon_cam_probe_acc']:.1f}%")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

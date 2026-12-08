"""Train one ReID model and evaluate it.

    python train.py --method baseline   # CLIP ViT-B/16 + ID loss + triplet loss
    python train.py --method jepa       # + cross-camera latent prediction with an EMA teacher
    python train.py --method tangent    # + extra loss weight along camera-tangent directions (my method)
    python train.py --method random     # control: same extra weight along RANDOM directions
    python train.py --method invariant  # jepa + penalty on the retrieval feature lying in the camera-tangent subspace

Everything is written to results/<run name>/ : log.csv, ckpt.pt, feats.npz, metrics.json
Runs with a predictor (all but baseline) are evaluated twice: plain features, and
camera-canonicalised features (keys prefixed "canon_" in metrics.json).
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from reid import data
from reid.evaluate import camera_probe, canonical_eval, evaluate, extract
from reid.losses import (basis_to_bnneck, camera_tangent_basis, id_loss, invariance_loss,
                         pick_positives, prediction_loss, random_basis, triplet_loss)
from reid.model import ClipReID


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["baseline", "jepa", "tangent", "random", "invariant"], required=True)
    p.add_argument("--data", default="data/Market-1501-v15.09.15")
    p.add_argument("--out", default="results")
    p.add_argument("--name", default=None, help="run name (default: <method>_s<seed>)")
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--P", type=int, default=16, help="identities per batch")
    p.add_argument("--K", type=int, default=4, help="images per identity")
    p.add_argument("--unfreeze", type=int, default=2, help="number of top CLIP blocks to train")
    p.add_argument("--lr", type=float, default=1e-5, help="learning rate of the CLIP blocks")
    p.add_argument("--head-lr", type=float, default=3.5e-4, help="learning rate of the new layers")
    p.add_argument("--w-pred", type=float, default=1.0, help="weight of the prediction loss")
    p.add_argument("--lam-t", type=float, default=1.0, help="lambda_T: weight of the tangent term")
    p.add_argument("--lam-inv", type=float, default=1.0,
                   help="lambda_inv: weight of the invariance penalty (method 'invariant'); "
                        "fixed in advance, tune only with --val-ids")
    p.add_argument("--ema", type=float, default=0.995, help="EMA momentum of the teacher")
    p.add_argument("--tangent-warmup", type=float, default=0.1,
                   help="fraction of training before the tangent term switches on")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-ids", type=int, default=0,
                   help=">0: hold out this many TRAIN identities and evaluate on them "
                        "instead of the test set (for choosing hyper-parameters)")
    p.add_argument("--max-ids", type=int, default=0, help=">0: train on a subset of identities")
    return p.parse_args()


def main():
    a = get_args()
    name = a.name or f"{a.method}_s{a.seed}"
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    # ------------------------------------------------------------------ data
    train_items = data.list_split(a.data, data.TRAIN)
    val_items = None
    if a.val_ids:
        train_items, val_items = data.split_train_val(train_items, a.val_ids, seed=0)
    if a.max_ids:
        keep = set(sorted({p for _, p, _ in train_items})[:a.max_ids])
        train_items = [it for it in train_items if it[1] in keep]
    pid_map = {p: i for i, p in enumerate(sorted({p for _, p, _ in train_items}))}
    labels_all = torch.tensor([pid_map[p] for _, p, _ in train_items])
    cams_all = torch.tensor([c for _, _, c in train_items])
    num_cams = 6
    print(f"[{name}] loading {len(train_items)} training images ({len(pid_map)} identities) into RAM ...")
    images = data.load_images([p for p, _, _ in train_items])
    sampler = data.PKSampler(labels_all.tolist(), a.P, a.K, a.seed)

    # ----------------------------------------------------------------- model
    use_pred = a.method != "baseline"
    model = ClipReID(len(pid_map), num_cams, a.unfreeze, use_pred).to(dev)
    clip_params = list(model.head.parameters())
    new_params = [p for m in (model.bnneck, model.classifier, model.predictor) if m is not None
                  for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": clip_params, "lr": a.lr},
                             {"params": new_params, "lr": a.head_lr}], weight_decay=1e-4)
    warm = max(1, a.iters // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(  # linear warm-up, then cosine decay
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, a.iters - warm))))
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")

    # ------------------------------------------------------------- training
    log = open(os.path.join(out, "log.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["iter", "loss", "id", "triplet", "pred", "tangent_frac", "embed_tangent_frac", "sec",
                     "ema_gap_head", "ema_gap_pred"])
    model.train()
    t0 = time.time()
    for it in range(a.iters):
        idx = sampler.batch()
        x = data.augment(images[idx].to(dev), gen)
        y, cam = labels_all[idx].to(dev), cams_all[idx].to(dev)

        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            tokens = model.trunk(x)                 # frozen CLIP blocks, no gradient
            z = model.head(tokens)                  # student latent
            feat = model.bnneck(z.float())          # retrieval feature (before L2 normalisation)
            logits = model.classifier(feat)
        l_id, l_tri = id_loss(logits, y), triplet_loss(z, y)
        loss = l_id + l_tri
        l_pred = frac = torch.zeros((), device=dev)
        efrac = torch.tensor(float("nan"))          # no camera basis without a predictor

        if use_pred:
            # Teacher latents: same images through the EMA copy (self-distillation target).
            with torch.no_grad(), torch.autocast("cuda", enabled=dev.type == "cuda"):
                z_t = model.ema_head(tokens).float()
            j = pick_positives(y, cam, gen)         # partner: same person, other camera
            # Student predicts the teacher's latent of the partner, given the partner's camera.
            z_hat = model.predictor(z.float(), cam[j])
            # Tangent basis: always computed so its statistic can be logged for every method,
            # but only the "tangent" method uses it in the loss.
            Q_cam = camera_tangent_basis(model.ema_predictor, z_t, num_cams)
            tangent_on = it >= a.tangent_warmup * a.iters
            # Invariance term: the same camera directions, expressed in the space of the
            # retrieval feature BNNeck(z). Q is detached, so gradients reach only the student
            # feature. Computed for every predictor method (for the log); only "invariant" adds it.
            Q_feat = basis_to_bnneck(Q_cam, z.detach(), model.bnneck)
            l_inv, efrac = invariance_loss(feat, Q_feat, a.lam_inv)
            if a.method == "invariant" and tangent_on:
                loss = loss + l_inv
            if a.method == "tangent" and tangent_on:
                l_pred, frac = prediction_loss(z_hat, z_t[j], Q_cam, lam_t=a.lam_t)
            elif a.method == "random" and tangent_on:
                Q_rnd = random_basis(len(idx), model.dim, num_cams - 1, dev, gen)
                l_pred, _ = prediction_loss(z_hat, z_t[j], Q_rnd, lam_t=a.lam_t)
                _, frac = prediction_loss(z_hat, z_t[j], Q_cam, lam_t=0.0)
            else:                                   # jepa and invariant: plain prediction loss
                l_pred, _ = prediction_loss(z_hat, z_t[j], None)
                _, frac = prediction_loss(z_hat, z_t[j], Q_cam, lam_t=0.0)
            loss = loss + a.w_pred * l_pred

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(clip_params + new_params, 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        model.update_ema(a.ema)

        if it % 20 == 0 or it == a.iters - 1:
            # Teacher-student gap: ||student - teacher|| / ||student|| over the weights of the
            # encoder top and of the predictor (nan for the baseline, which has no predictor).
            gap_h = model.ema_gap(model.head, model.ema_head)
            gap_p = model.ema_gap(model.predictor, model.ema_predictor) if use_pred else float("nan")
            row = [it, loss.item(), l_id.item(), l_tri.item(), float(l_pred), float(frac), float(efrac),
                   time.time() - t0, gap_h, gap_p]
            writer.writerow([f"{v:.5f}" if isinstance(v, float) else v for v in row[:8]]
                            + [f"{v:.3e}" for v in row[8:]])
            log.flush()
        if it % 100 == 0 or it == a.iters - 1:
            print(f"[{name}] it {it:5d}/{a.iters}  loss {loss.item():.3f}  id {l_id.item():.3f}  "
                  f"tri {l_tri.item():.3f}  pred {float(l_pred):.4f}  tan_frac {float(frac):.3f}  "
                  f"emb_frac {float(efrac):.4f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    log.close()
    train_sec = time.time() - t0
    torch.save({"args": vars(a), "num_ids": len(pid_map), "state": model.trained_state()},
               os.path.join(out, "ckpt.pt"))
    del images

    # ----------------------------------------------------------- evaluation
    if val_items is not None:   # validation: held-out TRAIN identities, each image queries the rest
        split = "val (held-out train identities)"
        qf, qp, qc = extract(model, val_items, dev)
        gf, gp, gc = qf, qp, qc
    else:
        split = "test (official Market-1501 query/gallery)"
        qf, qp, qc = extract(model, data.list_split(a.data, data.QUERY), dev)
        gf, gp, gc = extract(model, data.list_split(a.data, data.GALLERY), dev)
    metrics, aps, top_idx = evaluate(qf, qp, qc, gf, gp, gc)
    metrics.update(camera_probe(gf, gp, gc))
    if model.predictor is not None:   # second evaluation: camera-canonicalised features
        if val_items is not None:
            metrics.update(canonical_eval(model, val_items, None, dev))
        else:
            metrics.update(canonical_eval(model, data.list_split(a.data, data.QUERY),
                                          data.list_split(a.data, data.GALLERY), dev))
    metrics.update({"run": name, "method": a.method, "split": split, "seed": a.seed,
                    "train_minutes": train_sec / 60, "args": vars(a)})
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    if val_items is None:       # cache features so demo / visualisation need no GPU
        np.savez_compressed(os.path.join(out, "feats.npz"), qf=qf.astype(np.float16),
                            gf=gf.astype(np.float16), aps=aps, top_idx=top_idx)
    print(f"[{name}] {split}: mAP {metrics['mAP']:.2f}  R1 {metrics['Rank-1']:.2f}  "
          f"R5 {metrics['Rank-5']:.2f}  R10 {metrics['Rank-10']:.2f}  "
          f"cam-probe {metrics['cam_probe_acc']:.1f}% (chance {metrics['cam_probe_chance']:.1f}%)")
    if "canon_mAP" in metrics:
        print(f"[{name}] canonicalised: mAP {metrics['canon_mAP']:.2f}  R1 {metrics['canon_Rank-1']:.2f}  "
              f"R5 {metrics['canon_Rank-5']:.2f}  R10 {metrics['canon_Rank-10']:.2f}  "
              f"cam-probe {metrics['canon_cam_probe_acc']:.1f}%")


if __name__ == "__main__":
    main()

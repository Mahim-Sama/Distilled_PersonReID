"""Feature extraction and the standard Market-1501 evaluation (mAP, Rank-1/5/10)."""
import numpy as np
import torch

from .data import load_images, normalize


@torch.no_grad()
def extract(model, items, device, bs=128, chunk=2048, flip=True, canonical=False):
    """Embed a list of (path, pid, cam). Images are loaded chunk by chunk to limit RAM.
    With flip=True the embedding of the image and its mirror are averaged (common practice).
    With canonical=True the camera-canonicalised feature (model.embed_canonical) is used."""
    model.eval()
    embed = model.embed_canonical if canonical else model.embed
    feats = []
    for s in range(0, len(items), chunk):
        imgs = load_images([p for p, _, _ in items[s:s + chunk]])
        for b in range(0, len(imgs), bs):
            x = normalize(imgs[b:b + bs].to(device))
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                f = embed(x)
                if flip:
                    f = torch.nn.functional.normalize(f + embed(x.flip(3)), dim=-1)
            feats.append(f.float().cpu())
    pids = np.array([p for _, p, _ in items])
    cams = np.array([c for _, _, c in items])
    return torch.cat(feats).numpy(), pids, cams


def evaluate(qf, qp, qc, gf, gp, gc, topk=(1, 5, 10), keep_top=10):
    """Standard single-query protocol.

    For each query, gallery images are ranked by cosine similarity. Gallery images of
    the SAME person from the SAME camera are removed first (finding them is trivial),
    so every correct match is a cross-camera match.
      Rank-k : fraction of queries with a correct match in the first k results.
      mAP    : mean over queries of average precision (rewards ranking ALL correct
               matches high, not just the first one).
    """
    sim = qf @ gf.T
    cmc = np.zeros(max(topk))
    aps, top_idx, n_valid = [], [], 0
    for i in range(len(qf)):
        order = np.argsort(-sim[i])
        order = order[~((gp[order] == qp[i]) & (gc[order] == qc[i]))]
        top_idx.append(order[:keep_top])
        hit = gp[order] == qp[i]
        if not hit.any():           # query with no valid gallery match: skipped by the protocol
            aps.append(np.nan)
            continue
        n_valid += 1
        first = int(np.argmax(hit))
        if first < len(cmc):
            cmc[first:] += 1
        pos = np.flatnonzero(hit)
        aps.append(float(np.mean(np.arange(1, len(pos) + 1) / (pos + 1))))
    aps = np.array(aps)
    out = {"mAP": float(np.nanmean(aps)) * 100, "num_query": n_valid, "num_gallery": int(len(gf))}
    for k in topk:
        out[f"Rank-{k}"] = float(cmc[k - 1] / n_valid) * 100
    return out, aps, np.array(top_idx)


def canonical_eval(model, q_items, g_items, device):
    """Second evaluation with camera-canonicalised features (runs with a predictor only).
    Same protocol and camera probe as the plain evaluation. Every key is prefixed with
    "canon_" so the plain numbers are never overwritten. Pass g_items=None to use the
    queries as the gallery (validation mode, as in train.py)."""
    qf, qp, qc = extract(model, q_items, device, canonical=True)
    gf, gp, gc = (qf, qp, qc) if g_items is None else extract(model, g_items, device, canonical=True)
    m, _, _ = evaluate(qf, qp, qc, gf, gp, gc)
    m.update(camera_probe(gf, gp, gc))
    return {f"canon_{k}": v for k, v in m.items()}


def camera_probe(feats, pids, cams, seed=0, max_n=6000):
    """How much camera information is left in the embedding?

    Train a linear classifier to predict the camera from frozen embeddings, on half
    of the identities, and test on the other half. LOWER accuracy = more
    camera-invariant embedding. (Analogue of the "which background video is playing"
    probe in my original proposal.)
    """
    from sklearn.linear_model import LogisticRegression

    rng = np.random.RandomState(seed)
    keep = np.flatnonzero(pids > 0)                       # ignore distractors
    keep = rng.choice(keep, min(max_n, len(keep)), replace=False)
    ids = np.unique(pids[keep])
    train_ids = set(rng.choice(ids, len(ids) // 2, replace=False).tolist())
    is_tr = np.array([p in train_ids for p in pids[keep]])
    clf = LogisticRegression(max_iter=300, C=1.0).fit(feats[keep][is_tr], cams[keep][is_tr])
    acc = clf.score(feats[keep][~is_tr], cams[keep][~is_tr]) * 100
    chance = np.bincount(cams[keep][~is_tr]).max() / (~is_tr).sum() * 100
    return {"cam_probe_acc": float(acc), "cam_probe_chance": float(chance)}

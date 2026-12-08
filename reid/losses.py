"""Losses: the two standard ReID losses, and the camera-tangent prediction loss."""
import torch
import torch.nn.functional as F


def id_loss(logits, labels):
    """Classify which training identity the image shows (label smoothing 0.1)."""
    return F.cross_entropy(logits.float(), labels, label_smoothing=0.1)


def triplet_loss(z, labels, margin=0.3):
    """Batch-hard triplet loss: for every image, its farthest same-person image
    must be closer than its nearest different-person image, by a margin."""
    z = z.float()
    dist = torch.cdist(z, z)
    same = labels[:, None] == labels[None, :]
    hardest_pos = (dist - 1e6 * (~same)).max(1).values
    hardest_neg = (dist + 1e6 * same).min(1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def pick_positives(labels, cams, gen):
    """For each image pick another image of the same person in the batch,
    from a different camera when one exists. Returns the index of the partner."""
    same = (labels[:, None] == labels[None, :]) & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    cross = same & (cams[:, None] != cams[None, :])
    has_cross = cross.any(1, keepdim=True)
    mask = torch.where(has_cross, cross, same).float()
    return torch.multinomial(mask + 1e-12, 1, generator=gen).squeeze(1)


@torch.no_grad()
def camera_tangent_basis(ema_predictor, z_teacher, num_cams):
    """The "camera tangent field", estimated by the model's own EMA copy.

    Ask the EMA predictor: "where would this person's latent go in camera 0, 1, ..., C-1?"
    The differences between those answers span the directions of latent space that
    respond to a change of camera. They are orthonormalised (QR) into a basis Q.

    Returns Q with shape [B, D, r], r = C - 1 (C answers minus their mean have rank C-1).
    """
    B, D = z_teacher.shape
    z = z_teacher.float()
    cams = torch.arange(num_cams, device=z.device)
    preds = ema_predictor(z[:, None, :].expand(B, num_cams, D).reshape(-1, D), cams.repeat(B))
    preds = F.normalize(preds.view(B, num_cams, D), dim=-1)
    delta = preds - preds.mean(1, keepdim=True)          # [B, C, D], rows sum to zero
    Q, _ = torch.linalg.qr(delta[:, :-1].transpose(1, 2))  # first C-1 rows span the same space
    return Q


def random_basis(B, D, r, device, gen):
    """Control: r random orthonormal directions per sample (same rank, no camera meaning)."""
    Q, _ = torch.linalg.qr(torch.randn(B, D, r, device=device, generator=gen))
    return Q


@torch.no_grad()
def basis_to_bnneck(Q, z, bnneck):
    """Express a z-space basis Q in the space of the retrieval feature BNNeck(z).

    In training mode BNNeck computes  s * (z - batch_mean) + beta,  s = gamma / sqrt(batch_var + eps),
    a separate scale per dimension. A change dz = q in z therefore becomes s * q in the
    feature, so the camera directions in feature space are span(s * Q), re-orthonormalised.
    """
    s = bnneck.weight.float() / torch.sqrt(z.float().var(0, unbiased=False) + bnneck.eps)
    Qf, _ = torch.linalg.qr(s[None, :, None] * Q)
    return Qf


def invariance_loss(f, Q, lam_inv=1.0):
    """(lam_inv / r) * ||Q^T f||^2 : penalise the retrieval feature f for lying in the
    camera-tangent subspace Q (Q must be detached; gradients reach only f).

    Same convention as prediction_loss (DECISIONS.md entry 6): f is L2-normalised and
    scaled by sqrt(D), so the loss does not depend on the feature scale, and at chance
    (f spread evenly over all D directions) the term equals lam_inv.

    Returns (loss, embed_fraction). embed_fraction = ||Q^T f||^2 / ||f||^2 is the share of
    the feature's squared norm inside Q (chance would be r/D).
    """
    D = f.shape[1]
    f = F.normalize(f.float(), dim=-1) * D ** 0.5
    proj = torch.einsum("bdr,bd->br", Q, f).pow(2).sum(1)
    return (lam_inv * proj / Q.shape[2]).mean(), (proj / D).mean().detach()


def prediction_loss(z_pred, z_target, Q=None, lam_r=1.0, lam_t=1.0):
    """Proposal Eq. (unchanged form):   lam_R/D * ||e||^2  +  lam_T/r * ||Q^T e||^2

    e is the latent prediction error. Both latents are L2-normalised and scaled by
    sqrt(D), so the first term equals 2 - 2*cos(pred, target), the usual
    BYOL / JEPA loss, and the loss does not depend on the feature scale.
    The second term adds extra weight to the error along the tangent directions Q.

    Returns (loss, tangent_fraction). tangent_fraction = ||Q^T e||^2 / ||e||^2 is
    the share of the error that lies in the Q subspace (pure chance would be r/D).
    """
    D = z_pred.shape[1]
    e = (F.normalize(z_pred.float(), dim=-1) - F.normalize(z_target.float(), dim=-1)) * D ** 0.5
    sq = e.pow(2).sum(1)
    loss = lam_r * sq / D
    frac = torch.zeros((), device=e.device)
    if Q is not None:
        proj = torch.einsum("bdr,bd->br", Q, e).pow(2).sum(1)
        loss = loss + lam_t * proj / Q.shape[2]
        frac = (proj / sq.clamp_min(1e-12)).mean().detach()
    return loss.mean(), frac

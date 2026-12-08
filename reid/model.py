"""Model pieces.

    image --[frozen CLIP blocks]--> tokens --[top blocks, trainable]--> z   (768-d latent)
                                                                        |
                         BNNeck + classifier (ID loss) <----------------+
                         CameraPredictor g(z, camera) --> predicted latent in another camera

The EMA teacher is a slow-moving copy of the *trainable* parts only (top blocks,
final LayerNorm, predictor). The frozen blocks are shared, so the teacher costs
only a second pass through the top blocks.
"""
import copy
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionModel

CLIP_NAME = "openai/clip-vit-base-patch16"


def _resize_pos_embed(pos, new_hw):
    """CLIP was trained on 224x224 (14x14 patches). We use 256x128 (16x8 patches),
    so the patch position embeddings are bilinearly resized to the new grid."""
    cls_pos, patch_pos = pos[:1], pos[1:]
    side = int(patch_pos.shape[0] ** 0.5)
    grid = patch_pos.reshape(1, side, side, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=new_hw, mode="bilinear", align_corners=False)
    patch_pos = grid.permute(0, 2, 3, 1).reshape(new_hw[0] * new_hw[1], -1)
    return torch.cat([cls_pos, patch_pos], 0)


_NEEDS_CAUSAL_MASK = {}


def _block(blk, h):
    """Run one CLIP transformer layer on any transformers version.

    4.x (laptop: 4.41.2): forward(hidden_states, attention_mask, causal_attention_mask) -> tuple
    5.x (e.g. Kaggle):    forward(hidden_states, attention_mask, **kwargs)              -> tensor
    The signature is checked once per layer class.
    """
    cls = type(blk)
    if cls not in _NEEDS_CAUSAL_MASK:
        _NEEDS_CAUSAL_MASK[cls] = "causal_attention_mask" in inspect.signature(blk.forward).parameters
    out = blk(h, None, None) if _NEEDS_CAUSAL_MASK[cls] else blk(h, None)
    return out[0] if isinstance(out, (tuple, list)) else out


class Head(nn.Module):
    """The trainable top of the encoder: last `n` transformer blocks + final LayerNorm.
    Maps frozen-trunk tokens to the latent z (the CLS token)."""

    def __init__(self, blocks, post_ln):
        super().__init__()
        self.blocks, self.post_ln = blocks, post_ln

    def forward(self, tokens):
        h = tokens
        for blk in self.blocks:
            h = _block(blk, h)
        return self.post_ln(h[:, 0])


class CameraPredictor(nn.Module):
    """The "dynamics model"  z' = g(z, a).

    In my original proposal `a` was a robot action. Here the "action" is a change
    of camera: given the latent of a person and a target camera, predict the
    latent that the same person would have when seen from that camera.
    Residual form: g starts close to the identity and learns the camera shift.
    """

    def __init__(self, dim, num_cams, cam_dim=64, hidden=1024):
        super().__init__()
        self.cam = nn.Embedding(num_cams, cam_dim)
        self.net = nn.Sequential(nn.Linear(dim + cam_dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.normal_(self.net[-1].weight, std=1e-3)  # near-identity start
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, cam):
        return z + self.net(torch.cat([z, self.cam(cam)], dim=-1))


class ClipReID(nn.Module):
    def __init__(self, num_ids, num_cams, unfreeze=2, use_predictor=True):
        super().__init__()
        clip = CLIPVisionModel.from_pretrained(CLIP_NAME)
        clip = getattr(clip, "vision_model", clip)   # 4.x nests the parts; 5.x has them on the model
        emb = clip.embeddings
        self.dim = emb.class_embedding.shape[0]
        self.unfreeze = unfreeze

        # ---- frozen trunk -------------------------------------------------
        self.patch_embed = emb.patch_embedding
        self.cls_token = nn.Parameter(emb.class_embedding.detach().clone())
        self.pos = nn.Parameter(_resize_pos_embed(emb.position_embedding.weight.detach(), (16, 8)))
        # "pre_layrnorm" (sic) is the attribute name in transformers 4.x; accept a corrected name too.
        self.pre_ln = getattr(clip, "pre_layrnorm", None) or getattr(clip, "pre_layernorm")
        layers = list(clip.encoder.layers)
        split = len(layers) - unfreeze
        self.trunk_blocks = nn.ModuleList(layers[:split])
        for p in self.trunk_parameters():
            p.requires_grad_(False)

        # ---- trainable student head + its EMA teacher ----------------------
        self.head = Head(nn.ModuleList(layers[split:]), clip.post_layernorm)
        self.bnneck = nn.BatchNorm1d(self.dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(self.dim, num_ids, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)
        self.predictor = CameraPredictor(self.dim, num_cams) if use_predictor else None

        self.ema_head = copy.deepcopy(self.head).requires_grad_(False)
        self.ema_predictor = copy.deepcopy(self.predictor).requires_grad_(False) if use_predictor else None

    def trunk_parameters(self):
        yield self.cls_token
        yield self.pos
        for m in (self.patch_embed, self.pre_ln, self.trunk_blocks):
            yield from m.parameters()

    def train(self, mode=True):
        super().train(mode)
        # frozen and teacher parts always stay in eval mode
        for m in (self.patch_embed, self.pre_ln, self.trunk_blocks, self.ema_head, self.ema_predictor):
            if m is not None:
                m.eval()
        return self

    @torch.no_grad()
    def trunk(self, x):
        """Frozen part: image -> patch tokens. No gradients, so it is cheap in memory."""
        h = self.patch_embed(x).flatten(2).transpose(1, 2)
        h = torch.cat([self.cls_token.expand(h.shape[0], 1, -1).to(h.dtype), h], 1)
        h = self.pre_ln(h + self.pos.to(h.dtype))
        for blk in self.trunk_blocks:
            h = _block(blk, h)
        return h

    @torch.no_grad()
    def update_ema(self, m):
        """teacher <- m * teacher + (1 - m) * student"""
        pairs = [(self.ema_head, self.head)]
        if self.predictor is not None:
            pairs.append((self.ema_predictor, self.predictor))
        for ema, stu in pairs:
            for pe, ps in zip(ema.parameters(), stu.parameters()):
                pe.mul_(m).add_(ps.detach(), alpha=1 - m)

    @staticmethod
    @torch.no_grad()
    def ema_gap(student, teacher):
        """||student - teacher|| / ||student|| over all weights: how far the EMA teacher trails."""
        d = n = 0.0
        for ps, pt in zip(student.parameters(), teacher.parameters()):
            d += (ps.float() - pt.float()).pow(2).sum().item()
            n += ps.float().pow(2).sum().item()
        return (d / max(n, 1e-30)) ** 0.5

    @torch.no_grad()
    def embed(self, x):
        """Retrieval feature used at test time: BNNeck(z), L2-normalised."""
        return F.normalize(self.bnneck(self.head(self.trunk(x)).float()), dim=-1)

    @torch.no_grad()
    def embed_canonical(self, x):
        """Camera-canonicalised retrieval feature: BNNeck(mean over c of g(z, c)), L2-normalised.

        The predictor g is asked where the latent would go in each of the 6 cameras and the
        answers are averaged, so no reference camera has to be chosen. g takes only the
        latent and the TARGET camera, so the image's own camera label is not needed.
        The same BNNeck and normalisation as embed() are applied, so the only difference
        from the plain feature is the predictor step.
        """
        z = self.head(self.trunk(x)).float()
        B, D = z.shape
        C = self.predictor.cam.num_embeddings
        cams = torch.arange(C, device=z.device)
        g = self.predictor(z[:, None, :].expand(B, C, D).reshape(-1, D), cams.repeat(B))
        return F.normalize(self.bnneck(g.float().view(B, C, D).mean(1)), dim=-1)

    # Only the trained parts are saved, which keeps checkpoints small (~60 MB at unfreeze=2).
    _SAVED = ("head", "bnneck", "predictor", "ema_head", "ema_predictor")

    def trained_state(self):
        return {k: getattr(self, k).state_dict() for k in self._SAVED if getattr(self, k) is not None}

    def load_trained_state(self, state):
        for k, sd in state.items():
            getattr(self, k).load_state_dict(sd)

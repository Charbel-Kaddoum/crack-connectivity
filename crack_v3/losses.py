"""Training objectives for v3. All computed in float32.

base        : pixel BCE + soft Dice (Dice over the whole batch, so crops without crack are fine)
skeleton    : Skeleton Recall (Kirchhoff et al., ECCV 2024). Target = reference skeleton
              dilated with a radius-2 diamond ("tube") and kept inside the reference.
              Loss = 1 - sum(p * tube) / sum(tube). Rewards covering the whole centreline,
              so faint stretches that break a crack get extra gradient. Costs ~nothing.
affinity    : auxiliary directional connectivity (in the spirit of affinity/connectivity
              heads such as DconnNet, and of maximin-affinity training). For 4 directions and
              distances 1 and 3 px the head predicts "p and p+offset are on the SAME annotated
              crack". Two different cracks 2-3 px apart give target 0 at distance 3, so the
              network is told explicitly not to merge them; a faint gap inside one crack gives
              target 1. Only pixel pairs with at least one crack endpoint are scored.
soft-clDice : kept for comparison with v2 (common.soft_cldice_loss).
"""
import torch
import torch.nn.functional as F

from common import soft_cldice_loss

AFF_OFFSETS = [(0, 1), (1, 0), (1, 1), (1, -1), (0, 3), (3, 0), (3, 3), (3, -3)]


def base_loss(logits, target):
    prob = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    dice = (2 * (prob * target).sum() + 1.0) / (prob.sum() + target.sum() + 1.0)
    return bce + (1 - dice)


def skeleton_recall_loss(prob, tube):
    """Batch-level soft recall of the tubed skeleton."""
    denom = tube.sum()
    if denom < 1:
        return prob.sum() * 0
    return 1 - (prob * tube).sum() / denom


def _shift_pairs(t, dy, dx):
    """Views a = t[p], b = t[p + (dy, dx)] over the valid overlap (t: B x H x W)."""
    H, W = t.shape[-2:]
    ys_a = slice(0, H - dy) if dy >= 0 else slice(-dy, H)
    ys_b = slice(dy, H) if dy >= 0 else slice(0, H + dy)
    xs_a = slice(0, W - dx) if dx >= 0 else slice(-dx, W)
    xs_b = slice(dx, W) if dx >= 0 else slice(0, W + dx)
    return t[..., ys_a, xs_a], t[..., ys_b, xs_b], (ys_a, xs_a)


def affinity_loss(aff_logits, labels):
    """aff_logits: B x 8 x H x W.  labels: B x H x W int (0 = background, k = crack component k)."""
    total, count = aff_logits.new_zeros(()), 0
    for c, (dy, dx) in enumerate(AFF_OFFSETS):
        la, lb, (ys, xs) = _shift_pairs(labels, dy, dx)
        target = ((la > 0) & (la == lb)).float()
        weight = ((la > 0) | (lb > 0)).float()
        if weight.sum() < 1:
            continue
        logit = aff_logits[:, c][..., ys, xs]
        l = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
        total = total + (l * weight).sum() / weight.sum()
        count += 1
    return total / max(count, 1)


def objective(out, batch, cfg):
    """Returns (total loss, dict of parts). cfg keys: srec_weight, aff_weight, cl_weight."""
    logits = out["logits"].float()
    target = batch["mask"]
    loss = base_loss(logits, target)
    parts = {"base": float(loss.detach())}
    prob = logits.sigmoid()
    if cfg.get("srec_weight", 0) > 0:
        l = skeleton_recall_loss(prob, batch["tube"])
        loss = loss + cfg["srec_weight"] * l
        parts["srec"] = float(l.detach())
    if cfg.get("aff_weight", 0) > 0 and out.get("aff") is not None:
        l = affinity_loss(out["aff"].float(), batch["labels"])
        loss = loss + cfg["aff_weight"] * l
        parts["aff"] = float(l.detach())
    if cfg.get("cl_weight", 0) > 0:
        l = soft_cldice_loss(prob, target, 10)
        loss = loss + cfg["cl_weight"] * l
        parts["cl"] = float(l.detach())
    return loss, parts

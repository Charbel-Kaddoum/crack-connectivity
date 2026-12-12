"""Shared pieces: data loading, the compact U-Net, the losses and the metrics.

The architecture and the losses are the same as in the earlier project code
(CompactUNet, BCE + soft Dice, soft-clDice from Shit et al. 2021), so the new
runs stay comparable with the proposal. Only DeepCrack is used.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

EIGHT = np.ones((3, 3), dtype=bool)
SPLITS = ("train", "validation", "test")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_manifest(path):
    """Return {"train": [...], "validation": [...], "test": [...]} from the audited JSON.

    Each record must have "image", "mask" and "group". Membership comes only from
    the manifest, never from the folder name (validation images live in train_img/).
    """
    manifest = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    out = {}
    for split in SPLITS:
        rows = manifest[split]
        for r in rows:
            for key in ("image", "mask", "group"):
                if key not in r:
                    raise KeyError(f"Record in '{split}' has no '{key}': {r}")
        out[split] = rows
    # Leakage guard: no image or group may appear in two splits.
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if {r["image"] for r in out[a]} & {r["image"] for r in out[b]}:
            raise ValueError(f"Image shared between {a} and {b}")
        if {str(r["group"]) for r in out[a]} & {str(r["group"]) for r in out[b]}:
            raise ValueError(f"Filename group shared between {a} and {b}")
    return out


def read_pair(root, record):
    """RGB uint8 (H, W, 3) and boolean mask (H, W)."""
    root = Path(root)
    with Image.open(root / record["image"]) as im:
        rgb = np.array(im.convert("RGB"))
    with Image.open(root / record["mask"]) as im:
        lab = np.array(im.convert("L"))
    if rgb.shape[:2] != lab.shape:
        raise ValueError(f"Size mismatch: {record['image']}")
    return rgb, lab > 127


def image_id(record):
    return Path(record["image"]).name


# ----------------------------------------------------------------------------
# Model and losses (torch imported lazily so the metric code runs without it)
# ----------------------------------------------------------------------------
def build_model():
    import torch
    from torch import nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
                             nn.Conv2d(b, b, 3, padding=1), nn.ReLU())

    class CompactUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = block(3, 16)
            self.enc2 = block(16, 32)
            self.pool = nn.MaxPool2d(2)
            self.center = block(32, 64)
            self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec2 = block(64, 32)
            self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.dec1 = block(32, 16)
            self.out = nn.Conv2d(16, 1, 1)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            c = self.center(self.pool(e2))
            d2 = self.dec2(torch.cat((self.up2(c), e2), dim=1))
            return self.out(self.dec1(torch.cat((self.up1(d2), e1), dim=1)))

    return CompactUNet()


def soft_erode(x):
    import torch
    import torch.nn.functional as F
    v = -F.max_pool2d(-x, (3, 1), stride=1, padding=(1, 0))
    h = -F.max_pool2d(-x, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(v, h)


def soft_skeleton(x, iterations):
    import torch.nn.functional as F

    def opened(y):
        return F.max_pool2d(soft_erode(y), 3, stride=1, padding=1)

    skel = F.relu(x - opened(x))
    for _ in range(iterations):
        x = soft_erode(x)
        delta = F.relu(x - opened(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(prob, target, iterations):
    import torch
    axes, eps = (1, 2, 3), 1e-6
    sp = soft_skeleton(prob, iterations)
    with torch.no_grad():
        st = soft_skeleton(target, iterations)
    tprec = ((sp * target).sum(axes) + eps) / (sp.sum(axes) + eps)
    tsens = ((st * prob).sum(axes) + eps) / (st.sum(axes) + eps)
    return (1 - 2 * tprec * tsens / (tprec + tsens + eps)).mean()


def objective(logits, target, cl_weight=0.0, iterations=10):
    """BCE + per-image soft Dice (+ cl_weight * soft-clDice). Computed in float32."""
    import torch.nn.functional as F
    logits, target = logits.float(), target.float()
    prob = logits.sigmoid()
    axes, eps = (1, 2, 3), 1e-6
    dice = (2 * (prob * target).sum(axes) + eps) / (prob.sum(axes) + target.sum(axes) + eps)
    loss = F.binary_cross_entropy_with_logits(logits, target) + (1 - dice).mean()
    if cl_weight > 0:
        loss = loss + cl_weight * soft_cldice_loss(prob, target, iterations)
    return loss


# ----------------------------------------------------------------------------
# Post-processing
# ----------------------------------------------------------------------------
def closing(mask, kernel):
    """Morphological closing with an OpenCV ellipse (kernel 3 = cross, as before)."""
    if not kernel:
        return mask
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _ratio(a, b):
    return float(a) / b if b else 0.0


def skeleton(mask, method="skeletonize"):
    from skimage.morphology import skeletonize, medial_axis, thin
    if method == "skeletonize":
        return skeletonize(mask)
    if method == "medial_axis":
        return medial_axis(mask)
    if method == "thin":
        return thin(mask)
    raise ValueError(method)


def skeleton_length(skel):
    """Length of a 1-px skeleton in pixels: half of each 8-neighbour link,
    straight links count 1, diagonal links count sqrt(2)."""
    s = skel.astype(np.uint8)
    straight = (s[:, :-1] & s[:, 1:]).sum() + (s[:-1, :] & s[1:, :]).sum()
    diag = (s[:-1, :-1] & s[1:, 1:]).sum() + (s[:-1, 1:] & s[1:, :-1]).sum()
    neighbours = ndimage.convolve(s, EIGHT.astype(np.uint8), mode="constant") - s
    isolated = int(((s == 1) & (neighbours == 0)).sum())
    return float(straight + np.sqrt(2) * diag + isolated)


def holes(mask):
    """Number of background regions fully enclosed by foreground (Betti-1, 4-connected background)."""
    padded = np.pad(~mask, 1, constant_values=True)
    _, n = ndimage.label(padded)  # default structure = 4-connectivity
    return n - 1


def component_metrics(pred, ref):
    """Component-level counts.

    missed      : reference components touching no predicted pixel
    fragmented  : reference components touched by >= 2 predicted components
    merged_pred : predicted components touching >= 2 reference components
                  (whole-image false-bridge count; see paper for the caveat that
                  two annotated pieces can belong to one physical crack)
    merged_ref  : reference components that sit inside such a merged prediction
    """
    rl, nr = ndimage.label(ref, EIGHT)
    pl, npd = ndimage.label(pred, EIGHT)
    both = (rl > 0) & (pl > 0)
    pairs = np.unique(rl[both].astype(np.int64) * (npd + 1) + pl[both])
    r_of, p_of = pairs // (npd + 1), pairs % (npd + 1)
    hits_per_ref = np.bincount(r_of, minlength=nr + 1)[1:]
    refs_per_pred = np.bincount(p_of, minlength=npd + 1)[1:]
    merged_ids = np.flatnonzero(refs_per_pred >= 2) + 1
    merged_ref = len(np.unique(r_of[np.isin(p_of, merged_ids)]))
    # Tolerant version: reference pieces closer than 2*tol px count as one crack,
    # so joining an annotation gap of a few pixels is not called a false bridge.
    tol = 2
    grouped, _ = ndimage.label(ndimage.binary_dilation(ref, EIGHT, iterations=tol), EIGHT)
    group_of_ref = np.zeros(nr + 1, np.int64)
    if nr:
        group_of_ref[1:] = ndimage.maximum(grouped, rl, index=np.arange(1, nr + 1)).astype(np.int64)
    gp = np.unique(group_of_ref[r_of] * (npd + 1) + p_of)
    groups_per_pred = np.bincount(gp % (npd + 1), minlength=npd + 1)[1:]
    return dict(ref_components=nr, pred_components=npd,
                missed=int((hits_per_ref == 0).sum()),
                fragmented=int((hits_per_ref >= 2).sum()),
                merged_pred=int(len(merged_ids)),
                merged_ref=int(merged_ref),
                merged_pred_tol=int((groups_per_pred >= 2).sum()),
                betti0_error=abs(npd - nr),
                betti1_error=abs(holes(pred) - holes(ref)))


def image_metrics(pred, ref, ref_skel=None, skel_method="skeletonize"):
    tp = int(np.count_nonzero(pred & ref))
    fp = int(np.count_nonzero(pred)) - tp
    fn = int(np.count_nonzero(ref)) - tp
    tn = int(ref.size) - tp - fp - fn
    ps = skeleton(pred, skel_method)
    rs = ref_skel if ref_skel is not None else skeleton(ref, skel_method)
    clp = _ratio(np.count_nonzero(ps & ref), np.count_nonzero(ps))
    clr = _ratio(np.count_nonzero(rs & pred), np.count_nonzero(rs))
    pred_len, ref_len = skeleton_length(ps), skeleton_length(rs)
    out = dict(TP=tp, FP=fp, FN=fn, TN=tn,
               dice=_ratio(2 * tp, 2 * tp + fp + fn), iou=_ratio(tp, tp + fp + fn),
               precision=_ratio(tp, tp + fp), recall=_ratio(tp, tp + fn),
               cl_precision=clp, cl_recall=clr, cldice=_ratio(2 * clp * clr, clp + clr),
               pred_length=pred_len, ref_length=ref_len,
               length_error=_ratio(pred_len - ref_len, ref_len))
    out.update(component_metrics(pred, ref))
    return out


def site_outcome(mask, site):
    """Score one marked site inside its crop with 8-connected paths.

    continuity: continuous / broken / endpoint_miss
    separation: false_bridge / separate / endpoint_miss
    """
    x0, x1, y0, y1 = site["x0"], site["x1"], site["y0"], site["y1"]
    cut = mask[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    r2 = site["radius"] ** 2
    a = cut & ((xx - site["ax"]) ** 2 + (yy - site["ay"]) ** 2 <= r2)
    b = cut & ((xx - site["bx"]) ** 2 + (yy - site["by"]) ** 2 <= r2)
    if not a.any() or not b.any():
        return "endpoint_miss"
    reached = ndimage.binary_propagation(a, structure=EIGHT, mask=cut)
    joined = bool((reached & b).any())
    if site["kind"] == "continuity":
        return "continuous" if joined else "broken"
    return "false_bridge" if joined else "separate"

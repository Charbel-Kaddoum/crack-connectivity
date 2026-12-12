"""Data for v3: DeepCrack via the audited manifest, external datasets via an index JSON
written by prepare_external.py. Everything is cached in RAM and augmented in the main
process (no worker processes, so it is safe in Windows Jupyter).

Training samples are random square crops (default 352 px):
  * half the crops are centred near a random crack pixel, half are uniform
  * dihedral augmentation (4 rotations x mirror), applied identically to photo and masks
  * mild scale change (0.75-1.25), brightness / contrast / gamma / saturation jitter,
    occasional blur and noise (photo only)
Validation and test always use the full native image, no augmentation.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from common import EIGHT, image_id, load_manifest, read_pair

DIAMOND2 = ndimage.generate_binary_structure(2, 1)  # cross; 2 iterations = radius-2 diamond


def tubed_skeleton(mask):
    """Skeleton Recall target: skeleton dilated by a radius-2 diamond, kept inside the mask."""
    if not mask.any():
        return np.zeros_like(mask)
    sk = skeletonize(mask)
    return ndimage.binary_dilation(sk, DIAMOND2, iterations=2) & mask


class Sample:
    __slots__ = ("key", "group", "rgb", "mask", "tube", "source")

    def __init__(self, key, group, rgb, mask, source):
        self.key, self.group, self.rgb, self.mask, self.source = key, group, rgb, mask, source
        self.tube = tubed_skeleton(mask)


def load_deepcrack(data_root, manifest, split, limit=0):
    rows = load_manifest(manifest)[split]
    if limit:
        rows = rows[:limit]
    out = []
    for r in rows:
        rgb, ref = read_pair(data_root, r)
        out.append(Sample(image_id(r), str(r["group"]), rgb, ref, "deepcrack"))
    return out


def load_index(index_path, split, max_per_dataset=0, datasets=None):
    """External data: index JSON from prepare_external.py ({"root":..., "records":[...]})."""
    idx = json.loads(Path(index_path).read_text())
    counts, out = {}, []
    for r in idx["records"]:
        if r["split"] != split or r.get("excluded"):
            continue
        if datasets and r["dataset"] not in datasets:
            continue
        if max_per_dataset and counts.get(r["dataset"], 0) >= max_per_dataset:
            continue
        rgb, ref = read_pair(idx["root"], r)
        out.append(Sample(r["dataset"] + "/" + Path(r["image"]).name, r["dataset"] + "/" + str(r["group"]),
                          rgb, ref, r["dataset"]))
        counts[r["dataset"]] = counts.get(r["dataset"], 0) + 1
    return out


# ----------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------
def _pad_to(a, size, value):
    h, w = a.shape[:2]
    ph, pw = max(0, size - h), max(0, size - w)
    if not ph and not pw:
        return a
    pad = ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)) + ((0, 0),) * (a.ndim - 2)
    if value is None:
        return np.pad(a, pad, mode="reflect")
    return np.pad(a, pad, mode="constant", constant_values=value)


def random_crop(s, size, rng, pos_frac=0.5, scale=(0.75, 1.25)):
    sc = rng.uniform(*scale) if rng.random() < 0.5 else 1.0
    win = int(round(size / sc))
    rgb, mask, tube = _pad_to(s.rgb, win, None), _pad_to(s.mask, win, False), _pad_to(s.tube, win, False)
    h, w = mask.shape
    if rng.random() < pos_frac and mask.any():
        ys, xs = np.nonzero(mask)
        i = rng.integers(len(ys))
        cy = ys[i] + rng.integers(-win // 4, win // 4 + 1)
        cx = xs[i] + rng.integers(-win // 4, win // 4 + 1)
        y0 = int(np.clip(cy - win // 2, 0, h - win))
        x0 = int(np.clip(cx - win // 2, 0, w - win))
    else:
        y0 = int(rng.integers(0, h - win + 1))
        x0 = int(rng.integers(0, w - win + 1))
    sl = np.s_[y0:y0 + win, x0:x0 + win]
    rgb, mask, tube = rgb[sl], mask[sl], tube[sl]
    if win != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
        tube = cv2.resize(tube.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool) & mask
    k = int(rng.integers(4))
    rgb, mask, tube = np.rot90(rgb, k), np.rot90(mask, k), np.rot90(tube, k)
    if rng.random() < 0.5:
        rgb, mask, tube = rgb[:, ::-1], mask[:, ::-1], tube[:, ::-1]
    return np.ascontiguousarray(rgb), np.ascontiguousarray(mask), np.ascontiguousarray(tube)


def photometric(rgb, rng):
    x = rgb.astype(np.float32) / 255.0
    if rng.random() < 0.8:
        x = x * rng.uniform(0.75, 1.25) + rng.uniform(-0.08, 0.08)            # contrast, brightness
    if rng.random() < 0.3:
        g = x.mean(axis=2, keepdims=True)
        x = g + (x - g) * rng.uniform(0.6, 1.4)                                 # saturation
    x = np.clip(x, 0, 1)
    if rng.random() < 0.3:
        x = x ** rng.uniform(0.75, 1.33)                                        # gamma
    if rng.random() < 0.1:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.0))
    if rng.random() < 0.1:
        x = x + rng.normal(0, rng.uniform(0.005, 0.02), x.shape).astype(np.float32)
    return np.clip(x, 0, 1).astype(np.float32)


def make_batch(samples, idx, size, rng, need_labels, device):
    import torch
    xs, ms, ts, ls = [], [], [], []
    for i in idx:
        rgb, mask, tube = random_crop(samples[i], size, rng)
        xs.append(photometric(rgb, rng))
        ms.append(mask)
        ts.append(tube)
        if need_labels:
            ls.append(ndimage.label(mask, EIGHT)[0].astype(np.int32))
    batch = dict(image=torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2),
                 mask=torch.from_numpy(np.stack(ms)).unsqueeze(1).float(),
                 tube=torch.from_numpy(np.stack(ts)).unsqueeze(1).float())
    if need_labels:
        batch["labels"] = torch.from_numpy(np.stack(ls)).long()
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def to_tensor(rgb):
    import torch
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float().div(255)

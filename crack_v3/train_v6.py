"""train_v3.py plus one v6 option. Run from inside crack_v3. Every other argument is train_v3's.

  --sample hard   change WHICH crops the model sees (loss, model and every other setting unchanged):
                    40%  uniform random crops
                    20%  ordinary crack-centred crops (as before)
                    20%  centred on a THIN (<= 3 px wide) or LOW-CONTRAST crack pixel
                    20%  centred on a HARD BACKGROUND pixel: dark, line-like texture (black top-hat)
                         at least 10 px away from any annotated crack (stone joints, stains, shadows)
                  The default v3 mix is 50% crack-centred / 50% random.
                  Everything is computed from TRAINING photos and masks only, once, at start-up.
                  "Low contrast" = the bottom third, over all training centre-line pixels, of
                  (local background brightness - crack brightness). No model predictions are used
                  (no out-of-fold mining), so no extra runs are needed.

    python train_v6.py --sample hard --data D --manifest M --out runs_v3/r34_hard_s42 --seed 42
    python train_v6.py --srec 0.25 --data D --manifest M --out runs_v3/r34_srec025_s42 --seed 42
"""
import sys

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

import data
import train_v3

SAMPLE = "default"
if "--sample" in sys.argv:
    i = sys.argv.index("--sample"); SAMPLE = sys.argv[i + 1]; del sys.argv[i:i + 2]

MIX = (0.40, 0.20, 0.20, 0.20)            # random, crack, thin/low-contrast, hard background
THIN_PX, BG_MIN_DIST, TOPHAT_K, BG_TOP = 3.0, 10, 15, 0.02
_POOLS = {}                                # sample key -> dict(crack=, hard=, bg=) arrays of (y, x)


def _features(s):
    """Per-image candidate pixels; contrast is kept for the global low-contrast cut."""
    g = cv2.cvtColor(s.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = s.mask
    out = dict(crack=np.argwhere(m))
    sk = skeletonize(m) if m.any() else np.zeros_like(m)
    if sk.any():
        width = 2 * ndimage.distance_transform_edt(m)[sk]
        bgm = (~ndimage.binary_dilation(m, iterations=2)).astype(np.float32)
        bg = cv2.GaussianBlur(g * bgm, (0, 0), 8) / np.maximum(cv2.GaussianBlur(bgm, (0, 0), 8), 1e-3)
        pts = np.argwhere(sk)
        out.update(sk_pts=pts, sk_width=width, sk_contrast=(bg - g)[sk])
    else:
        out.update(sk_pts=np.zeros((0, 2), int), sk_width=np.zeros(0), sk_contrast=np.zeros(0))
    th = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TOPHAT_K, TOPHAT_K)))
    far = ndimage.distance_transform_edt(~m) > BG_MIN_DIST if m.any() else np.ones_like(m)
    cand = th[far]
    out["bg"] = np.argwhere(far & (th >= np.quantile(cand, 1 - BG_TOP))) if cand.size else np.zeros((0, 2), int)
    return out


def prepare_pools(samples):
    feats = {s.key: _features(s) for s in samples}
    allc = np.concatenate([f["sk_contrast"] for f in feats.values()]) if feats else np.zeros(0)
    cut = float(np.quantile(allc, 1 / 3)) if allc.size else 0.0
    n_thin = n_low = n_bg = 0
    for s in samples:
        f = feats[s.key]
        sel = (f["sk_width"] <= THIN_PX) | (f["sk_contrast"] <= cut)
        n_thin += int((f["sk_width"] <= THIN_PX).sum()); n_low += int((f["sk_contrast"] <= cut).sum())
        n_bg += len(f["bg"])
        _POOLS[s.key] = dict(crack=f["crack"], hard=f["sk_pts"][sel], bg=f["bg"])
    print(f"v6 hard sampling: {len(samples)} images, thin centre-line px {n_thin}, low-contrast px {n_low} "
          f"(contrast cut {cut:.1f} grey levels), hard-background px {n_bg}", flush=True)


def random_crop_v6(s, size, rng, pos_frac=0.5, scale=(0.75, 1.25)):
    """Same geometry and augmentation as data.random_crop; only the crop centre is chosen differently."""
    pools = _POOLS.get(s.key)
    if pools is None:
        return _orig_crop(s, size, rng, pos_frac, scale)
    sc = rng.uniform(*scale) if rng.random() < 0.5 else 1.0
    win = int(round(size / sc))
    rgb, mask, tube = data._pad_to(s.rgb, win, None), data._pad_to(s.mask, win, False), data._pad_to(s.tube, win, False)
    h, w = mask.shape
    oy, ox = (h - s.mask.shape[0]) // 2, (w - s.mask.shape[1]) // 2        # padding offset
    kind = rng.choice(4, p=MIX)
    pool = (None, pools["crack"], pools["hard"], pools["bg"])[kind]
    if pool is not None and len(pool) == 0:
        pool = pools["crack"] if kind == 2 and len(pools["crack"]) else None   # fall back sensibly
    if pool is not None and len(pool):
        cy, cx = pool[rng.integers(len(pool))]
        cy, cx = cy + oy + rng.integers(-win // 4, win // 4 + 1), cx + ox + rng.integers(-win // 4, win // 4 + 1)
        y0 = int(np.clip(cy - win // 2, 0, h - win)); x0 = int(np.clip(cx - win // 2, 0, w - win))
    else:
        y0 = int(rng.integers(0, h - win + 1)); x0 = int(rng.integers(0, w - win + 1))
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


_orig_crop = data.random_crop
if SAMPLE == "hard":
    _load = train_v3.load_deepcrack

    def load_and_pool(data_root, manifest, split, limit=0):
        out = _load(data_root, manifest, split, limit)
        if split == "train":
            prepare_pools(out)
        return out

    train_v3.load_deepcrack = load_and_pool
    data.random_crop = random_crop_v6          # data.make_batch looks it up at call time
    print("v6: hard-example crop sampling ON (40/20/20/20)", flush=True)
elif SAMPLE != "default":
    raise SystemExit(f"unknown --sample {SAMPLE}")

if __name__ == "__main__":
    train_v3.main()
    import json
    from pathlib import Path
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    for f in ("config.json", "run.json"):
        p = out / f
        if p.exists():
            d = json.loads(p.read_text()); d.update(v6_sample=SAMPLE, v6_mix=list(MIX) if SAMPLE == "hard" else None)
            p.write_text(json.dumps(d, indent=2))

"""train_v3.py with two v5 options. Run from inside crack_v3. Every other argument is train_v3's.

  --aug dg       domain-generalisation augmentation, aimed at the fresh sets (thin cracks, grey photos):
                 * wider scale range 0.5-1.5 (zooming OUT makes DeepCrack cracks as thin as CRKWH100 /
                   CrackLS315 ones); masks are shrunk with area averaging (kept if >= 25% covered), so
                   1-px cracks survive the downscale instead of vanishing as with nearest-neighbour
                 * random grayscale (40%): both fresh sets are grey, DeepCrack is colour
                 * stronger photometric jitter, blur, noise, JPEG re-compression, random shadows
  --ema 0.999    keep an exponential moving average of the weights (and BN statistics). Validation and
                 checkpoints use the EMA weights, so best_model.pt / last_model.pt ARE the EMA model and
                 load_run / predict_v3 work unchanged. EMA weights sit in flatter minima, which usually
                 transfer better.

    python train_v5.py --aug dg --ema 0.999 --data D --manifest M --out runs_v3/r34_dg_ema_s42 --seed 42
"""
import sys

import cv2
import numpy as np
import torch

import data
import train_v3

AUG, EMA = "default", 0.0
if "--aug" in sys.argv:
    i = sys.argv.index("--aug"); AUG = sys.argv[i + 1]; del sys.argv[i:i + 2]
if "--ema" in sys.argv:
    i = sys.argv.index("--ema"); EMA = float(sys.argv[i + 1]); del sys.argv[i:i + 2]


# ---------------------------------------------------------------- augmentation
def _shrink_mask(m, size):
    """Downscale a boolean mask without losing thin lines (area average, keep >= 25%)."""
    a = cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return a >= 0.25


def random_crop_dg(s, size, rng, pos_frac=0.5, scale=(0.5, 1.5)):
    sc = float(np.exp(rng.uniform(np.log(scale[0]), np.log(scale[1])))) if rng.random() < 0.7 else 1.0
    win = int(round(size / sc))
    rgb, mask, tube = data._pad_to(s.rgb, win, None), data._pad_to(s.mask, win, False), data._pad_to(s.tube, win, False)
    h, w = mask.shape
    if rng.random() < pos_frac and mask.any():
        ys, xs = np.nonzero(mask)
        i = rng.integers(len(ys))
        cy = ys[i] + rng.integers(-win // 4, win // 4 + 1)
        cx = xs[i] + rng.integers(-win // 4, win // 4 + 1)
        y0 = int(np.clip(cy - win // 2, 0, h - win)); x0 = int(np.clip(cx - win // 2, 0, w - win))
    else:
        y0 = int(rng.integers(0, h - win + 1)); x0 = int(rng.integers(0, w - win + 1))
    sl = np.s_[y0:y0 + win, x0:x0 + win]
    rgb, mask, tube = rgb[sl], mask[sl], tube[sl]
    if win > size:                                   # zoom out: cracks get thinner
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        mask = _shrink_mask(mask, size); tube = _shrink_mask(tube, size) & mask
    elif win < size:                                 # zoom in
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
        tube = cv2.resize(tube.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool) & mask
    k = int(rng.integers(4))
    rgb, mask, tube = np.rot90(rgb, k), np.rot90(mask, k), np.rot90(tube, k)
    if rng.random() < 0.5:
        rgb, mask, tube = rgb[:, ::-1], mask[:, ::-1], tube[:, ::-1]
    return np.ascontiguousarray(rgb), np.ascontiguousarray(mask), np.ascontiguousarray(tube)


def photometric_dg(rgb, rng):
    x = rgb.astype(np.float32) / 255.0
    if rng.random() < 0.4:                                                     # grayscale (fresh sets are grey)
        g = x @ np.array([0.299, 0.587, 0.114], np.float32)
        x = np.repeat(g[..., None], 3, axis=2)
    elif rng.random() < 0.3:
        x = x * rng.uniform(0.85, 1.15, size=3).astype(np.float32)             # colour cast
    if rng.random() < 0.9:
        x = x * rng.uniform(0.6, 1.4) + rng.uniform(-0.15, 0.15)               # contrast, brightness
    if rng.random() < 0.2:                                                     # soft shadow / uneven light
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ang = rng.uniform(0, 2 * np.pi)
        ramp = (np.cos(ang) * xx + np.sin(ang) * yy) / max(h, w)
        x = x * (1 - rng.uniform(0.1, 0.5) * (ramp - ramp.min()) / max(1e-6, np.ptp(ramp)))[..., None]
    x = np.clip(x, 0, 1)
    if rng.random() < 0.3:
        x = x ** rng.uniform(0.7, 1.5)                                         # gamma
    if rng.random() < 0.2:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.2))
    if rng.random() < 0.25:
        x = x + rng.normal(0, rng.uniform(0.005, 0.04), x.shape).astype(np.float32)
    x = np.clip(x, 0, 1).astype(np.float32)
    if rng.random() < 0.25:                                                    # JPEG artefacts
        ok, enc = cv2.imencode(".jpg", (x * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        if ok:
            x = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
    return np.ascontiguousarray(x)


if AUG == "dg":
    data.random_crop = random_crop_dg        # data.make_batch looks these up at call time
    data.photometric = photometric_dg
    print("v5: domain-generalisation augmentation ON", flush=True)

# ---------------------------------------------------------------- EMA
if EMA > 0:
    print(f"v5: weight EMA {EMA} ON (validation and checkpoints use EMA weights)", flush=True)

    class _EMAHook:
        """Wraps the training model: after each optimiser step update EMA; swap EMA in for validate/save."""
        model = None
        ema = None
        step = 0

        @classmethod
        @torch.no_grad()
        def update(cls):
            sd = cls.model.state_dict()
            if cls.ema is None:
                cls.ema = {k: v.detach().clone() for k, v in sd.items()}
                return
            cls.step += 1
            d = min(EMA, (1 + cls.step) / (10 + cls.step))
            for k, v in sd.items():
                if v.dtype.is_floating_point:
                    cls.ema[k].mul_(d).add_(v.detach(), alpha=1 - d)
                else:
                    cls.ema[k].copy_(v)

    # hook 1: capture the model when train_v3 builds it
    _build = train_v3.build
    def build_hook(cfg, pretrained=True):
        m = _build(cfg, pretrained)
        _EMAHook.model = m
        return m
    train_v3.build = build_hook

    # hook 2: GradScaler.step -> update EMA right after each optimiser step
    _Scaler = torch.amp.GradScaler
    class ScalerEMA(_Scaler):
        def step(self, *a, **k):
            r = super().step(*a, **k)
            _EMAHook.update()
            return r
    train_v3.torch.amp.GradScaler = ScalerEMA

    def _swap():
        """Exchange live and EMA weights in place (call twice to restore)."""
        sd = _EMAHook.model.state_dict()
        for k, v in sd.items():
            tmp = v.detach().clone(); v.copy_(_EMAHook.ema[k]); _EMAHook.ema[k].copy_(tmp)

    # hook 3: validate with EMA weights
    _validate = train_v3.validate
    def validate_ema(model, samples, device, amp):
        if _EMAHook.ema is None:
            return _validate(model, samples, device, amp)
        _swap()
        try:
            return _validate(model, samples, device, amp)
        finally:
            _swap()
    train_v3.validate = validate_ema

    # hook 4: every checkpoint saves the EMA weights
    _save = torch.save
    def save_ema(obj, f, *a, **k):
        if _EMAHook.ema is not None and isinstance(obj, dict) and obj and all(torch.is_tensor(v) for v in obj.values()):
            obj = {k2: v.detach().clone() for k2, v in _EMAHook.ema.items()}
        return _save(obj, f, *a, **k)
    train_v3.torch.save = save_ema

if __name__ == "__main__":
    sys.argv += []  # remaining args go to train_v3
    train_v3.main()
    # record the v5 options next to the run
    import json
    from pathlib import Path
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    for f in ("config.json", "run.json"):
        p = out / f
        if p.exists():
            d = json.loads(p.read_text()); d.update(v5_aug=AUG, v5_ema=EMA); p.write_text(json.dumps(d, indent=2))

"""Unattended v5 GPU plan (about 6.5-7 h on an RTX 4060). Run from inside crack_v3.

    python run_v5.py --data "{DATA}" --manifest "{MAN}"

What it does, in this order (finished pieces are skipped, so re-running the cell resumes):
  0. multi-scale test-time maps for your EXISTING ResNet-34 U-Net seeds (no training, ~10 min).
     Each photo is predicted at its own size and at 1.5x (4 mirrored views each) and the two maps are
     averaged. Upscaling makes thin cracks on CRKWH100 / CrackLS315 look as wide as DeepCrack ones.
     Saved as runs_v3/r34_ms_s<seed>/ (maps only, no model).
  1. for seed 42, then 43, then 44, train three arms and write their maps right after each run:
       r34_dg_s<seed>       ResNet-34 U-Net + domain-generalisation augmentation    (~35 min)
       r34_dg_ema_s<seed>   + weight EMA 0.999                                       (~35 min)
       r50_dg_ema_s<seed>   ResNet-50 encoder, same recipe                           (~55 min)
     plus their multi-scale twins (<arm>_ms_s<seed>).
Seed-major order means that if time runs out you still have every arm with fewer seeds.
A run is not started if it would end after --hours (default 7). A failure is logged and the next
run starts. Log: runs_v3/run_v5_log.txt. Nothing here opens test labels; maps are only predictions.
"""
import argparse, json, re, subprocess, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--manifest", required=True)
p.add_argument("--external", default="ext/index.json")
p.add_argument("--hours", type=float, default=7.0, help="time budget for the whole chain")
p.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
p.add_argument("--arms", nargs="*", default=["r34_dg", "r34_dg_ema", "r50_dg_ema"])
p.add_argument("--iters", type=int, default=4000)
p.add_argument("--smoke", action="store_true", help="CPU test: tiny runs, no ImageNet download")
a = p.parse_args()
T0 = time.time()
RUNS = Path("runs_v3"); RUNS.mkdir(exist_ok=True)
LOG = RUNS / "run_v5_log.txt"
EST_MIN = {"r34_dg": 35, "r34_dg_ema": 36, "r50_dg_ema": 58}
OPTS = {"r34_dg": ["--aug", "dg"],
        "r34_dg_ema": ["--aug", "dg", "--ema", "0.999"],
        "r50_dg_ema": ["--aug", "dg", "--ema", "0.999", "--encoder", "resnet50"]}
SCALES = (1.0, 1.5)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


_sets = None
def picture_sets():
    global _sets
    if _sets is None:
        from common import image_id, load_manifest, read_pair
        man = load_manifest(a.manifest)
        _sets = {s: [(image_id(r), read_pair(a.data, r)[0]) for r in man[s]]
                 for s in ("validation", "test")}
        if Path(a.external).exists():
            idx = json.loads(Path(a.external).read_text())
            for name in ("crkwh100", "crackls315"):
                rows = [r for r in idx["records"] if r["dataset"] == name and r["split"] == "test" and not r.get("excluded")]
                if rows:
                    _sets[f"fresh_{name}"] = [(f"{name}__{Path(r['image']).name}", read_pair(idx["root"], r)[0])
                                              for r in rows]
        log(f"map sets: {', '.join(f'{k} ({len(v)})' for k, v in _sets.items())}")
    return _sets


def scaled_maps(model, pics, dev, scale):
    """4-view maps at a given input scale, returned at the native size (float 0-1)."""
    import cv2, numpy as np
    from predict_v3 import predict_maps
    if scale == 1.0:
        return {k: v.astype(np.float32) / 255 for k, v in predict_maps(model, pics, dev, True).items()}
    out = {}
    for key, rgb in pics:
        h, w = rgb.shape[:2]
        big = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
        q = predict_maps(model, [(key, big)], dev, True)[key].astype(np.float32) / 255
        out[key] = cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA)
    return out


def maps(run_name):
    """probs_<set>_tta.npz in the run (1x, 4-view) and in <prefix>_ms_s<seed> (mean of 1x and 1.5x)."""
    import numpy as np, torch
    from models import load_run
    run = RUNS / run_name
    m = re.match(r"^(.+)_s(\d+)$", run_name)
    ms = RUNS / f"{m.group(1)}_ms_s{m.group(2)}"
    if not (run / "best_model.pt").exists():
        log(f"maps: {run_name} has no model, skipped"); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = None
        ms.mkdir(exist_ok=True)
        (ms / "SOURCE.txt").write_text(f"multi-scale ({SCALES}) 4-view maps of {run_name}; no model here\n")
        for tag, pics in picture_sets().items():
            f1, fm = run / f"probs_{tag}_tta.npz", ms / f"probs_{tag}_tta.npz"
            if f1.exists() and fm.exists():
                continue
            if model is None:
                model, _ = load_run(run, dev)
            per = {s: scaled_maps(model, pics, dev, s) for s in SCALES}
            u8 = lambda d: {k: np.round(np.clip(v, 0, 1) * 255).astype(np.uint8) for k, v in d.items()}
            if not f1.exists():
                np.savez_compressed(f1, **u8(per[1.0]))
            np.savez_compressed(fm, **u8({k: np.mean([per[s][k] for s in SCALES], 0) for k, _ in pics}))
        log(f"maps: {run_name} done (+ {ms.name})")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        log(f"maps: {run_name} FAILED: {e!r}")


def train(arm, seed):
    name = f"{arm}_s{seed}"
    out = RUNS / name
    if (out / "run.json").exists():
        log(f"{name} already trained"); return
    left = a.hours * 60 - (time.time() - T0) / 60
    if left < EST_MIN[arm] * 1.1 and not a.smoke:
        log(f"SKIP {name}: about {EST_MIN[arm]} min needed, {left:.0f} min left in the {a.hours} h budget"); return
    cmd = [sys.executable, "train_v5.py", *OPTS[arm], "--data", a.data, "--manifest", a.manifest,
           "--out", str(out), "--seed", str(seed), "--iters", str(a.iters)]
    if a.smoke:
        cmd += ["--no-imagenet", "--limit", "4", "--batch", "2", "--crop", "128", "--val-every", "2", "--warmup", "1"]
    log(f"START {name}")
    t = time.time(); r = subprocess.run(cmd)
    log(f"{'DONE' if r.returncode == 0 else 'FAILED (code %d)' % r.returncode} {name} in {(time.time() - t) / 60:.1f} min")


log(f"=== run_v5 start (budget {a.hours} h) ===")
try:
    for s in a.seeds:                                    # step 0: existing ResNet-34 seeds
        if (RUNS / f"r34_s{s}" / "best_model.pt").exists():
            maps(f"r34_s{s}")
        else:
            log(f"r34_s{s} not found, multi-scale maps for it skipped")
except Exception as e:
    log(f"step 0 FAILED: {e!r}")
for s in a.seeds:
    for arm in a.arms:
        try:
            train(arm, s)
            maps(f"{arm}_s{s}")
        except Exception as e:
            log(f"{arm}_s{s} FAILED: {e!r}")
log(f"=== run_v5 finished in {(time.time() - T0) / 3600:.2f} h. Next: score_v5.py ===")

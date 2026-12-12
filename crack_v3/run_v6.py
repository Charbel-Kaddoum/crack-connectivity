"""Unattended v6 GPU chain (about 4.5-5 h on an RTX 4060). Run from inside crack_v3.

    python run_v6.py --data "{DATA}" --manifest "{MAN}"

In this order (finished pieces are skipped, so re-running resumes):
  1. ENSEMBLES of models you already have (no training, a few minutes, CPU):
       ens_r34_s0         average of the 4-view maps of r34_s42/43/44
       ens_r34_dg_s0      average of r34_dg_s42/43/44
       blend_a025_s0 ...  alpha * ens_r34 + (1 - alpha) * ens_r34_dg, alpha = 0.25 / 0.50 / 0.75
                          (alpha = 1 and 0 are ens_r34 and ens_r34_dg themselves)
     Maps are averaged pixel by pixel BEFORE any threshold. Thresholds come later, from validation.
  2. TRAINING, seed-major (42, then 43, then 44), maps written right after each run:
       r34_hard_s<seed>      plain R34 + hard-example crop sampling (train_v6.py --sample hard)   ~37 min
       r34_srec025_s<seed>   plain R34 + Skeleton Recall at weight 0.25 (instead of 1.0)          ~36 min
  3. ENSEMBLES of the new arms: ens_r34_hard_s0, ens_r34_srec025_s0.

Maps are written for DeepCrack validation and test and the two transfer-development sets
(CRKWH100, CrackLS315, from ext/index.json). The SEALED sets (ext_sealed/) are never touched here.
A run is not started if it would end after --hours (default 7). Failures are logged and the chain
continues. Log: runs_v3/run_v6_log.txt
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--manifest", required=True)
p.add_argument("--external", default="ext/index.json")
p.add_argument("--hours", type=float, default=7.0)
p.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
p.add_argument("--arms", nargs="*", default=["r34_hard", "r34_srec025"])
p.add_argument("--iters", type=int, default=4000)
p.add_argument("--smoke", action="store_true", help="CPU test: tiny runs, no ImageNet download")
p.add_argument("--allow-cpu", action="store_true")
a = p.parse_args()
if a.smoke:
    a.iters = 4
T0 = time.time()
RUNS = Path("runs_v3"); RUNS.mkdir(exist_ok=True)
LOG = RUNS / "run_v6_log.txt"
EST_MIN = {"r34_hard": 37, "r34_srec025": 36}
OPTS = {"r34_hard": ["--sample", "hard"], "r34_srec025": ["--srec", "0.25"]}
ALPHAS = (0.25, 0.50, 0.75)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def npz(path):
    import numpy as np
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def tags_of(run):
    return {f.name[len("probs_"):-len("_tta.npz")] for f in (RUNS / run).glob("probs_*_tta.npz")}


def ensemble(name, members, weights=None):
    """Write runs_v3/<name>/probs_<tag>_tta.npz = weighted mean of the members' maps (uint8 0-255)."""
    import numpy as np
    members = [m for m in members if (RUNS / m / "probs_validation_tta.npz").exists()]
    if len(members) < 2 and weights is None:
        log(f"ensemble {name}: fewer than 2 finished members, skipped"); return False
    weights = weights or [1.0 / len(members)] * len(members)
    out = RUNS / name; out.mkdir(exist_ok=True)
    tags = set.intersection(*(tags_of(m) for m in members))
    for tag in sorted(tags):
        f = out / f"probs_{tag}_tta.npz"
        if f.exists():
            continue
        maps = [npz(RUNS / m / f"probs_{tag}_tta.npz") for m in members]
        avg = {k: np.round(sum(w * mp[k].astype(np.float32) for w, mp in zip(weights, maps))).clip(0, 255).astype(np.uint8)
               for k in maps[0]}
        np.savez_compressed(f, **avg)
    (out / "ENSEMBLE.json").write_text(json.dumps(dict(members=members, weights=weights, tags=sorted(tags),
                                                       rule="pixel-wise weighted mean of 4-view probability maps"), indent=1))
    log(f"ensemble {name}: {len(members)} members, sets {sorted(tags)}")
    return True


def ens_of(prefix):
    return ensemble(f"ens_{prefix}_s0", [f"{prefix}_s{s}" for s in a.seeds])


_sets = None
def picture_sets():
    global _sets
    if _sets is None:
        from common import image_id, load_manifest, read_pair
        man = load_manifest(a.manifest)
        _sets = {s: [(image_id(r), read_pair(a.data, r)[0]) for r in man[s]] for s in ("validation", "test")}
        if Path(a.external).exists():
            idx = json.loads(Path(a.external).read_text())
            for name in ("crkwh100", "crackls315"):
                rows = [r for r in idx["records"] if r["dataset"] == name and r["split"] == "test" and not r.get("excluded")]
                if rows:
                    _sets[f"fresh_{name}"] = [(f"{name}__{Path(r['image']).name}", read_pair(idx["root"], r)[0]) for r in rows]
        log(f"map sets: {', '.join(f'{k} ({len(v)})' for k, v in _sets.items())}")
    return _sets


def maps(run_name):
    import numpy as np, torch
    from models import load_run
    from predict_v3 import predict_maps
    run = RUNS / run_name
    if not (run / "best_model.pt").exists():
        log(f"maps: {run_name} has no model, skipped"); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = None
        for tag, pics in picture_sets().items():
            f = run / f"probs_{tag}_tta.npz"
            if f.exists():
                continue
            if model is None:
                model, _ = load_run(run, dev)
            np.savez_compressed(f, **predict_maps(model, pics, dev, True))
        log(f"maps: {run_name} done")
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
    cmd = [sys.executable, "train_v6.py", *OPTS[arm], "--data", a.data, "--manifest", a.manifest,
           "--out", str(out), "--seed", str(seed), "--iters", str(a.iters)]
    if a.smoke:
        cmd += ["--no-imagenet", "--limit", "4", "--batch", "2", "--crop", "128", "--val-every", "2", "--warmup", "1"]
    log(f"START {name}")
    t = time.time(); r = subprocess.run(cmd)
    log(f"{'DONE' if r.returncode == 0 else 'FAILED (code %d)' % r.returncode} {name} in {(time.time() - t) / 60:.1f} min")


log(f"=== run_v6 start (budget {a.hours} h) ===")
import torch as _t
log(f"python {sys.executable} | torch {_t.__version__} | CUDA available: {_t.cuda.is_available()}"
    + (f" | GPU: {_t.cuda.get_device_name(0)}" if _t.cuda.is_available() else ""))
if not _t.cuda.is_available() and not (a.smoke or a.allow_cpu):
    log("STOP: this Python has no CUDA build of PyTorch. Start run_v6.py from the notebook cell (it uses sys.executable).")
    sys.exit(2)

# 1. ensembles of existing models
try:
    ok_plain, ok_dg = ens_of("r34"), ens_of("r34_dg")
    if ok_plain and ok_dg:
        for al in ALPHAS:
            ensemble(f"blend_a{int(round(al * 100)):03d}_s0", ["ens_r34_s0", "ens_r34_dg_s0"], [al, 1 - al])
except Exception as e:
    log(f"step 1 (ensembles) FAILED: {e!r}")

# 2. training
for s in a.seeds:
    for arm in a.arms:
        try:
            train(arm, s)
            maps(f"{arm}_s{s}")
        except Exception as e:
            log(f"{arm}_s{s} FAILED: {e!r}")

# 3. ensembles of the new arms
for arm in a.arms:
    try:
        ens_of(arm)
    except Exception as e:
        log(f"ensemble of {arm} FAILED: {e!r}")
log(f"=== run_v6 finished in {(time.time() - T0) / 3600:.2f} h. Next: score_v6.py (CPU) ===")

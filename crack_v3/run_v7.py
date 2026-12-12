"""Unattended v7 GPU chain (the last training run, ~7-8 h on an RTX 4060). Run from inside crack_v3.

    python run_v7.py --data "{DATA}" --manifest "{MAN}"

Order (finished pieces are skipped, so re-running resumes; failures are logged and the chain goes on):
  1. NO TRAINING, minutes:
       r34_adabn_s42..44   plain R34 maps with BatchNorm statistics re-estimated on each set's own photos
       ens_r34_adabn_s0    their ensemble
       hyst_ens_r34_s0     ens_r34 read with hysteresis (high t, low t/2)
       mix_r34_srec025_s0  0.5 ens_r34 + 0.5 ens_r34_srec025 (analysis only: keeps SRec's repairs?)
  2. TRAINING, in priority order, each followed by its maps and AdaBN maps:
       r34dino_s42, cnxt_s42, r34dino_s43, cnxt_s43, r34dino_s44, cnxt_s44,   (the two new networks)
       r34b_s45, r34b_s46                                                    (extra plain-R34 seeds, if time)
     A run is not started if it would end after --hours (default 9.0) using the minutes measured by
     preflight_v7.py (runs_v3/preflight_v7.json), else conservative guesses.
  3. ENSEMBLES: ens_r34dino, ens_cnxt, ens_r34x5 (r34 s42-44 + r34b s45-46), ens_mix (R34 x3, R34+DINO x3,
     ConvNeXt x3, each architecture 1/3 of the weight), ens_mix_adabn, hyst_ens_mix.

Maps: DeepCrack validation + test and the two transfer-dev sets (ext/index.json). The sealed sets
(ext_sealed_v7/) are never read here. Log: runs_v3/run_v7_log.txt
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

import models_v7  # noqa: F401  (new architectures for load_run)
import post_v7 as P

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--manifest", required=True)
p.add_argument("--external", default="ext/index.json")
p.add_argument("--hours", type=float, default=9.0)
p.add_argument("--iters", type=int, default=4000)
p.add_argument("--only", nargs="*", help="only these training runs, e.g. r34dino_s42")
p.add_argument("--smoke", action="store_true", help="CPU test: tiny runs, no downloads")
p.add_argument("--allow-cpu", action="store_true")
a = p.parse_args()
if a.smoke:
    a.iters = 4
T0 = time.time()
RUNS = P.RUNS; RUNS.mkdir(exist_ok=True)
LOG = RUNS / "run_v7_log.txt"
QUEUE = [("r34dino", 42), ("cnxt", 42), ("r34dino", 43), ("cnxt", 43), ("r34dino", 44), ("cnxt", 44),
         ("r34b", 45), ("r34b", 46)]
ARCH = {"r34dino": "r34dino", "cnxt": "cnxt", "r34b": "r34"}
EST_MIN = {"r34dino": 55, "cnxt": 45, "r34b": 37}          # replaced by preflight measurements if present


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


pf = RUNS / "preflight_v7.json"
if pf.exists() and not a.smoke:
    d = json.loads(pf.read_text())
    for k, arch in ARCH.items():
        if arch in d.get("est_minutes", {}):
            EST_MIN[k] = d["est_minutes"][arch]
    log(f"run estimates from preflight: {EST_MIN}")

_sets = None
def picture_sets():
    global _sets
    if _sets is None:
        from common import image_id, load_manifest, read_pair
        man = load_manifest(a.manifest)
        _sets = {s: [(image_id(r), read_pair(a.data, r)[0]) for r in man[s][: (4 if a.smoke else None)]]
                 for s in ("validation", "test")}
        if Path(a.external).exists():
            idx = json.loads(Path(a.external).read_text())
            for name in ("crkwh100", "crackls315"):
                rows = [r for r in idx["records"] if r["dataset"] == name and r["split"] == "test" and not r.get("excluded")]
                if rows:
                    _sets[f"fresh_{name}"] = [(f"{name}__{Path(r['image']).name}", read_pair(idx["root"], r)[0]) for r in rows]
        log(f"map sets: {', '.join(f'{k} ({len(v)})' for k, v in _sets.items())}")
    return _sets


def maps(run_name, adabn=False):
    """probs_<set>_tta.npz for a trained run, or (adabn=True) for <prefix>_adabn_s<seed>."""
    import numpy as np, torch
    from models import load_run
    src = RUNS / run_name
    if not (src / "best_model.pt").exists():
        log(f"maps: {run_name} has no model, skipped"); return
    pre, seed = run_name.rsplit("_s", 1)
    out = RUNS / (f"{pre}_adabn_s{seed}" if adabn else run_name)
    out.mkdir(exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = None
        for tag, pics in picture_sets().items():
            f = out / f"probs_{tag}_tta.npz"
            if f.exists():
                continue
            if model is None:
                model, _ = load_run(src, dev)
            np.savez_compressed(f, **P.predict_tag(model, pics, dev, adabn))
        if adabn:
            (out / "ADABN.json").write_text(json.dumps(dict(source=run_name, rule="BatchNorm running stats "
                                            "re-estimated on each set's own unlabelled photos (AdaBN)"), indent=1))
        log(f"maps{' (AdaBN)' if adabn else ''}: {out.name} done")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        log(f"maps{' (AdaBN)' if adabn else ''}: {run_name} FAILED: {e!r}")


def train(arm, seed):
    name = f"{arm}_s{seed}"
    out = RUNS / name
    if (out / "run.json").exists():
        log(f"{name} already trained"); return True
    left = a.hours * 60 - (time.time() - T0) / 60
    need = EST_MIN[arm] * 1.1 + 4
    if left < need and not a.smoke:
        log(f"SKIP {name}: about {need:.0f} min needed (training + maps), {left:.0f} min left in the {a.hours} h budget")
        return False
    cmd = [sys.executable, "-u", "train_v7.py", "--arch", ARCH[arm], "--data", a.data, "--manifest", a.manifest,
           "--out", str(out), "--seed", str(seed), "--iters", str(a.iters)]
    if a.smoke:
        cmd += ["--no-imagenet", "--limit", "4", "--batch", "2", "--crop", "128", "--val-every", "2", "--warmup", "1"]
    log(f"START {name} (estimate {EST_MIN[arm]:.0f} min)")
    t = time.time(); r = subprocess.run(cmd)
    log(f"{'DONE' if r.returncode == 0 else 'FAILED (code %d)' % r.returncode} {name} in {(time.time() - t) / 60:.1f} min")
    return r.returncode == 0


def step(desc, fn, *args):
    try:
        fn(*args)
    except Exception as e:
        log(f"{desc} FAILED: {e!r}")


log(f"=== run_v7 start (budget {a.hours} h) ===")
import torch as _t
log(f"python {sys.executable} | torch {_t.__version__} | CUDA available: {_t.cuda.is_available()}"
    + (f" | GPU: {_t.cuda.get_device_name(0)}" if _t.cuda.is_available() else ""))
if not _t.cuda.is_available() and not (a.smoke or a.allow_cpu):
    log("STOP: this Python has no CUDA build of PyTorch. Start run_v7.py from the notebook cell (it uses sys.executable).")
    sys.exit(2)

# 1. no training
if not a.only:
    for s in (42, 43, 44):
        step(f"AdaBN maps r34_s{s}", maps, f"r34_s{s}", True)
    step("ensemble ens_r34", P.ensemble, "ens_r34_s0", [["r34_s42", "r34_s43", "r34_s44"]], log)
    step("ensemble ens_r34_adabn", P.ensemble, "ens_r34_adabn_s0", [["r34_adabn_s42", "r34_adabn_s43", "r34_adabn_s44"]], log)
    step("hysteresis ens_r34", P.hysteresis_run, "hyst_ens_r34_s0", "ens_r34_s0", log)
    step("mix r34/srec", P.ensemble, "mix_r34_srec025_s0", [["ens_r34_s0"], ["ens_r34_srec025_s0"]], log)

# 2. training
for arm, seed in QUEUE:
    name = f"{arm}_s{seed}"
    if a.only and name not in a.only:
        continue
    try:
        if train(arm, seed):
            maps(name)
            maps(name, adabn=True)
    except Exception as e:
        log(f"{name} FAILED: {e!r}")

# 3. ensembles
G_R34 = ["r34_s42", "r34_s43", "r34_s44"]
G_DINO = ["r34dino_s42", "r34dino_s43", "r34dino_s44"]
G_CNXT = ["cnxt_s42", "cnxt_s43", "cnxt_s44"]
step("ens_r34dino", P.ensemble, "ens_r34dino_s0", [G_DINO], log)
step("ens_cnxt", P.ensemble, "ens_cnxt_s0", [G_CNXT], log)
step("ens_r34x5", P.ensemble, "ens_r34x5_s0", [G_R34 + ["r34b_s45", "r34b_s46"]], log)
step("ens_mix", P.ensemble, "ens_mix_s0", [G_R34, G_DINO, G_CNXT], log)
step("ens_mix_adabn", P.ensemble, "ens_mix_adabn_s0",
     [[g.replace("_s", "_adabn_s") for g in G] for G in (G_R34, G_DINO, G_CNXT)], log)
if (RUNS / "ens_mix_s0" / "ENSEMBLE.json").exists():
    step("hysteresis ens_mix", P.hysteresis_run, "hyst_ens_mix_s0", "ens_mix_s0", log)
log(f"=== run_v7 finished in {(time.time() - T0) / 3600:.2f} h. Next: score_v7.py (CPU) ===")

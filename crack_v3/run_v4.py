"""Unattended GPU plan for the final submission. Run from inside crack_v3.

    python run_v4.py --data "{DATA}" --manifest "{MAN}" --step all

--step all runs, in this order, with a failure in one run NOT stopping the others:
  1. seeds   Skeleton Recall and SR + affinity, seeds 43 and 44 (4 runs, ~2 h)
  2. thin    thin centre-line target + Skeleton Recall, seeds 42-44 (3 runs, ~1.5 h)
  3. cfdpre  pretrain on the thin CFD train split only, then fine-tune seeds 42-44 (~2-2.5 h)
  4. maps    probability maps (1-view and 4-view) for every new run on DeepCrack validation and test
             and on the fresh sets found in ext/index.json (~10 min)
Only step 3's fine-tunes depend on step 3's pretraining; nothing depends on steps 1-2.
Finished runs are skipped, so re-running the same cell resumes where it stopped.
Everything is logged to runs_v3/run_v4_log.txt.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--manifest", required=True)
p.add_argument("--external", default="ext/index.json")
p.add_argument("--step", required=True, choices=("seeds", "thin", "cfdpre", "maps", "all"))
a = p.parse_args()
LOG = Path("runs_v3/run_v4_log.txt"); LOG.parent.mkdir(exist_ok=True)
def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f: f.write(line + "\n")

base = [sys.executable, "train_v3.py", "--data", a.data, "--manifest", a.manifest]
PLAN = {
    "seeds": [base + ["--out", f"runs_v3/r34_srec_s{s}", "--srec", "1.0", "--seed", str(s)] for s in (43, 44)]
           + [base + ["--out", f"runs_v3/r34_srec_aff_s{s}", "--srec", "1.0", "--aff", "0.5", "--seed", str(s)] for s in (43, 44)],
    "thin": [[sys.executable, "train_v4.py", "--target", "tube", "--data", a.data, "--manifest", a.manifest,
              "--out", f"runs_v3/r34_thin_srec_s{s}", "--srec", "1.0", "--seed", str(s)] for s in (42, 43, 44)],
    "cfdpre": [base + ["--external", a.external, "--external-datasets", "cfd", "--out", "runs_v3/pretrain_cfd",
                       "--iters", "3000", "--seed", "42", "--warmup", "150"]]
            + [base + ["--init", "runs_v3/pretrain_cfd/last_model.pt", "--out", f"runs_v3/extcfd_r34_s{s}",
                       "--seed", str(s), "--lr", "2e-4", "--warmup", "100"] for s in (42, 43, 44)],
}
NEW_RUNS = ["r34_srec_s43", "r34_srec_s44", "r34_srec_aff_s43", "r34_srec_aff_s44",
            "r34_thin_srec_s42", "r34_thin_srec_s43", "r34_thin_srec_s44",
            "extcfd_r34_s42", "extcfd_r34_s43", "extcfd_r34_s44"]

def train(step):
    for c in PLAN[step]:
        out = c[c.index("--out") + 1]
        if "--init" in c and not Path(c[c.index("--init") + 1]).exists():
            log(f"SKIP {out}: pretraining weights missing (pretraining failed?)"); continue
        log(f"START {out}")
        t = time.time(); r = subprocess.run(c)
        log(f"{'DONE' if r.returncode == 0 else 'FAILED (code %d)' % r.returncode} {out} in {(time.time()-t)/60:.1f} min")

def maps():
    import numpy as np, torch
    from common import image_id, load_manifest, read_pair
    from models import load_run
    from predict_v3 import predict_maps
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = load_manifest(a.manifest)
    sets = {s: [(image_id(r), read_pair(a.data, r)[0]) for r in man[s]] for s in ("validation", "test")}
    if Path(a.external).exists():
        idx = json.loads(Path(a.external).read_text())
        for name in ("crkwh100", "crackls315"):
            rows = [r for r in idx["records"] if r["dataset"] == name and r["split"] == "test" and not r.get("excluded")]
            if rows:
                sets[f"fresh_{name}"] = [(f"{name}__{Path(r['image']).name}", read_pair(idx["root"], r)[0]) for r in rows]
    for name in NEW_RUNS:
        run = Path("runs_v3") / name
        if not (run / "best_model.pt").exists():
            log(f"maps: {name} has no model, skipped"); continue
        try:
            model, _ = load_run(run, dev)
            for tag, pics in sets.items():
                for tta in (False, True):
                    f = run / f"probs_{tag}{'_tta' if tta else ''}.npz"
                    if not f.exists():
                        np.savez_compressed(f, **predict_maps(model, pics, dev, tta))
            log(f"maps: {name} done ({', '.join(sets)})")
        except Exception as e:
            log(f"maps: {name} FAILED: {e}")

steps = ["seeds", "thin", "cfdpre", "maps"] if a.step == "all" else [a.step]
for s in steps:
    log(f"=== step {s} ===")
    try:
        maps() if s == "maps" else train(s)
    except Exception as e:
        log(f"step {s} FAILED: {e}")
log("=== all requested steps finished ===")

"""Pick the v7 candidate by the rule below (written BEFORE v7 ran) and freeze everything the sealed test
needs. Run from inside crack_v3 after score_v7.py (CPU, ~3 min).

    python select_v7.py --data D --manifest M

Rule (also in README_v7.md):
  1. Pool: ens_r34 (the v6 pick, the incumbent) and the v7 candidates r34dino, cnxt, ens_r34dino,
     ens_cnxt, ens_r34x5, ens_mix, ens_r34_adabn, ens_mix_adabn, hyst_ens_r34, hyst_ens_mix.
  2. Guards: DeepCrack VALIDATION Dice and DeepCrack TEST Dice each no more than 1.0 point below plain R34's.
  3. Score = mean tol-F1 over the two transfer-development sets (CRKWH100, CrackLS315); seed arms use the
     seed mean.
  4. The best-scoring v7 candidate replaces ens_r34 only if it beats ens_r34 by at least 0.5 points
     (a margin against picking noise among 10 candidates). Otherwise ens_r34 stays the pick.
  5. --candidate NAME --reason "..." overrides; the override is recorded.

frozen_final_v7.json lists: plain R34 (r34_s42-44, v3 primary), ens_r34 (v6 pick) and the v7 pick (if it
is not ens_r34), each with its validation threshold, a recipe that rebuilds its maps from checkpoints
(ensemble weights, AdaBN, hysteresis), the SHA-256 of every checkpoint, and the SHA-256 of
ext_sealed_v7/index.json. It refuses to overwrite an existing frozen_final_v7.json.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path

import numpy as np

import models_v7  # noqa: F401
import post_v7 as P
from common import image_metrics, load_manifest
from evaluation import load_refs, make_mask

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", type=Path, required=True); ap.add_argument("--manifest", type=Path, required=True)
ap.add_argument("--results", type=Path, default=Path("results_v7"))
ap.add_argument("--runs", type=Path, default=Path("runs_v3"))
ap.add_argument("--sealed", type=Path, default=Path("ext_sealed_v7/index.json"))
ap.add_argument("--out", type=Path, default=Path("frozen_final_v7.json"))
ap.add_argument("--candidate"); ap.add_argument("--reason", default="")
ap.add_argument("--margin", type=float, default=0.5)
a = ap.parse_args()

POOL = ["r34dino", "cnxt", "ens_r34dino", "ens_cnxt", "ens_r34x5", "ens_mix", "ens_r34_adabn", "ens_mix_adabn",
        "hyst_ens_r34", "hyst_ens_mix"]
INCUMBENT = "ens_r34"

if a.out.exists():
    raise SystemExit(f"{a.out} already exists. The final choice is frozen; delete it only if the sealed set was NOT scored.")
if not a.sealed.exists():
    raise SystemExit(f"{a.sealed} not found. Seal the new test set first (prepare_sealed_v7.py) so its hash can be frozen.")

frozen = json.loads((a.results / "frozen_v7.json").read_text(encoding="utf-8"))
by_prefix = {m["runs"][0].rsplit("_s", 1)[0]: m for m in frozen["methods"] if m["family"] == "v3"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


man = load_manifest(a.manifest)
vrefs = load_refs(a.data, man["validation"])
val = {}
for pre, m in by_prefix.items():
    ds = []
    for n in m["runs"]:
        with np.load(a.runs / n / "probs_validation_tta.npz") as z:
            ds.append(np.mean([image_metrics(make_mask(z[k], m["threshold"]), r, rs)["dice"] for k, (_, r, rs) in vrefs.items()]))
    val[pre] = 100 * float(np.mean(ds))

name2pre = {m["name"]: pre for pre, m in by_prefix.items()}
dc = {}
for r in csv.DictReader((a.results / "summary_deepcrack.csv").open(encoding="utf-8")):
    if r["method"] in name2pre:
        dc.setdefault(name2pre[r["method"]], []).append(100 * float(r["dice"]))
dc = {k: float(np.mean(v)) for k, v in dc.items()}
rows = list(csv.DictReader((a.results / "summary_fresh.csv").open(encoding="utf-8")))
dev = {}
for pre in by_prefix:
    per = []
    for fs in ("crkwh100", "crackls315"):
        v = [float(r["tolf1"]) for r in rows if r["dataset"] == fs and name2pre.get(r["method"]) == pre]
        if v:
            per.append(100 * np.mean(v))
    if len(per) == 2:
        dev[pre] = float(np.mean(per))

floor_val, floor_dc = val["r34"] - 1.0, dc["r34"] - 1.0
table = []
for p in by_prefix:
    table.append(dict(method=p, val_dice=round(val[p], 2), test_dice=round(dc.get(p, float("nan")), 2),
                      dev_tolf1=round(dev.get(p, float("nan")), 2), in_pool=p in POOL or p == INCUMBENT,
                      passes_guards=bool(val[p] >= floor_val and dc.get(p, -1) >= floor_dc)))
print(f"{'method':18s} {'val Dice':>9s} {'test Dice':>10s} {'dev tol-F1':>11s}  pool   guards")
for t in table:
    print(f"{t['method']:18s} {t['val_dice']:9.2f} {t['test_dice']:10.2f} {t['dev_tolf1']:11.2f}  "
          f"{str(t['in_pool']):6s} {t['passes_guards']}")

ok = [p for p in POOL if p in dev and p in dc and val[p] >= floor_val and dc[p] >= floor_dc]
best = max(ok, key=lambda p: dev[p]) if ok else None
inc = dev.get(INCUMBENT)
if best is not None and inc is not None and dev[best] >= inc + a.margin:
    chosen, how = best, f"rule: {best} {dev[best]:.2f} >= ens_r34 {inc:.2f} + {a.margin}"
else:
    chosen = INCUMBENT
    how = (f"rule: best v7 candidate {best} ({dev[best]:.2f}) did not beat ens_r34 ({inc:.2f}) by {a.margin}"
           if best else "rule: no v7 candidate passed the guards") + "; ens_r34 kept"
if a.candidate:
    if a.candidate not in by_prefix:
        raise SystemExit(f"--candidate {a.candidate} has no frozen threshold in frozen_v7.json")
    if not a.reason:
        raise SystemExit("--candidate needs --reason \"...\" (it is recorded).")
    chosen, how = a.candidate, f"manual override: {a.reason}"
print(f"v7 pick: {chosen} ({how})")

models = []
picks = [("ResNet-34 U-Net (v3 primary)", "r34"), ("Ensemble R34 (v6 pick)", INCUMBENT)]
if chosen not in ("r34", INCUMBENT):
    picks.append(("v7 pick", chosen))
for label, pre in picks:
    m = by_prefix[pre]
    if len(m["runs"]) == 1 and m["runs"][0].endswith("_s0"):
        variants = {"ens": P.recipe(m["runs"][0], a.runs)}
    else:
        variants = {n.rsplit("_s", 1)[1]: P.recipe(n, a.runs) for n in m["runs"]}
    ck = sorted({r for v in variants.values() for (r, _) in P.recipe_models(v)})
    models.append(dict(label=label, prefix=pre, threshold=m["threshold"], val_fp_rate=m["val_fp_rate"],
                       val_dice=round(val[pre], 3), test_dice=round(dc.get(pre, float("nan")), 3),
                       dev_tolf1=round(dev.get(pre, float("nan")), 3), variants=variants,
                       checkpoints={r: sha(a.runs / r / "best_model.pt") for r in ck}))

out = dict(frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), selection=how, selection_table=table,
           sealed_index=str(a.sealed), sealed_index_sha256=sha(a.sealed), models=models,
           protocol=dict(views="4-view (none, h, v, hv) at the sealed images' stored size",
                         threshold="each model's DeepCrack-validation threshold at the v2 Baseline FP rate (zero-shot)",
                         adabn="AdaBN models re-estimate BatchNorm statistics on the sealed photos of each dataset (no labels)",
                         metrics=["tol-F1 (2 px)", "skeleton tol-F1", "clDice", "strict Dice", "AP"],
                         primary="tol-F1 (2 px), mean over images",
                         subsets="LSU iPhone also reported separately for 3 ft and 5 ft capture heights",
                         seeds="seed models: each seed scored, mean ± sd; ensembles: one map",
                         paired="per-image tol-F1, each model minus plain R34 (and v7 pick minus ens_r34), 95% group bootstrap",
                         once="score_sealed_v7.py runs once; every number is reported"))
a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"frozen: {a.out}. Next (once): score_sealed_v7.py")

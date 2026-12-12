"""Pick the v6 candidate by a rule written down BEFORE v6 ran, and freeze everything the sealed test needs.
Run from inside crack_v3 after score_v6.py (CPU, ~2 min).

    python select_final.py --data D --manifest M

Rule (also in README_v6.md):
  1. Blend weight alpha is chosen on DeepCrack VALIDATION only: among ens_r34 (alpha 1), blend_a075,
     blend_a050, blend_a025 and ens_r34_dg (alpha 0), the one with the highest validation Dice at its
     own frozen threshold. Only that blend is a candidate.
  2. Candidates: r34_hard, r34_srec025, ens_r34, the chosen blend, ens_r34_hard, ens_r34_srec025.
  3. Guard: validation Dice may not be more than 1.0 point below the plain R34's.
  4. Among those passing, the candidate is the one with the highest mean tol-F1 over the two
     transfer-development sets (CRKWH100, CrackLS315). These sets are openly used for development now.
  5. --candidate NAME --reason "..." overrides the rule; the override and reason are recorded.

frozen_final.json then lists exactly three models for the sealed test:
  plain R34 (r34_s42-44, the v3 primary), R34 + DG (r34_dg_s42-44, best DeepCrack model) and the
  v6 candidate, each with its validation threshold and the SHA-256 of every checkpoint it uses,
  plus the SHA-256 of ext_sealed/index.json. It refuses to overwrite an existing frozen_final.json.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path

import numpy as np

from common import load_manifest
from evaluation import load_refs, make_mask
from common import image_metrics

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", type=Path, required=True); ap.add_argument("--manifest", type=Path, required=True)
ap.add_argument("--results", type=Path, default=Path("results_v6"))
ap.add_argument("--runs", type=Path, default=Path("runs_v3"))
ap.add_argument("--sealed", type=Path, default=Path("ext_sealed/index.json"))
ap.add_argument("--out", type=Path, default=Path("frozen_final.json"))
ap.add_argument("--candidate", help="manual override: run prefix, e.g. ens_r34")
ap.add_argument("--reason", default="")
a = ap.parse_args()

if a.out.exists():
    raise SystemExit(f"{a.out} already exists. The final choice is frozen; delete it only if you have not scored the sealed sets.")
if not a.sealed.exists():
    raise SystemExit(f"{a.sealed} not found. Prepare the sealed sets first (prepare_sealed.py) so their hash can be frozen.")

frozen = json.loads((a.results / "frozen_v6.json").read_text(encoding="utf-8"))
by_prefix = {}
for m in frozen["methods"]:
    if m["family"] == "v3":
        by_prefix[m["runs"][0].rsplit("_s", 1)[0]] = m


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def flatten(run, w=1.0):
    """{training run: weight} for a run or a (nested) ensemble."""
    e = a.runs / run / "ENSEMBLE.json"
    if not e.exists():
        return {run: w}
    d = json.loads(e.read_text())
    out = {}
    for mem, wm in zip(d["members"], d["weights"]):
        for k, v in flatten(mem, w * wm).items():
            out[k] = out.get(k, 0) + v
    return out


# validation Dice at each method's frozen threshold (mean over its runs)
man = load_manifest(a.manifest)
vrefs = load_refs(a.data, man["validation"])
val = {}
for pre, m in by_prefix.items():
    ds = []
    for n in m["runs"]:
        with np.load(a.runs / n / "probs_validation_tta.npz") as z:
            ds.append(np.mean([image_metrics(make_mask(z[k], m["threshold"]), r, rs)["dice"] for k, (_, r, rs) in vrefs.items()]))
    val[pre] = 100 * float(np.mean(ds))

# transfer-dev tol-F1 (mean over seeds, then over the two sets)
rows = list(csv.DictReader((a.results / "summary_fresh.csv").open(encoding="utf-8")))
name2pre = {m["name"]: pre for pre, m in by_prefix.items()}
dev = {}
for pre in by_prefix:
    per = []
    for fs in ("crkwh100", "crackls315"):
        v = [float(r["tolf1"]) for r in rows if r["dataset"] == fs and name2pre.get(r["method"]) == pre]
        if v:
            per.append(100 * np.mean(v))
    if len(per) == 2:
        dev[pre] = float(np.mean(per))

alpha_pool = [p for p in ("ens_r34", "blend_a075", "blend_a050", "blend_a025", "ens_r34_dg") if p in val]
best_blend = max(alpha_pool, key=lambda p: val[p]) if alpha_pool else None
cands = [p for p in ("r34_hard", "r34_srec025", "ens_r34", best_blend, "ens_r34_hard", "ens_r34_srec025")
         if p and p in val and p in dev]
cands = list(dict.fromkeys(cands))
floor = val["r34"] - 1.0
table = [dict(method=p, val_dice=round(val[p], 2), dev_tolf1=round(dev.get(p, float("nan")), 2),
              candidate=p in cands, passes_guard=val[p] >= floor) for p in by_prefix]
print(f"{'method':22s} {'val Dice':>9s} {'dev tol-F1':>11s}  candidate  guard")
for t in table:
    print(f"{t['method']:22s} {t['val_dice']:9.2f} {t['dev_tolf1']:11.2f}  {str(t['candidate']):9s}  {t['passes_guard']}")
print(f"blend chosen on validation: {best_blend}")
ok = [p for p in cands if val[p] >= floor]
chosen = max(ok, key=lambda p: dev[p]) if ok else None
how = "rule"
if a.candidate:
    if a.candidate not in by_prefix:
        raise SystemExit(f"--candidate {a.candidate} has no frozen threshold in frozen_v6.json")
    if not a.reason:
        raise SystemExit("--candidate needs --reason \"...\" (it is recorded).")
    chosen, how = a.candidate, f"manual override: {a.reason}"
if chosen is None:
    raise SystemExit("No candidate passed the rule; use --candidate NAME --reason \"...\".")
print(f"v6 candidate: {chosen} ({how})")

models = []
for label, pre in (("ResNet-34 U-Net (v3 primary)", "r34"), ("R34 + DG augmentation", "r34_dg"), ("v6 candidate", chosen)):
    m = by_prefix[pre]
    is_ens = (a.runs / m["runs"][0] / "ENSEMBLE.json").exists()
    entry = dict(label=label, prefix=pre, threshold=m["threshold"], val_fp_rate=m["val_fp_rate"],
                 val_dice=round(val[pre], 3), dev_tolf1=round(dev.get(pre, float("nan")), 3))
    if is_ens:
        w = flatten(m["runs"][0])
        entry.update(kind="ensemble", members={r: round(x, 6) for r, x in sorted(w.items())},
                     checkpoints={r: sha(a.runs / r / "best_model.pt") for r in w})
    else:
        entry.update(kind="seeds", runs=m["runs"], checkpoints={r: sha(a.runs / r / "best_model.pt") for r in m["runs"]})
    models.append(entry)
if chosen in ("r34", "r34_dg"):
    models = models[:2]

out = dict(frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), selection=how, selection_table=table,
           sealed_index=str(a.sealed), sealed_index_sha256=sha(a.sealed), models=models,
           protocol=dict(views="4-view (none, h, v, hv) at the sealed images' stored size",
                         threshold="each model's DeepCrack-validation threshold at the v2 Baseline FP rate (zero-shot)",
                         metrics=["tol-F1 (2 px)", "skeleton tol-F1", "clDice", "strict Dice", "AP"],
                         primary="tol-F1 (2 px), mean over images",
                         stone331="pixels outside the stone-area mask are ignored",
                         seeds="seed models: each seed scored, mean ± sd; ensembles: one map",
                         paired="per-image tol-F1, each model minus plain R34, 95% bootstrap over images",
                         once="score_sealed.py runs once; every number is reported"))
a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"frozen: {a.out}. Next (once): score_sealed.py")

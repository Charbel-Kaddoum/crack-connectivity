"""Score the v7 SEALED test set(s) ONCE with the models frozen in frozen_final_v7.json (GPU ~20-40 min).
Run from inside crack_v3:

    python score_sealed_v7.py

  1. Refuses to run if frozen_final_v7.json is missing, if ext_sealed_v7/index.json or any checkpoint differs
     from its frozen hash, or if results_sealed_v7/SCORED.json exists (it already ran).
  2. Predicts 4-view maps of every frozen checkpoint on every sealed image (AdaBN models re-estimate
     BatchNorm statistics on that dataset's photos first), then rebuilds each frozen model's map from its
     recipe (ensemble weights, hysteresis) exactly as on the dev sets. Maps stay in results_sealed_v7/maps/.
  3. Thresholds = the frozen DeepCrack-validation thresholds. Seed models: mean ± sd over seeds; ensembles: one map.
  4. Writes table_sealed.md, summary_sealed.csv, paired_sealed.csv, SCORED.json. Report every number.
     LSU iPhone is also broken down by capture height (3 ft / 5 ft).

A second run is refused. --rerun-after-bug "what the bug was" exists only for genuine bugs; it is logged.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--frozen", type=Path, default=Path("frozen_final_v7.json"))
ap.add_argument("--runs", type=Path, default=Path("runs_v3"))
ap.add_argument("--out", type=Path, default=Path("results_sealed_v7"))
ap.add_argument("--rerun-after-bug", default="")
ap.add_argument("--allow-cpu", action="store_true")
a = ap.parse_args()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if not a.frozen.exists():
    raise SystemExit("frozen_final_v7.json not found. Run select_v7.py first; the sealed set is scored only after the choice is frozen.")
F = json.loads(a.frozen.read_text(encoding="utf-8"))
done = a.out / "SCORED.json"
history = []
if done.exists():
    if not a.rerun_after_bug:
        raise SystemExit(f"{done} exists: the sealed set was already scored. Report those numbers.")
    history = json.loads(done.read_text(encoding="utf-8")).get("history", [])
if sha(F["sealed_index"]) != F["sealed_index_sha256"]:
    raise SystemExit("ext_sealed_v7/index.json changed after freezing. Stop and check what changed.")
for m in F["models"]:
    for r, h in m["checkpoints"].items():
        if sha(a.runs / r / "best_model.pt") != h:
            raise SystemExit(f"checkpoint {r} differs from the frozen hash. Stop and check.")
print("guards passed: frozen choice, sealed index and all checkpoints match.", flush=True)

import torch
import models_v7  # noqa: F401
import post_v7 as P
from models import load_run
from score_v4 import tol_prf
from common import image_metrics, skeleton
from evaluate_v3_test import group_bootstrap
from evaluation import write_csv

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type != "cuda" and not a.allow_cpu:
    raise SystemExit("No CUDA in this Python. Start it from the notebook cell (it uses sys.executable).")
a.out.mkdir(exist_ok=True); (a.out / "maps").mkdir(exist_ok=True)
t0 = time.time()

idx = json.loads(Path(F["sealed_index"]).read_text())
sets = {}
for r in idx["records"]:
    if not r.get("excluded"):
        sets.setdefault(r["dataset"], []).append(r)
print("sealed sets:", {k: len(v) for k, v in sets.items()}, flush=True)


def load(r):
    rgb = np.array(Image.open(r["image"]).convert("RGB"))
    ref = np.array(Image.open(r["mask"]).convert("L")) > 127
    return rgb, ref


needed = sorted({rk for m in F["models"] for v in m["variants"].values() for rk in P.recipe_models(v)})


def ap_score(probs, refs):
    hp, hn = np.zeros(256), np.zeros(256)
    for k, ref in refs.items():
        q = probs[k]; hp += np.bincount(q[ref], minlength=256); hn += np.bincount(q[~ref], minlength=256)
    tp, fp = np.cumsum(hp[::-1]), np.cumsum(hn[::-1])
    prec, rec = tp / np.maximum(tp + fp, 1), tp / max(hp.sum(), 1)
    return float(np.sum(np.diff(np.concatenate(([0], rec))) * prec))


def score_map(Pm, thr, refs):
    per = {}
    for k, ref in refs.items():
        pm = Pm[k].astype(np.float32) / 255 >= thr - 1e-9
        im = image_metrics(pm, ref, skeleton(ref))
        pr, rc, f1 = tol_prf(pm, ref)
        per[k] = dict(tolf1=f1, tolp=pr, tolr=rc, skel_tolf1=tol_prf(skeletonize(pm), ref)[2],
                      cldice=im["cldice"], dice=im["dice"])
    return per


cols = [("tolf1", "tol-F1 (2 px)"), ("tolp", "tol-P"), ("tolr", "tol-R"), ("skel_tolf1", "skeleton tol-F1"),
        ("cldice", "clDice"), ("dice", "strict Dice"), ("ap", "AP")]
rows, pairs, lines = [], [], []
for ds, recs in sets.items():
    keys = [Path(r["image"]).name for r in recs]
    refs, pics = {}, []
    for r, k in zip(recs, keys):
        rgb, refs[k] = load(r); pics.append((k, rgb))
    model_maps = {}
    for run, adabn in needed:
        f = a.out / "maps" / f"{run}{'__adabn' if adabn else ''}__{ds}.npz"
        if not f.exists():
            model, _ = load_run(a.runs / run, dev)
            np.savez_compressed(f, **P.predict_tag(model, pics, dev, adabn))
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        model_maps[(run, adabn)] = P.npz(f)
        print(f"maps: {run}{' (AdaBN)' if adabn else ''} on {ds}", flush=True)
    heights = {k: r.get("height", "unknown") for r, k in zip(recs, keys)}
    groups = [str(r.get("group", r["image"])) for r in recs]
    subsets = [("all", keys)] + [(h, [k for k in keys if heights[k] == h]) for h in sorted(set(heights.values()))
                                 if h != "unknown" and len(set(heights.values())) > 1]
    per_model = {}
    for m in F["models"]:
        per_var = {}
        for v, rec in m["variants"].items():
            Pm = P.evaluate_recipe(rec, model_maps)
            per_var[v] = (Pm, score_map(Pm, m["threshold"], refs))
        per_model[m["label"]] = per_var
    for sub, ks in subsets:
        if not ks:
            continue
        lines += [f"\n**{ds} — {sub}** ({len(ks)} images, sealed, scored once)\n",
                  "| Model | Seeds | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
        for m in F["models"]:
            srows = []
            for v, (Pm, per) in per_model[m["label"]].items():
                row = dict(dataset=ds, subset=sub, model=m["label"], prefix=m["prefix"], variant=v,
                           **{x: float(np.mean([per[k][x] for k in ks])) for x, _ in cols if x != "ap"},
                           ap=ap_score(Pm, {k: refs[k] for k in ks}))
                srows.append(row)
            rows += srows

            def fmt(x):
                vv = 100 * np.array([r[x] for r in srows])
                return f"{vv.mean():.1f}" + (f" ± {vv.std(ddof=1):.1f}" if len(vv) > 1 else "")
            lines.append(f"| {m['label']} ({m['prefix']}) | {len(srows)} | " + " | ".join(fmt(x) for x, _ in cols) + " |")
        # paired: per-image tol-F1 averaged over seeds
        img = {m["label"]: np.array([np.mean([per[k]["tolf1"] for _, per in per_model[m["label"]].values()]) for k in ks])
               for m in F["models"]}
        g = [groups[keys.index(k)] for k in ks]
        base = F["models"][0]["label"]
        comps = [(m["label"], base) for m in F["models"][1:]]
        if len(F["models"]) == 3:
            comps.append((F["models"][2]["label"], F["models"][1]["label"]))
        for b, a_ in comps:
            d, lo, hi = group_bootstrap(100 * (img[b] - img[a_]), g)
            pairs.append(dict(dataset=ds, subset=sub, comparison=f"{b} minus {a_}", metric="tol-F1",
                              diff=d, ci_low=lo, ci_high=hi, significant=bool(lo > 0 or hi < 0)))
        print(f"{ds} / {sub}: scored", flush=True)

write_csv(a.out / "summary_sealed.csv", rows)
write_csv(a.out / "paired_sealed.csv", pairs)
L = ["| Comparison | Dataset | Subset | tol-F1 difference [95% group-bootstrap CI] |", "|---|---|---|---|"]
for r in pairs:
    L.append(f"| {r['comparison']} | {r['dataset']} | {r['subset']} | {r['diff']:+.2f} [{r['ci_low']:+.2f}, "
             f"{r['ci_high']:+.2f}]{' *' if r['significant'] else ''} |")
head = ("Sealed v7 test set(s), never used for training or any choice; scored once with the models and thresholds "
        f"frozen in frozen_final_v7.json ({F['frozen_at']}). Thresholds from DeepCrack validation (zero-shot). "
        f"Photos resized once to long side 1024 px, EXIF orientation applied. v7 pick chosen by: {F['selection']}.\n")
(a.out / "table_sealed.md").write_text(head + "\n".join(lines) + "\n\n" + "\n".join(L) + "\n", encoding="utf-8")
history.append(dict(scored_at=time.strftime("%Y-%m-%d %H:%M:%S"), reason=a.rerun_after_bug or "first and only run",
                    minutes=round((time.time() - t0) / 60, 1)))
done.write_text(json.dumps(dict(frozen=str(a.frozen), frozen_at=F["frozen_at"], history=history), indent=1), encoding="utf-8")
print(head + "\n".join(lines) + "\n\n" + "\n".join(L))
print(f"Done in {(time.time() - t0) / 60:.1f} min. Results in {a.out}. These are the final numbers.")

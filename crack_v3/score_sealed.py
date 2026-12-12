"""Score the SEALED test sets ONCE with the models frozen in frozen_final.json. GPU for the maps, then CPU.
Run from inside crack_v3:

    python score_sealed.py

What it does
  1. Refuses to run if frozen_final.json is missing, if ext_sealed/index.json or any checkpoint differs
     from the hash frozen there, or if results_sealed/SCORED.json already exists (it ran before).
  2. Predicts 4-view maps of every frozen checkpoint on every sealed image (stored size; Özgenel was
     resized once by prepare_sealed.py). Maps are kept in results_sealed/maps/ for the record.
  3. Each model is thresholded at its frozen DeepCrack-validation threshold. Seed models are scored per
     seed (mean ± sd); an ensemble is the weighted mean of its members' maps (one score).
  4. Writes table_sealed.md, summary_sealed.csv, paired_sealed.csv and SCORED.json. Report every number.

If a genuine bug forces a second run, use --rerun-after-bug "what the bug was". The reason and the
time are added to SCORED.json and must be mentioned in the report. Never re-run to get a better number.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--frozen", type=Path, default=Path("frozen_final.json"))
ap.add_argument("--runs", type=Path, default=Path("runs_v3"))
ap.add_argument("--out", type=Path, default=Path("results_sealed"))
ap.add_argument("--rerun-after-bug", default="")
ap.add_argument("--allow-cpu", action="store_true")
a = ap.parse_args()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- 1. guards
if not a.frozen.exists():
    raise SystemExit("frozen_final.json not found. Run select_final.py first; the sealed set is scored only after the choice is frozen.")
F = json.loads(a.frozen.read_text(encoding="utf-8"))
done = a.out / "SCORED.json"
history = []
if done.exists():
    if not a.rerun_after_bug:
        raise SystemExit(f"{done} exists: the sealed sets were already scored. Report those numbers. "
                         "(Only a genuine bug justifies --rerun-after-bug \"reason\".)")
    history = json.loads(done.read_text(encoding="utf-8")).get("history", [])
if sha(F["sealed_index"]) != F["sealed_index_sha256"]:
    raise SystemExit("ext_sealed/index.json changed after freezing. Stop and check what changed.")
for m in F["models"]:
    for r, h in m["checkpoints"].items():
        if sha(a.runs / r / "best_model.pt") != h:
            raise SystemExit(f"checkpoint {r} differs from the frozen hash. Stop and check.")
print("guards passed: frozen choice, sealed index and all checkpoints match.", flush=True)

import torch
from models import load_run
from predict_v3 import predict_maps
from score_v4 import tol_prf
from common import image_metrics, skeleton
from evaluate_v3_test import group_bootstrap

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type != "cuda" and not a.allow_cpu:
    raise SystemExit("No CUDA in this Python. Start it from the notebook cell (it uses sys.executable).")
a.out.mkdir(exist_ok=True); (a.out / "maps").mkdir(exist_ok=True)
t0 = time.time()

idx = json.loads(Path(F["sealed_index"]).read_text())
sets = {}
for r in idx["records"]:
    if r.get("excluded"):
        continue
    sets.setdefault(r["dataset"], []).append(r)
print("sealed sets:", {k: len(v) for k, v in sets.items()}, flush=True)


def load(r):
    rgb = np.array(Image.open(r["image"]).convert("RGB"))
    ref = np.array(Image.open(r["mask"]).convert("L")) > 127
    area = np.array(Image.open(r["area"]).convert("L")) > 127 if r.get("area") else np.ones_like(ref)
    return rgb, ref, area


# ---------------------------------------------------------------- 2. maps for every checkpoint
needed = sorted({r for m in F["models"] for r in m["checkpoints"]})
maps = {}
for ds, recs in sets.items():
    pics = [(Path(r["image"]).name, load(r)[0]) for r in recs]
    for run in needed:
        f = a.out / "maps" / f"{run}__{ds}.npz"
        if not f.exists():
            model, _ = load_run(a.runs / run, dev)
            np.savez_compressed(f, **predict_maps(model, pics, dev, True))
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        with np.load(f) as z:
            maps[(run, ds)] = {k: z[k] for k in z.files}
        print(f"maps: {run} on {ds}", flush=True)


# ---------------------------------------------------------------- 3. scoring
def ap_masked(probs, refs, areas):
    hp, hn = np.zeros(256), np.zeros(256)
    for k in refs:
        q, ref, ar = probs[k], refs[k], areas[k]
        hp += np.bincount(q[ref & ar], minlength=256); hn += np.bincount(q[~ref & ar], minlength=256)
    tp, fp = np.cumsum(hp[::-1]), np.cumsum(hn[::-1])
    prec, rec = tp / np.maximum(tp + fp, 1), tp / max(hp.sum(), 1)
    return float(np.sum(np.diff(np.concatenate(([0], rec))) * prec))


def score_map(P, thr, refs, areas):
    per = {}
    for k in refs:
        ar = areas[k]; ref = refs[k] & ar
        pm = (P[k].astype(np.float32) / 255 >= thr - 1e-9) & ar
        im = image_metrics(pm, ref, skeleton(ref))
        per[k] = dict(tolf1=tol_prf(pm, ref)[2], skel_tolf1=tol_prf(skeletonize(pm), ref)[2],
                      cldice=im["cldice"], dice=im["dice"])
    return per


rows, paired_src, lines = [], {}, []
cols = [("tolf1", "tol-F1 (2 px)"), ("skel_tolf1", "skeleton tol-F1"), ("cldice", "clDice"), ("dice", "strict Dice"), ("ap", "AP")]
for ds, recs in sets.items():
    keys = [Path(r["image"]).name for r in recs]
    groups = [str(r.get("group", r["image"])) for r in recs]
    refs, areas = {}, {}
    for r, k in zip(recs, keys):
        _, refs[k], areas[k] = load(r)
    lines += [f"\n**{ds}** ({len(keys)} images, sealed, scored once)\n",
              "| Model | Seeds | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for m in F["models"]:
        if m["kind"] == "ensemble":
            ws = m["members"]
            P = {k: np.round(sum(w * maps[(r, ds)][k].astype(np.float32) for r, w in ws.items())).clip(0, 255).astype(np.uint8)
                 for k in keys}
            variants = [("ens", P)]
        else:
            variants = [(r.rsplit("_s", 1)[1], maps[(r, ds)]) for r in m["runs"]]
        seed_rows, per_img = [], {}
        for seed, P in variants:
            per = score_map(P, m["threshold"], refs, areas)
            row = dict(dataset=ds, model=m["label"], prefix=m["prefix"], seed=seed,
                       **{x: float(np.mean([per[k][x] for k in keys])) for x, _ in cols if x != "ap"},
                       ap=ap_masked(P, refs, areas))
            seed_rows.append(row)
            for k in keys:
                per_img.setdefault(k, []).append(per[k]["tolf1"])
        rows += seed_rows
        paired_src[(ds, m["label"])] = np.array([np.mean(per_img[k]) for k in keys])

        def fmt(x):
            v = 100 * np.array([r[x] for r in seed_rows])
            return f"{v.mean():.1f}" + (f" ± {v.std(ddof=1):.1f}" if len(v) > 1 else "")
        lines.append(f"| {m['label']} ({m['prefix']}) | {len(seed_rows)} | " + " | ".join(fmt(x) for x, _ in cols) + " |")
        print(f"{ds}: {m['label']} scored", flush=True)
    base = paired_src[(ds, F["models"][0]["label"])]
    for m in F["models"][1:]:
        d, lo, hi = group_bootstrap(100 * (paired_src[(ds, m["label"])] - base), groups)
        paired_src[("pair", ds, m["label"])] = dict(dataset=ds, comparison=f"{m['label']} minus plain R34",
                                                    metric="tol-F1", diff=d, ci_low=lo, ci_high=hi,
                                                    significant=bool(lo > 0 or hi < 0))

pairs = [v for k, v in paired_src.items() if isinstance(k, tuple) and k[0] == "pair"]
from evaluation import write_csv
write_csv(a.out / "summary_sealed.csv", rows)
write_csv(a.out / "paired_sealed.csv", pairs)
L = ["| Comparison | Dataset | tol-F1 difference [95% bootstrap CI] |", "|---|---|---|"]
for r in pairs:
    L.append(f"| {r['comparison']} | {r['dataset']} | {r['diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"
             f"{' *' if r['significant'] else ''} |")
head = ("Sealed test sets, never used for training or any choice; scored once with the models and thresholds "
        f"frozen in frozen_final.json ({F['frozen_at']}). Thresholds from DeepCrack validation (zero-shot). "
        "Stone331: pixels outside the stone-area mask ignored. Özgenel: resized once to long side 1024 px. "
        f"v6 candidate chosen by: {F['selection']}.\n")
(a.out / "table_sealed.md").write_text(head + "\n".join(lines) + "\n\n" + "\n".join(L) + "\n", encoding="utf-8")
history.append(dict(scored_at=time.strftime("%Y-%m-%d %H:%M:%S"), reason=a.rerun_after_bug or "first and only run",
                    minutes=round((time.time() - t0) / 60, 1)))
done.write_text(json.dumps(dict(frozen=str(a.frozen), frozen_at=F["frozen_at"], history=history), indent=1), encoding="utf-8")
print(head + "\n".join(lines) + "\n\n" + "\n".join(L))
print(f"Done in {(time.time() - t0) / 60:.1f} min. Results in {a.out}. These are the final numbers.")

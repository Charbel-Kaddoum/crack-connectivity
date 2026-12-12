"""Exports for the final report (Dec 12). Run from inside crack_v3 (CPU only, reads saved files, trains nothing).

    import report_figs as R
    R.setup(DATA, MAN)          # paths; finds crack_v2 from results_v3/frozen_v3_before_pretrain.json
    R.export_curves()           # 1. training loss / validation Dice per logged step, every run  (~seconds)
    R.export_hist()             # 2. pixel score histograms -> PR, ROC, calibration, confusion   (~10-20 min)
    R.export_per_image()        # 3. per-image scores of 5 key models + image properties          (~10-20 min)
    R.make_qualitative()        # 4. rule-picked qualitative panels (photos, PNG + PDF)           (~1-2 min)
    R.pack()                    # 5. report_figs.zip  -> upload this one file

Nothing here writes outside crack_v3\\report_figs\\. Sealed sets (ext_sealed*, results_sealed*) are never read.
Optional: R.export_wandb() uploads the logged training curves to Weights & Biases (see the notebook).
"""
import csv
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from common import image_id, load_manifest, read_pair
from evaluation import load_refs, make_mask

OUT = Path("report_figs")
RUNS = Path("runs_v3")
CFG = {}

# label, folder prefix (seed runs) or exact folder (ensembles), family
MODELS = [
    ("Baseline U-Net", "baseline", "v2"),
    ("Baseline + soft-clDice", "cldice_w0.5", "v2"),
    ("ResNet-34 U-Net", "r34", "v3"),
    ("R34 + Skeleton Recall", "r34_srec", "v3"),
    ("R34 + DG augmentation", "r34_dg", "v3"),
    ("R34 + DINOv2", "r34dino", "v3"),
    ("ConvNeXt-T U-Net", "cnxt", "v3"),
    ("Ensemble R34 (v6 pick)", "ens_r34_s0", "ens"),
    ("Ensemble mix", "ens_mix_s0", "ens"),
    ("Ensemble mix + AdaBN (v7 pick)", "ens_mix_adabn_s0", "ens"),
]
KEY5 = ["Baseline U-Net", "ResNet-34 U-Net", "R34 + Skeleton Recall", "R34 + DINOv2", "Ensemble mix + AdaBN (v7 pick)"]
TAGS = ["validation", "test", "fresh_crkwh100", "fresh_crackls315"]
SEEDS = (42, 43, 44)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def npz(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------ setup
def setup(data, manifest):
    OUT.mkdir(exist_ok=True)
    fz = json.loads(Path("results_v3/frozen_v3_before_pretrain.json").read_text())
    CFG.update(data=Path(data), manifest=Path(manifest), v2=Path(fz["v2_folder"]), target=fz["reference_fp_rate"],
               v2_thr={m["name"]: m["threshold"] for m in fz["methods"]})
    CFG["v2_base_thr"] = next((t for n, t in CFG["v2_thr"].items() if n == "v2 Baseline"), 0.65)
    CFG["v2_cl_thr"] = next((t for n, t in CFG["v2_thr"].items() if n.startswith("v2 soft-clDice (matched")), 0.5)
    log("v2 folder:", CFG["v2"], "| reference FP rate:", CFG["target"], "| v2 thresholds", CFG["v2_base_thr"], CFG["v2_cl_thr"])
    for label, pre, fam in MODELS:
        log(f"{label:32s} runs found: {[r.name for r in run_dirs(pre, fam)]}")


def run_dirs(pre, fam):
    if fam == "ens":
        d = RUNS / pre
        return [d] if (d / "probs_test_tta.npz").exists() else []
    base = CFG["v2"] / "runs" if fam == "v2" else RUNS
    return [base / f"{pre}_s{s}" for s in SEEDS if (base / f"{pre}_s{s}").exists()]


def map_file(run, fam, tag):
    if fam == "v2":
        return run / f"probs_{tag}.npz"
    return run / f"probs_{tag}_tta.npz"


# ------------------------------------------------------------------------------------------ 1. curves
def export_curves():
    rows = []
    for base, fam in ((CFG["v2"] / "runs", "v2"), (RUNS, "v3")):
        for d in sorted(base.iterdir()) if base.exists() else []:
            f = d / "history.csv"
            if not f.exists():
                continue
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    step = r.get("iter") or r.get("epoch")
                    rows.append(dict(run=d.name, family=fam, unit="iter" if "iter" in r else "epoch", step=step,
                                     lr=r.get("lr", ""), train_loss=r.get("train_loss", ""), val_loss=r.get("val_loss", ""),
                                     val_dice=r.get("val_dice_050", ""), val_cldice=r.get("val_cldice_050", ""),
                                     seconds=r.get("seconds", "")))
    with open(OUT / "curves_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    runs = sorted({r["run"] for r in rows})
    log(f"curves_all.csv: {len(rows)} rows from {len(runs)} runs")
    _preview_curves(rows)


def _preview_curves(rows):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for run in sorted({r["run"] for r in rows if r["family"] == "v3"}):
        rr = [r for r in rows if r["run"] == run and r["train_loss"]]
        if not rr:
            continue
        x = [float(r["step"]) for r in rr]
        ax[0].plot(x, [float(r["train_loss"]) for r in rr], lw=0.7)
        ax[1].plot(x, [float(r["val_dice"]) for r in rr], lw=0.7)
    ax[0].set(xlabel="update", ylabel="train loss", title="preview, every v3-family run")
    ax[1].set(xlabel="update", ylabel="val Dice@0.5", ylim=(0.6, 0.9))
    fig.tight_layout(); fig.savefig(OUT / "preview_curves.png", dpi=110); plt.close(fig)
    log("preview_curves.png written (just a check; the report figure is drawn from curves_all.csv)")


def export_wandb(project="crack-segmentation-coen6314", only=None):
    """Replay the logged curves into W&B, one W&B run per training run (step = update or epoch).
    Needs `pip install wandb` and `wandb login` once. These are curves logged during training
    (every 200 updates for v3-v7, every epoch for v2), not new training."""
    import wandb
    with open(OUT / "curves_all.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for run in sorted({r["run"] for r in rows}):
        if only and not any(run.startswith(o) for o in only):
            continue
        rr = [r for r in rows if r["run"] == run]
        cfg = {}
        for base in (RUNS, CFG["v2"] / "runs"):
            if (base / run / "config.json").exists():
                cfg = json.loads((base / run / "config.json").read_text())
        wr = wandb.init(project=project, name=run, group=re.sub(r"_s\d+$", "", run), config=cfg, reinit=True)
        for r in rr:
            d = {k: float(r[k]) for k in ("train_loss", "val_loss", "val_dice", "val_cldice", "lr") if r.get(k)}
            wr.log(d, step=int(float(r["step"])))
        wr.finish()
        log("W&B:", run)


# ------------------------------------------------------------------------------------------ refs
_REFS = {}


def refs(tag):
    if tag in _REFS:
        return _REFS[tag]
    if tag in ("validation", "test"):
        man = load_manifest(CFG["manifest"])
        r = {k: v[1] for k, v in load_refs(CFG["data"], man[tag]).items()}
        g = {image_id(x): str(x["group"]) for x in man[tag]}
    else:
        fs = tag.replace("fresh_", "")
        idx = json.loads(Path("ext/index.json").read_text())
        recs = [x for x in idx["records"] if x["dataset"] == fs and x["split"] == "test" and not x.get("excluded")]
        r = {f"{fs}__{Path(x['image']).name}": read_pair(idx["root"], x)[1] for x in recs}
        g = {f"{fs}__{Path(x['image']).name}": str(x.get("group", x["image"])) for x in recs}
    _REFS[tag] = (r, g)
    return _REFS[tag]


def photo(tag, key):
    if tag in ("validation", "test"):
        man = load_manifest(CFG["manifest"])
        rec = next(x for x in man[tag] if image_id(x) == key)
        return read_pair(CFG["data"], rec)[0]
    fs = tag.replace("fresh_", "")
    idx = json.loads(Path("ext/index.json").read_text())
    rec = next(x for x in idx["records"] if x["dataset"] == fs and f"{fs}__{Path(x['image']).name}" == key)
    return read_pair(idx["root"], rec)[0]


# ------------------------------------------------------------------------------------------ 2. histograms
def hist_of(P, R):
    hp, hn = np.zeros(256, np.int64), np.zeros(256, np.int64)
    for k, ref in R.items():
        q = P[k]
        hp += np.bincount(q[ref], minlength=256)[:256]
        hn += np.bincount(q[~ref], minlength=256)[:256]
    return hp.tolist(), hn.tolist()


def export_hist():
    """Per model, per set, per run: counts of crack (hp) and background (hn) pixels at each of the 256 stored
    probability levels. Everything pixel-level (PR, ROC, AP, AUC, reliability, ECE, Brier, confusion matrix, MCC
    at any threshold) follows exactly from these counts."""
    out = {}
    f = OUT / "hist.json"
    if f.exists():
        out = json.loads(f.read_text())
    for label, pre, fam in MODELS:
        for run in run_dirs(pre, fam):
            for tag in TAGS:
                mf = map_file(run, fam, tag)
                if not mf.exists() or run.name in out.get(label, {}).get(tag, {}):
                    continue
                R, _ = refs(tag)
                P = npz(mf)
                if not all(k in P for k in R):
                    log(f"skip {mf}: keys differ"); continue
                out.setdefault(label, {}).setdefault(tag, {})[run.name] = hist_of(P, R)
                log(f"hist {label} | {run.name} | {tag}")
            f.write_text(json.dumps(out))
    log("hist.json done")


# ------------------------------------------------------------------------------------------ thresholds
def matched(label, pre, fam):
    if fam == "v2":
        return CFG["v2_base_thr"] if pre == "baseline" else CFG["v2_cl_thr"]
    R, _ = refs("validation")
    Ps = [npz(map_file(r, fam, "validation")) for r in run_dirs(pre, fam)]
    neg = sum(int((~m).sum()) for m in R.values())
    # mean over runs of pooled FP rate; same bisection as score_v4.matched
    lo, hi = 0.002, 0.998
    def rate(t):
        return np.mean([sum(int((make_mask(P[k], t) & ~R[k]).sum()) for k in R) / neg for P in Ps])
    for _ in range(16):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rate(mid) > CFG["target"] else (lo, mid)
    return round((lo + hi) / 2, 4)


def tol_prf(pred, ref, tol=2):
    if not pred.any() or not ref.any():
        return 0.0, 0.0, 0.0
    p = float((ndimage.distance_transform_edt(~ref)[pred] <= tol).mean())
    r = float((ndimage.distance_transform_edt(~pred)[ref] <= tol).mean())
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def props(rgb, ref):
    g = rgb.astype(np.float32).mean(2)
    ring = ndimage.binary_dilation(ref, iterations=6) & ~ndimage.binary_dilation(ref, iterations=2)
    sk = skeletonize(ref)
    width = (2 * ndimage.distance_transform_edt(ref)[sk] - 1) if sk.any() else np.array([0.0])
    return dict(brightness=float(g.mean()), crack_share=float(ref.mean()),
                contrast=float(g[ring].mean() - g[ref].mean()) if ref.any() and ring.any() else 0.0,
                texture=float(ndimage.generic_gradient_magnitude(g, ndimage.sobel)[~ref].std()),
                median_width=float(np.median(width)))


def export_per_image():
    thr = {}
    for label, pre, fam in MODELS:
        if label in KEY5 and run_dirs(pre, fam):
            thr[label] = matched(label, pre, fam)
            log(f"threshold {label}: {thr[label]}")
    (OUT / "thresholds.json").write_text(json.dumps(thr, indent=1))
    rows = []
    for tag in ("test", "fresh_crkwh100", "fresh_crackls315"):
        R, G = refs(tag)
        prop = {k: props(photo(tag, k), R[k]) for k in R}
        per = {}
        for label, pre, fam in MODELS:
            if label not in thr:
                continue
            for run in run_dirs(pre, fam):
                mf = map_file(run, fam, tag)
                if not mf.exists():
                    continue
                P = npz(mf)
                for k, ref in R.items():
                    pm = make_mask(P[k], thr[label])
                    tp = int((pm & ref).sum()); fp = int(pm.sum()) - tp; fn = int(ref.sum()) - tp
                    tp_, tr_, tf = tol_prf(pm, ref)
                    d = per.setdefault((label, k), dict(dice=[], tolf1=[], tolp=[], tolr=[], prec=[], rec=[]))
                    d["dice"].append(2 * tp / max(1, 2 * tp + fp + fn)); d["tolf1"].append(tf)
                    d["tolp"].append(tp_); d["tolr"].append(tr_)
                    d["prec"].append(tp / max(1, tp + fp)); d["rec"].append(tp / max(1, tp + fn))
            log(f"per-image {tag}: {label}")
        for (label, k), d in per.items():
            rows.append(dict(set=tag, image=k, group=G[k], model=label, seeds=len(d["dice"]),
                             **{m: float(np.mean(v)) for m, v in d.items()}, **prop[k]))
    with open(OUT / "per_image.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    log(f"per_image.csv: {len(rows)} rows")


# ------------------------------------------------------------------------------------------ 4. qualitative
QUAL_MODELS = ["Baseline U-Net", "ResNet-34 U-Net", "R34 + DINOv2", "Ensemble mix + AdaBN (v7 pick)"]
SHORT = {"Baseline U-Net": "Baseline U-Net (v2)", "ResNet-34 U-Net": "ResNet-34 U-Net (v3)",
         "R34 + DINOv2": "R34 + DINOv2 (v7)", "Ensemble mix + AdaBN (v7 pick)": "Final ensemble (v7 pick)"}


def colour(pm, ref, tolerant):
    """black background; white = correct crack, red = false positive, blue = missed crack."""
    img = np.zeros(ref.shape + (3,), np.float32)
    if tolerant:      # 1-px references: within 2 px counts as correct
        near_ref = ndimage.distance_transform_edt(~ref) <= 2
        near_pm = ndimage.distance_transform_edt(~pm) <= 2 if pm.any() else np.zeros_like(pm)
        tp, fp = pm & near_ref, pm & ~near_ref
        fn = ndimage.binary_dilation(ref & ~near_pm)       # drawn 3 px thick so it is visible
    else:
        tp, fp, fn = pm & ref, pm & ~ref, ref & ~pm
    img[tp] = (1, 1, 1); img[fp] = (0.93, 0.2, 0.2); img[fn] = (0.2, 0.5, 1.0)
    return img


def seed42_map(label, tag):
    pre, fam = next((p, f) for l, p, f in MODELS if l == label)
    runs = run_dirs(pre, fam)
    run = next((r for r in runs if r.name.endswith("_s42")), runs[0])
    return npz(map_file(run, fam, tag))


def make_qualitative():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    thr = json.loads((OUT / "thresholds.json").read_text())
    rows = list(csv.DictReader(open(OUT / "per_image.csv", newline="")))
    def score(tag, m, k, metric):
        return next(float(r[metric]) for r in rows if r["set"] == tag and r["model"] == m and r["image"] == k)
    def keys(tag):
        return sorted({r["image"] for r in rows if r["set"] == tag})
    picks = []   # (tag, key, rule)
    # DeepCrack: Dice; transfer sets: tol-F1
    v7, base, r34, dino = QUAL_MODELS[3], QUAL_MODELS[0], QUAL_MODELS[1], QUAL_MODELS[2]
    K = keys("test")
    gain = {k: score("test", v7, k, "dice") - score("test", base, k, "dice") for k in K}
    v7s = {k: score("test", v7, k, "dice") for k in K}
    med = sorted(K, key=lambda k: v7s[k])[len(K) // 2]
    picks += [("test", max(K, key=gain.get), "largest gain, final vs baseline"),
              ("test", med, "median final-model image"),
              ("test", min((k for k in K if k not in (med, max(K, key=gain.get))), key=v7s.get), "worst final-model image")]
    tpicks = []
    for tag in ("fresh_crkwh100", "fresh_crackls315"):
        K = keys(tag)
        g = {k: score(tag, dino, k, "tolf1") - score(tag, r34, k, "tolf1") for k in K}
        s = {k: score(tag, v7, k, "tolf1") for k in K}
        tpicks += [(tag, max(K, key=g.get), "largest gain, DINOv2 vs R34"),
                   (tag, sorted(K, key=lambda k: s[k])[len(K) // 2], "median final-model image")]
    maps = {}
    for name, pk in (("fig_qual_deepcrack", picks), ("fig_qual_transfer", tpicks)):
        n = len(pk)
        fig, axes = plt.subplots(n, 2 + len(QUAL_MODELS), figsize=(2.0 * (2 + len(QUAL_MODELS)), 1.75 * n + 0.3))
        info = []
        for i, (tag, k, rule) in enumerate(pk):
            R, _ = refs(tag); ref = R[k]; rgb = photo(tag, k)
            tolerant = tag != "test"
            axes[i, 0].imshow(rgb); axes[i, 1].imshow(ndimage.binary_dilation(ref) if tolerant else ref, cmap="gray")
            nm = {"test": "DeepCrack", "fresh_crkwh100": "CRKWH100", "fresh_crackls315": "CrackLS315"}[tag]
            axes[i, 0].set_ylabel(f"({chr(97 + i)}) {nm}\n{rule}", fontsize=6.5)
            if i == 0:
                axes[i, 0].set_title("photo", fontsize=8); axes[i, 1].set_title("reference", fontsize=8)
            rec = dict(set=tag, image=k, rule=rule)
            for j, m in enumerate(QUAL_MODELS):
                key = (m, tag)
                if key not in maps:
                    maps[key] = seed42_map(m, tag)
                pm = make_mask(maps[key][k], thr[m])
                v = tol_prf(pm, ref)[2] if tolerant else (2 * (pm & ref).sum() / max(1, pm.sum() + ref.sum()))
                axes[i, 2 + j].imshow(colour(pm, ref, tolerant))
                axes[i, 2 + j].set_xlabel(f"{'tol-F1' if tolerant else 'Dice'} {100 * v:.1f}", fontsize=7, labelpad=1)
                if i == 0:
                    axes[i, 2 + j].set_title(SHORT[m], fontsize=8)
                rec[m] = round(100 * float(v), 1)
            info.append(rec)
        for a in axes.ravel():
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
        fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.2)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=220)
        plt.close(fig)
        (OUT / f"{name}.json").write_text(json.dumps(info, indent=1))
        log(f"{name}.png/.pdf written; picks: {[(r['image'], r['rule']) for r in info]}")


# ------------------------------------------------------------------------------------------ 5. pack
def pack():
    z = Path("report_figs.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(OUT.iterdir()):
            zf.write(f, f"report_figs/{f.name}")
    log(f"{z.resolve()}  ({z.stat().st_size / 1e6:.1f} MB)  <- upload this file")

"""Crack width: annotation-width bias across datasets and recall split by crack width.

    python ev_width.py --data D --manifest M [--v2 V2]

Local width of a reference crack = 2 x (distance from its centre-line pixel to the background) - 1,
measured on every skeleton pixel of the reference mask. Bins: thin <= 3 px, medium 3-7 px, wide > 7 px.
Writes results_v3/evidence/width/:
    fig_width_distribution.png/.pdf  annotated width per dataset (DeepCrack train/val/test, the external
                                      pretraining sets CRACK500/CFD if indexed, CRKWH100, CrackLS315)
    width_stats.md                    median / quartiles / share of thin pixels per dataset
    fig_recall_by_width.png/.pdf      centre-line recall (reference skeleton pixel within 2 px of a
                                      prediction) per width bin, per method, per test set (mean ± sd over seeds)
    recall_by_width.csv / .md
    predicted_width.md                median width of what each model draws on correctly found cracks vs the
                                      annotated width (explains low strict Dice on thin-annotated fresh sets)
Thresholds are the frozen ones; nothing is tuned.
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from common import load_manifest, read_pair
from ev_common import DATASET_LABEL, Ctx, base_parser, fmt, md_table, plt_setup, save
from evaluation import write_csv

BINS = (("thin (<=3 px)", 0, 3), ("medium (3-7 px)", 3, 7), ("wide (>7 px)", 7, 1e9))


def widths(mask):
    """(skeleton bool mask, width per skeleton pixel)"""
    if not mask.any():
        return np.zeros_like(mask), np.array([])
    sk = skeletonize(mask)
    dt = ndimage.distance_transform_edt(mask)
    return sk, 2 * dt[sk] - 1


def main():
    p = base_parser(__doc__)
    p.add_argument("--tol", type=float, default=2.0)
    a = p.parse_args()
    ctx = Ctx(a)
    out = ctx.out / "width"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- annotation width per dataset
    dist = {}
    split = load_manifest(a.manifest)
    for s in ("train", "validation", "test"):
        w = [widths(read_pair(a.data, r)[1])[1] for r in split[s]]
        dist[f"DeepCrack {s}"] = np.concatenate(w)
    if a.external.exists():
        idx = json.loads(a.external.read_text())
        by = {}
        for r in idx["records"]:
            if r.get("excluded"):
                continue
            by.setdefault(f"{r['dataset']} ({r['split']})", []).append(r)
        for name, recs in sorted(by.items()):
            rng = np.random.default_rng(0)
            pick = recs if len(recs) <= 400 else [recs[i] for i in rng.choice(len(recs), 400, replace=False)]
            dist[name] = np.concatenate([widths(read_pair(idx["root"], r)[1])[1] for r in pick] or [np.array([])])
            print(f"width of {name}: {len(pick)} masks", flush=True)
    stats = []
    for name, w in dist.items():
        if not len(w):
            continue
        q1, med, q3 = np.percentile(w, [25, 50, 75])
        stats.append([name, f"{med:.1f}", f"{q1:.1f}-{q3:.1f}", f"{np.mean(w):.1f}",
                      *[f"{100 * np.mean((w > lo) & (w <= hi)):.0f} %" for _, lo, hi in BINS]])
    md = md_table(["Dataset (split)", "Median width px", "IQR", "Mean", *[b[0] for b in BINS]], stats)
    md += ("\n\nWidth measured on each centre-line pixel of the annotation (2 x distance-to-background - 1). "
           "External sets with more than 400 masks are subsampled (fixed seed).\n")
    (out / "width_stats.md").write_text(md, encoding="utf-8")
    print(md)

    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    names = [n for n in dist if len(dist[n])]
    data = [np.clip(dist[n], 0, 30) for n in names]
    ax.boxplot(data, vert=False, showfliers=False, widths=0.6, medianprops=dict(color="#d62728"))
    ax.set_yticks(range(1, len(names) + 1), names)
    ax.set(xlabel="annotated crack width (px, centre-line pixels)", title="Annotation width differs by dataset")
    for lo in (3, 7):
        ax.axvline(lo, color="#999999", ls=":", lw=0.7)
    fig.tight_layout()
    save(fig, out / "fig_width_distribution")

    # ---------------------------------------------------------------- recall by width, predicted width
    rows, pw_rows = [], []
    for ds in a.datasets:
        refs = ctx.refs(ds)
        methods = ctx.usable(ds)
        if not methods:
            continue
        skel = {k: widths(ref) for k, (_, ref) in refs.items()}
        ref_dt = {k: ndimage.distance_transform_edt(~ref) for k, (_, ref) in refs.items()}
        for m in methods:
            for run in ctx.runs_with_maps(m, ds):
                probs = ctx.load_probs(m, run, ds)
                hit = np.zeros(len(BINS))
                tot = np.zeros(len(BINS))
                pred_w, ref_w = [], []
                for k, (_, ref) in refs.items():
                    pred = ctx.mask(m, probs[k])
                    sk, w = skel[k]
                    if not len(w):
                        continue
                    near = (ndimage.distance_transform_edt(~pred) <= a.tol)[sk] if pred.any() else np.zeros(len(w), bool)
                    for i, (_, lo, hi) in enumerate(BINS):
                        b = (w > lo) & (w <= hi)
                        tot[i] += b.sum()
                        hit[i] += (near & b).sum()
                    if pred.any():
                        psk, pwid = widths(pred)
                        ok = ref_dt[k][psk] <= a.tol  # predicted centre-line on a real crack
                        pred_w.append(pwid[ok])
                        ref_w.append(w[near])
                for i, (bn, _, _) in enumerate(BINS):
                    rows.append(dict(dataset=ds, method=m["name"], seed=ctx.seed(run), bin=bn,
                                     ref_pixels=int(tot[i]), recall=hit[i] / tot[i] if tot[i] else np.nan))
                pw = np.concatenate(pred_w) if pred_w else np.array([np.nan])
                rw = np.concatenate(ref_w) if ref_w else np.array([np.nan])
                pw_rows.append(dict(dataset=ds, method=m["name"], seed=ctx.seed(run),
                                    pred_width_median=float(np.nanmedian(pw)), ref_width_median=float(np.nanmedian(rw))))
            print(f"[{ds}] {m['name']} done", flush=True)
    write_csv(out / "recall_by_width.csv", rows)
    write_csv(out / "predicted_width.csv", pw_rows)

    dsets = [d for d in a.datasets if any(r["dataset"] == d for r in rows)]
    table = []
    for ds in dsets:
        for m in ctx.methods:
            rr = [r for r in rows if r["dataset"] == ds and r["method"] == m["name"]]
            if not rr:
                continue
            cells = []
            for bn, _, _ in BINS:
                v = [r["recall"] for r in rr if r["bin"] == bn and not np.isnan(r["recall"])]
                n = next((r["ref_pixels"] for r in rr if r["bin"] == bn), 0)
                cells.append(fmt(v) + f" (n={n})" if v else "n/a")
            table.append([DATASET_LABEL.get(ds, ds), ctx.label(m), *cells])
    md = md_table(["Test set", "Method", *[b[0] for b in BINS]], table)
    md += (f"\n\nCentre-line recall (%): share of reference skeleton pixels within {a.tol:g} px of a predicted pixel, "
           "per width bin; n = reference skeleton pixels in the bin. Mean ± sd over seeds; frozen thresholds.\n")
    (out / "recall_by_width.md").write_text(md, encoding="utf-8")
    print(md)
    pw_tab = []
    for ds in dsets:
        for m in ctx.methods:
            rr = [r for r in pw_rows if r["dataset"] == ds and r["method"] == m["name"]]
            if rr:
                pw_tab.append([DATASET_LABEL.get(ds, ds), ctx.label(m), f"{np.mean([r['ref_width_median'] for r in rr]):.1f}",
                               f"{np.mean([r['pred_width_median'] for r in rr]):.1f}"])
    md2 = md_table(["Test set", "Method", "Annotated width of found cracks (median px)",
                    "Width the model draws there (median px)"], pw_tab)
    md2 += "\n\nOnly crack pieces the model found (within 2 px) are measured, so this isolates width disagreement from misses.\n"
    (out / "predicted_width.md").write_text(md2, encoding="utf-8")
    print(md2)

    fig, axs = plt.subplots(1, len(dsets), figsize=(7.16, 2.2), squeeze=False)
    for ax, ds in zip(axs[0], dsets):
        ms = [m for m in ctx.methods if any(r["dataset"] == ds and r["method"] == m["name"] for r in rows)]
        wbar = 0.8 / max(1, len(ms))
        for j, m in enumerate(ms):
            mu, sd = [], []
            for bn, _, _ in BINS:
                v = [r["recall"] for r in rows if r["dataset"] == ds and r["method"] == m["name"] and r["bin"] == bn
                     and not np.isnan(r["recall"])]
                mu.append(100 * np.mean(v) if v else 0)
                sd.append(100 * np.std(v) if len(v) > 1 else 0)
            ax.bar(np.arange(len(BINS)) + (j - (len(ms) - 1) / 2) * wbar, mu, wbar, yerr=sd, color=ctx.color(m),
                   label=ctx.label(m), error_kw=dict(lw=0.6, capsize=1))
        ax.set_xticks(range(len(BINS)), [b[0].split(" ")[0] for b in BINS])
        ax.set(title=DATASET_LABEL.get(ds, ds), ylim=(0, 100))
    axs[0, 0].set_ylabel(f"centre-line recall (%, {a.tol:g} px tol.)")
    axs[0, 0].legend(frameon=False, fontsize=5.5, loc="upper left")
    fig.tight_layout()
    save(fig, out / "fig_recall_by_width")


if __name__ == "__main__":
    main()

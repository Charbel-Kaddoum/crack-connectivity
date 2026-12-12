"""Error anatomy and image-property subgroups (Qualitative evaluation evidence).

    python ev_errors.py --data D --manifest M [--v2 V2]

For every test set, method and seed (frozen thresholds), each wrong pixel is put in one class:
    FP boundary  : predicted, not annotated, but within 2 px of an annotated crack (width / edge disagreement)
    FP spurious  : predicted more than 2 px from any annotated crack (a false crack: stain, joint, texture)
    FN boundary  : annotated, not predicted, but within 2 px of a prediction (drawn too thin / offset)
    FN missed    : annotated and more than 2 px from any prediction (crack really not found)
plus the number of spurious predicted components (pieces with no pixel within 2 px of a reference crack).
Image properties (computed from the photo and the annotation, never from a prediction):
    brightness (mean grey), texture (grey std), crack share (% crack pixels), crack width (median px),
    crack visibility (background grey minus crack grey, in grey levels)
Writes results_v3/evidence/errors/:
    error_anatomy.csv/.md, fig_error_anatomy.png/.pdf
    per_image_scores.csv          dice, tol-F1 and the classes above, per image/method/seed
    image_properties.csv
    subgroups.md / subgroups.csv  score per tercile of each property, per method (seed mean), and the
                                  Spearman correlation between the property and the per-image score
    fig_subgroups.png/.pdf
"""
import numpy as np
from scipy import ndimage
from scipy.stats import spearmanr
from skimage.morphology import skeletonize

from common import EIGHT
from ev_common import DATASET_LABEL, Ctx, base_parser, md_table, plt_setup, save
from evaluation import write_csv

PROPS = (("brightness", "brightness (mean grey)"), ("texture", "texture (grey std)"),
         ("crack_share", "crack share (%)"), ("crack_width", "crack width (px)"),
         ("visibility", "crack visibility (grey levels)"))


def properties(rgb, ref):
    g = rgb.astype(np.float32).mean(2)
    p = dict(brightness=float(g.mean()), texture=float(g.std()), crack_share=float(100 * ref.mean()))
    if ref.any():
        sk = skeletonize(ref)
        p["crack_width"] = float(np.median(2 * ndimage.distance_transform_edt(ref)[sk] - 1))
        ring = ndimage.binary_dilation(ref, EIGHT, iterations=6) & ~ndimage.binary_dilation(ref, EIGHT, iterations=2)
        p["visibility"] = float(g[ring].mean() - g[ref].mean()) if ring.any() else np.nan
    else:
        p["crack_width"], p["visibility"] = np.nan, np.nan
    return p


def main():
    p = base_parser(__doc__)
    p.add_argument("--tol", type=float, default=2.0)
    a = p.parse_args()
    ctx = Ctx(a)
    out = ctx.out / "errors"
    out.mkdir(parents=True, exist_ok=True)

    per_img, props, anat = [], [], []
    for ds in a.datasets:
        refs = ctx.refs(ds)
        methods = ctx.usable(ds)
        if not methods:
            continue
        dref = {k: ndimage.distance_transform_edt(~ref) for k, (_, ref) in refs.items()}
        for key, (group, ref) in refs.items():
            props.append(dict(dataset=ds, image=key, group=group, **properties(ctx.rgb(ds, key), ref)))
        for m in methods:
            for run in ctx.runs_with_maps(m, ds):
                probs = ctx.load_probs(m, run, ds)
                tot = dict(TP=0, FP_boundary=0, FP_spurious=0, FN_boundary=0, FN_missed=0, spurious_components=0)
                for key, (group, ref) in refs.items():
                    pred = ctx.mask(m, probs[key])
                    dp = ndimage.distance_transform_edt(~pred) if pred.any() else np.full(ref.shape, 1e9)
                    fp, fn = pred & ~ref, ref & ~pred
                    near_ref, near_pred = dref[key] <= a.tol, dp <= a.tol
                    c = dict(TP=int((pred & ref).sum()), FP_boundary=int((fp & near_ref).sum()),
                             FP_spurious=int((fp & ~near_ref).sum()), FN_boundary=int((fn & near_pred).sum()),
                             FN_missed=int((fn & ~near_pred).sum()))
                    pl, n = ndimage.label(pred, EIGHT)
                    if n:
                        hit = np.bincount(pl[near_ref & pred], minlength=n + 1)[1:]
                        c["spurious_components"] = int((hit == 0).sum())
                    else:
                        c["spurious_components"] = 0
                    s = 2 * c["TP"] + (fp.sum()) + (fn.sum())
                    tp_tol = (pred & near_ref).sum() / max(pred.sum(), 1)
                    tr_tol = (ref & near_pred).sum() / max(ref.sum(), 1)
                    per_img.append(dict(dataset=ds, method=m["name"], seed=ctx.seed(run), image=key, group=group,
                                        dice=2 * c["TP"] / s if s else 1.0,
                                        tol_f1=2 * tp_tol * tr_tol / (tp_tol + tr_tol) if tp_tol + tr_tol else 0.0, **c))
                    for k2 in tot:
                        tot[k2] += c[k2]
                anat.append(dict(dataset=ds, method=m["name"], seed=ctx.seed(run), **tot))
            print(f"[{ds}] {m['name']} done", flush=True)
    write_csv(out / "per_image_scores.csv", per_img)
    write_csv(out / "image_properties.csv", props)
    write_csv(out / "error_anatomy.csv", anat)

    # ---------------------------------------------------------------- anatomy table + figure
    dsets = [d for d in a.datasets if any(r["dataset"] == d for r in anat)]
    rows = []
    for ds in dsets:
        for m in ctx.methods:
            rr = [r for r in anat if r["dataset"] == ds and r["method"] == m["name"]]
            if not rr:
                continue
            fp = np.mean([r["FP_boundary"] + r["FP_spurious"] for r in rr])
            fn = np.mean([r["FN_boundary"] + r["FN_missed"] for r in rr])
            rows.append([DATASET_LABEL[ds], ctx.label(m),
                         f"{np.mean([r['FP_boundary'] for r in rr]) / max(fp, 1) * 100:.0f} %",
                         f"{np.mean([r['FN_boundary'] for r in rr]) / max(fn, 1) * 100:.0f} %",
                         f"{np.mean([r['FP_spurious'] for r in rr]):,.0f}", f"{np.mean([r['FN_missed'] for r in rr]):,.0f}",
                         f"{np.mean([r['spurious_components'] for r in rr]):.0f}"])
    md = md_table(["Test set", "Method", "FP that are boundary", "FN that are boundary", "Spurious FP px",
                   "Missed-crack FN px", "Spurious pieces"], rows)
    md += (f"\n\nBoundary = within {a.tol:g} px of the other mask, i.e. a width/edge disagreement rather than a wrong "
           "or missed crack. Pixel counts summed over the test set, mean over seeds.\n")
    (out / "error_anatomy.md").write_text(md, encoding="utf-8")
    print(md)

    plt = plt_setup()
    fig, axs = plt.subplots(1, len(dsets), figsize=(7.16, 2.4), squeeze=False)
    parts = (("FP_boundary", "FP boundary", "#fcbba1"), ("FP_spurious", "FP spurious", "#de2d26"),
             ("FN_boundary", "FN boundary", "#c6dbef"), ("FN_missed", "FN missed", "#3182bd"))
    for ax, ds in zip(axs[0], dsets):
        ms = [m for m in ctx.methods if any(r["dataset"] == ds and r["method"] == m["name"] for r in anat)]
        tp_ref = {m["name"]: np.mean([r["TP"] + r["FN_boundary"] + r["FN_missed"] for r in anat
                                      if r["dataset"] == ds and r["method"] == m["name"]]) for m in ms}
        bottom = np.zeros(len(ms))
        for key, lab, col in parts:
            v = np.array([np.mean([r[key] for r in anat if r["dataset"] == ds and r["method"] == m["name"]])
                          / tp_ref[m["name"]] * 100 for m in ms])
            ax.bar(range(len(ms)), v, bottom=bottom, color=col, label=lab, width=0.7)
            bottom += v
        ax.set_xticks(range(len(ms)), [ctx.label(m).replace(" + ", "\n+ ") for m in ms],
                      rotation=60, ha="right", fontsize=5.5)
        ax.set_title(DATASET_LABEL[ds])
    axs[0, 0].set_ylabel("error pixels per 100 annotated pixels")
    axs[0, -1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, out / "fig_error_anatomy")

    # ---------------------------------------------------------------- subgroups
    sub, sub_rows = [], []
    for ds in dsets:
        score = "dice" if ds == "deepcrack" else "tol_f1"
        pp = {r["image"]: r for r in props if r["dataset"] == ds}
        for key, plabel in PROPS:
            vals = np.array([pp[k][key] for k in pp], float)
            keys = np.array(list(pp))
            ok = ~np.isnan(vals)
            if ok.sum() < 6:
                continue
            cuts = np.percentile(vals[ok], [100 / 3, 200 / 3])
            terc = np.digitize(vals, cuts)
            for m in ctx.methods:
                rr = [r for r in per_img if r["dataset"] == ds and r["method"] == m["name"]]
                if not rr:
                    continue
                img_score = {}
                for r in rr:
                    img_score.setdefault(r["image"], []).append(r[score])
                s = np.array([np.mean(img_score[k]) for k in keys])
                t_means = [float(s[ok & (terc == t)].mean()) for t in range(3)]
                rho = spearmanr(vals[ok], s[ok]).correlation
                sub.append(dict(dataset=ds, property=key, method=m["name"], score=score, low=t_means[0],
                                mid=t_means[1], high=t_means[2], spearman=rho, cut1=cuts[0], cut2=cuts[1]))
                sub_rows.append([DATASET_LABEL[ds], plabel, ctx.label(m), f"{cuts[0]:.1f} / {cuts[1]:.1f}",
                                 *[f"{100 * v:.1f}" for v in t_means], f"{rho:+.2f}"])
    write_csv(out / "subgroups.csv", sub)
    md = md_table(["Test set", "Property", "Method", "Tercile cuts", "Low", "Mid", "High", "Spearman rho"], sub_rows)
    md += ("\n\nScore = Dice on DeepCrack, tolerance-F1 (2 px) on the fresh sets, per image, seed mean, frozen thresholds. "
           "Terciles are computed from the photo and the annotation only. Descriptive: nothing is tuned on these.\n")
    (out / "subgroups.md").write_text(md, encoding="utf-8")
    print(md)

    fig, axs = plt.subplots(len(dsets), len(PROPS), figsize=(7.16, 1.5 * len(dsets) + 0.4), squeeze=False)
    for i, ds in enumerate(dsets):
        for j, (key, plabel) in enumerate(PROPS):
            ax = axs[i, j]
            for m in ctx.methods:
                r = next((r for r in sub if r["dataset"] == ds and r["property"] == key and r["method"] == m["name"]), None)
                if r:
                    ax.plot([0, 1, 2], [100 * r["low"], 100 * r["mid"], 100 * r["high"]], marker="o", ms=2.5, lw=1,
                            color=ctx.color(m), label=ctx.label(m))
            ax.set_xticks([0, 1, 2], ["low", "mid", "high"])
            if i == 0:
                ax.set_title(plabel, fontsize=6.5)
            if j == 0:
                ax.set_ylabel(DATASET_LABEL[ds] + ("\nDice" if ds == "deepcrack" else "\ntol-F1"), fontsize=6.5)
    axs[0, 0].legend(frameon=False, fontsize=5, loc="best")
    fig.tight_layout()
    save(fig, out / "fig_subgroups")


if __name__ == "__main__":
    main()

"""Success/failure galleries with probability and seed-uncertainty maps, and a check of whether the
uncertainty points at the errors (Qualitative evaluation + interpretability evidence).

    python ev_gallery.py --data D --manifest M [--v2 V2] [--seed 42]

For each test set, images are picked by fixed rules from the PRIMARY v3 method's per-image score
(Dice on DeepCrack, tolerance-F1 on the fresh sets; seed --seed):
    2 best, 1 median, 3 worst
Columns: photo | annotation | v2 baseline errors | v3 errors | v3 probability | v3 seed disagreement
(errors: white = correct, red = false positive, blue = missed; fresh sets use a 2 px tolerance).
Seed disagreement = standard deviation of the probability across the primary method's seeds.
Writes results_v3/evidence/gallery/:
    fig_gallery_<set>.png/.pdf, picks_<set>.csv
    uncertainty.md / .csv : AUROC of seed disagreement (and of closeness to the threshold) for telling
                            wrong pixels from right ones, and the share of all error pixels that lie in
                            the 5 % most uncertain pixels. Pixels further than 10 px from both the
                            annotation and the prediction are left out (trivial background).
"""
import numpy as np
from scipy import ndimage

from ev_common import DATASET_LABEL, Ctx, base_parser, md_table, plt_setup, save
from evaluation import write_csv
from make_qualitative import gt_panel, panel


def auroc(he, ho):
    """AUROC from two histograms over integer scores 0..255 (errors, correct pixels)."""
    he, ho = he.astype(float), ho.astype(float)
    if he.sum() == 0 or ho.sum() == 0:
        return np.nan
    # P(score_err > score_ok) + 0.5 P(equal)
    cum_ok = np.cumsum(ho) - ho
    return float((he * (cum_ok + 0.5 * ho)).sum() / (he.sum() * ho.sum()))


def main():
    p = base_parser(__doc__)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    ctx = Ctx(a)
    out = ctx.out / "gallery"
    out.mkdir(parents=True, exist_ok=True)
    by = {m["name"]: m for m in ctx.frozen["methods"]}
    prim = by[ctx.primary]
    base = by["v2 Baseline"]
    plt = plt_setup()
    unc_rows = []

    for ds in a.datasets:
        refs = ctx.refs(ds)
        if not refs:
            continue
        p_runs = ctx.runs_with_maps(prim, ds)
        b_runs = ctx.runs_with_maps(base, ds)
        if not p_runs or not b_runs:
            print(f"[{ds}] maps missing for primary or baseline, skipping")
            continue
        fresh = ds != "deepcrack"
        pick_run = next((r for r in p_runs if ctx.seed(r) == a.seed), p_runs[0])
        base_run = next((r for r in b_runs if ctx.seed(r) == a.seed), b_runs[0])
        P = {r: ctx.load_probs(prim, r, ds) for r in p_runs}
        B = ctx.load_probs(base, base_run, ds)

        # ------------------------------------------------ per-image score and uncertainty
        scores = []
        hist = {name: (np.zeros(256, int), np.zeros(256, int)) for name in ("seed_std", "margin")}
        for key, (_, ref) in refs.items():
            pred = ctx.mask(prim, P[pick_run][key])
            if fresh:
                dr = ndimage.distance_transform_edt(~ref)
                dp = ndimage.distance_transform_edt(~pred) if pred.any() else np.full(ref.shape, 1e9)
                pr = (dr[pred] <= 2).mean() if pred.any() else 0.0
                rc = (dp[ref] <= 2).mean() if ref.any() else 0.0
                s = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
            else:
                inter = (pred & ref).sum()
                s = 2 * inter / max(pred.sum() + ref.sum(), 1)
            scores.append((s, key))
            stack = np.stack([P[r][key].astype(np.float32) / 255 for r in p_runs])
            std = np.clip(np.round(stack.std(0) * 2 * 255), 0, 255).astype(int)  # std <= 0.5, scaled to 0..255
            margin = np.clip(np.round((1 - np.abs(P[pick_run][key] / 255 - prim["threshold"]) /
                                       max(prim["threshold"], 1 - prim["threshold"])) * 255), 0, 255).astype(int)
            err = pred ^ ref
            band = ndimage.binary_dilation(ref | pred, iterations=10)
            for name, sc in (("seed_std", std), ("margin", margin)):
                he = np.bincount(sc[band & err], minlength=256)
                ho = np.bincount(sc[band & ~err], minlength=256)
                hist[name][0][:] += he
                hist[name][1][:] += ho
        for name, (he, ho) in hist.items():
            if name == "seed_std" and len(p_runs) < 2:
                continue
            allh = he + ho
            cut = np.searchsorted(np.cumsum(allh[::-1]), 0.05 * allh.sum())
            top_level = 255 - cut
            share = he[top_level:].sum() / max(he.sum(), 1)
            a_val = auroc(he, ho)
            unc_rows.append(dict(dataset=ds, method=prim["name"], signal=name, seeds=len(p_runs), auroc=a_val,
                                 error_share_in_top5pct=share, error_pixels=int(he.sum()), band_pixels=int(allh.sum())))

        # ------------------------------------------------ picks
        scores.sort()
        n = len(scores)
        picks = [(scores[-1], "best"), (scores[-2], "2nd best"), (scores[n // 2], "median"),
                 (scores[2], "3rd worst"), (scores[1], "2nd worst"), (scores[0], "worst")]
        rows = []
        for (s, key), why in picks:
            _, ref = refs[key]
            rgb = ctx.rgb(ds, key).astype(np.float32)
            stack = np.stack([P[r][key].astype(np.float32) / 255 for r in p_runs])
            v2m, v3m = ctx.mask(base, B[key]), ctx.mask(prim, P[pick_run][key])
            rows.append(dict(key=key, why=why, score=s, rgb=rgb, ref=ref, v2=v2m, v3=v3m,
                             prob=P[pick_run][key] / 255.0, std=stack.std(0)))
        write_csv(out / f"picks_{ds}.csv", [dict(image=r["key"], why=r["why"],
                                                  score=round(float(r["score"]), 4)) for r in rows])
        h, w = rows[0]["rgb"].shape[:2]
        heads = ["Photo", "Annotation", "Baseline U-Net errors", "ResNet-34 U-Net errors", "ResNet-34 U-Net probability",
                 "ResNet-34 U-Net seed disagreement"]
        fig, axs = plt.subplots(len(rows), 6, figsize=(7.16, 7.16 / 6 * h / w * len(rows) + 0.5), squeeze=False)
        vmax = max(0.05, max(float(r["std"].max()) for r in rows))
        for i, r in enumerate(rows):
            imgs = [r["rgb"] / 255, gt_panel(r["rgb"], r["ref"]), panel(r["rgb"], r["v2"], r["ref"], fresh),
                    panel(r["rgb"], r["v3"], r["ref"], fresh)]
            for j, im in enumerate(imgs):
                axs[i, j].imshow(im, interpolation="nearest")
            axs[i, 4].imshow(r["prob"], cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            axs[i, 5].imshow(r["std"], cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest")
            for j in range(6):
                axs[i, j].set_xticks([])
                axs[i, j].set_yticks([])
                if i == 0:
                    axs[i, j].set_title(heads[j], fontsize=6.5)
            axs[i, 0].set_ylabel(f"{r['why']}\n{100 * r['score']:.1f}", fontsize=6, rotation=0, labelpad=18, va="center")
        fig.suptitle(f"{DATASET_LABEL[ds]}: {ctx.label(prim)}, seed {ctx.seed(pick_run)} "
                     f"({'tol-F1' if fresh else 'Dice'} at left)", fontsize=7, y=0.995)
        fig.subplots_adjust(left=0.07, right=0.995, top=0.95, bottom=0.01, wspace=0.03, hspace=0.05)
        save(fig, out / f"fig_gallery_{ds}")
        print(f"[{ds}] picks: " + ", ".join(f"{r['why']}={r['key']} ({100 * r['score']:.1f})" for r in rows))

    write_csv(out / "uncertainty.csv", unc_rows)
    md = md_table(["Test set", "Signal", "Seeds", "AUROC error vs correct", "Error pixels in top-5 % uncertain"],
                  [[DATASET_LABEL[r["dataset"]], {"seed_std": "seed disagreement (std)",
                                                   "margin": "closeness to threshold"}[r["signal"]], r["seeds"],
                    f"{r['auroc']:.3f}", f"{100 * r['error_share_in_top5pct']:.1f} %"] for r in unc_rows])
    md += ("\n\nPixels within 10 px of the annotation or the prediction. AUROC 0.5 = uncertainty says nothing about "
           "errors; 1.0 = it marks every error. Primary v3 method.\n")
    (out / "uncertainty.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

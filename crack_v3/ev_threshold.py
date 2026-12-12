"""Threshold sensitivity, equal-FP trade-off curves and calibration, on DeepCrack VALIDATION only.

    python ev_threshold.py --data D --manifest M [--v2 V2] [--methods all]

Uses the saved validation maps (probs_validation[_tta].npz). Nothing here changes a frozen choice;
it shows how robust each frozen operating point is and how the models compare at EVERY
false-positive rate, not only at the matched one.
Writes results_v3/evidence/threshold/:
    fig_threshold_val.png/.pdf    (a) mean Dice vs threshold, frozen threshold marked
                                  (b) mean Dice vs pixel FP rate, (c) pooled recall vs FP rate (log x);
                                  dashed line = the reference FP rate all methods are matched to
    fig_topology_vs_fp.png/.pdf   clDice and gap-tolerant merges at 5 fixed FP rates (seed mean ± sd)
    fig_calibration_val.png/.pdf  reliability diagram (pixel level) with ECE
    sweep_val.csv, topology_vs_fp.csv, calibration_val.csv, robustness.md
                                  robustness.md: Dice at the frozen threshold and the Dice range when the
                                  threshold moves by +-25 % (how flat the optimum is)
Methods that use morphological closing are skipped in the threshold sweep (closing is not monotone).
"""
import numpy as np

from common import image_metrics, skeleton
from ev_common import Ctx, base_parser, md_table, plt_setup, save
from evaluation import write_csv

FP_LEVELS = (0.0025, 0.005, 0.00827, 0.0125, 0.02)


def histograms(probs, refs):
    """per image: (pos_hist[256], neg_hist[256])"""
    out = {}
    for k, (_, ref) in refs.items():
        q = probs[k]
        out[k] = (np.bincount(q[ref], minlength=256), np.bincount(q[~ref], minlength=256))
    return out


def curves(hists):
    """For every integer level L (mask = q >= L): mean Dice, pooled FP rate, pooled recall."""
    dices, TP, FP, POS, NEG = [], 0, 0, 0, 0
    for pos, neg in hists.values():
        tp = np.cumsum(pos[::-1])[::-1]  # pixels with q >= L
        fp = np.cumsum(neg[::-1])[::-1]
        fn = pos.sum() - tp
        d = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 1.0)
        dices.append(d)
        TP, FP, POS, NEG = TP + tp, FP + fp, POS + pos.sum(), NEG + neg.sum()
    return np.mean(dices, 0), FP / max(NEG, 1), TP / max(POS, 1)


def level(t):
    """integer level used by mask = q/255 >= t - 1e-9"""
    return int(np.ceil((t - 1e-9) * 255 - 1e-6))


def main():
    a = base_parser(__doc__).parse_args()
    ctx = Ctx(a)
    out = ctx.out / "threshold"
    out.mkdir(parents=True, exist_ok=True)
    refs = ctx.refs("validation")
    methods = [m for m in ctx.usable("validation") if not m.get("kernel")]
    ref_fp = ctx.frozen["reference_fp_rate"]
    t_axis = np.arange(256) / 255.0

    sweep, res, topo, calib = [], {}, [], {}
    for m in methods:
        per_seed = []
        cal_pos, cal_tot = np.zeros(256), np.zeros(256)
        for run in ctx.runs_with_maps(m, "validation"):
            probs = ctx.load_probs(m, run, "validation")
            h = histograms(probs, refs)
            d, fpr, rec = curves(h)
            per_seed.append((d, fpr, rec))
            for pos, neg in h.values():
                cal_pos += pos
                cal_tot += pos + neg
            for L in range(256):
                sweep.append(dict(method=m["name"], seed=ctx.seed(run), level=L, threshold=L / 255,
                                  mean_dice=d[L], fp_rate=fpr[L], recall=rec[L]))
            # topology at fixed FP rates (threshold found on this seed's validation curve)
            for target in FP_LEVELS:
                L = int(np.argmin(np.abs(fpr - target)))
                mets = [image_metrics(probs[k] >= L, ref) for k, (_, ref) in refs.items()]
                topo.append(dict(method=m["name"], seed=ctx.seed(run), target_fp=target, level=L, fp_rate=fpr[L],
                                 mean_dice=np.mean([x["dice"] for x in mets]),
                                 mean_cldice=np.mean([x["cldice"] for x in mets]),
                                 merges_tol=sum(x["merged_pred_tol"] for x in mets),
                                 missed=sum(x["missed"] for x in mets),
                                 fragmented=sum(x["fragmented"] for x in mets)))
            print(f"{m['name']} {run}: swept", flush=True)
        res[m["name"]] = per_seed
        calib[m["name"]] = (cal_pos, cal_tot)

    write_csv(out / "sweep_val.csv", sweep)
    write_csv(out / "topology_vs_fp.csv", topo)

    plt = plt_setup()
    # ---------------------------------------------------------------- sweep figure
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3))
    rob = []
    for m in methods:
        d = np.mean([s[0] for s in res[m["name"]]], 0)
        fpr = np.mean([s[1] for s in res[m["name"]]], 0)
        rec = np.mean([s[2] for s in res[m["name"]]], 0)
        c, lab = ctx.color(m), ctx.label(m)
        axs[0].plot(t_axis, d, color=c, lw=1.1, label=lab)
        L = level(m["threshold"])
        axs[0].plot(m["threshold"], d[L], "o", color=c, ms=3.5, mec="white", mew=0.5)
        ok = fpr > 0
        axs[1].plot(fpr[ok] * 100, d[ok], color=c, lw=1.1)
        axs[2].plot(fpr[ok] * 100, rec[ok], color=c, lw=1.1)
        lo, hi = level(m["threshold"] * 0.75), level(min(m["threshold"] * 1.25, 1.0))
        rob.append([lab, f"{m['threshold']:.3f}", f"{100 * d[L]:.2f}", f"{100 * d[lo:hi + 1].min():.2f}-"
                    f"{100 * d[lo:hi + 1].max():.2f}", f"{100 * d.max():.2f} @ {t_axis[int(np.argmax(d))]:.3f}",
                    f"{100 * fpr[L]:.3f}"])
    axs[0].set(xlabel="threshold", ylabel="mean Dice (validation)", title="(a) threshold sensitivity")
    axs[1].set(xlabel="pixel FP rate (%)", ylabel="mean Dice", title="(b) Dice at equal FP rate", xlim=(0, 3))
    axs[2].set(xlabel="pixel FP rate (%, log)", ylabel="pooled recall", title="(c) recall vs FP rate", xscale="log",
               xlim=(0.05, 10))
    for ax in axs[1:]:
        ax.axvline(ref_fp * 100, color="k", ls="--", lw=0.7)
    axs[0].set_ylim(0.3, None)
    axs[1].set_ylim(0.5, None)
    axs[0].legend(frameon=False, loc="lower center", fontsize=6)
    fig.tight_layout()
    save(fig, out / "fig_threshold_val")
    md = md_table(["Method", "Frozen threshold", "Val Dice at it", "Dice range, threshold ±25 %",
                   "Best possible val Dice @ threshold", "Val FP % at it"], rob)
    md += ("\n\nValidation only (50 images, seed mean). 'Best possible' is NOT used for any choice: the frozen "
           "thresholds match the v2 baseline's FP rate; this shows how much Dice that equal-FP rule costs or gains.\n")

    # ---------------------------------------------------------------- topology vs FP
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.1))
    for m in methods:
        tt = [r for r in topo if r["method"] == m["name"]]
        for ax, key in zip(axs, ("mean_cldice", "merges_tol", "missed")):
            mu = [np.mean([r[key] for r in tt if r["target_fp"] == f]) for f in FP_LEVELS]
            sd = [np.std([r[key] for r in tt if r["target_fp"] == f]) for f in FP_LEVELS]
            ax.errorbar(np.array(FP_LEVELS) * 100, mu, yerr=sd, color=ctx.color(m), lw=1, ms=3, marker="o",
                        capsize=1.5, label=ctx.label(m))
    for ax, t in zip(axs, ("clDice (validation)", "gap-tolerant merges (50 images)", "missed reference components")):
        ax.set(xlabel="pixel FP rate (%)", title=t)
        ax.axvline(ref_fp * 100, color="k", ls="--", lw=0.7)
    axs[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, out / "fig_topology_vs_fp")

    # ---------------------------------------------------------------- calibration
    edges = np.linspace(0, 256, 16).astype(int)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8)
    cal_rows, ece_rows = [], []
    for m in methods:
        pos, tot = calib[m["name"]]
        conf, acc, w = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            n = tot[lo:hi].sum()
            if n == 0:
                continue
            mean_p = (np.arange(lo, hi) / 255.0 * tot[lo:hi]).sum() / n
            conf.append(mean_p)
            acc.append(pos[lo:hi].sum() / n)
            w.append(n)
            cal_rows.append(dict(method=m["name"], bin_low=lo / 255, bin_high=hi / 255, pixels=int(n),
                                 mean_prob=mean_p, crack_fraction=pos[lo:hi].sum() / n))
        w = np.array(w) / np.sum(w)
        ece = float(np.sum(w * np.abs(np.array(conf) - np.array(acc))))
        mask = tot > 0
        # ECE on crack-relevant pixels only (prob >= 0.02) is more informative because 98 % of pixels are background
        ece_rows.append([ctx.label(m), f"{100 * ece:.2f}", f"{m['threshold']:.3f}"])
        ax.plot(conf, acc, marker="o", ms=2.5, lw=1, color=ctx.color(m), label=f"{ctx.label(m)} (ECE {100 * ece:.2f}%)")
    ax.set(xlabel="predicted crack probability", ylabel="observed crack fraction", title="Calibration on validation (pixels)")
    ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    fig.tight_layout()
    save(fig, out / "fig_calibration_val")
    write_csv(out / "calibration_val.csv", cal_rows)
    md += "\n\n" + md_table(["Method", "ECE (15 bins, all pixels)", "Frozen threshold"], ece_rows)
    md += ("\n\nA low frozen threshold (e.g. 0.07-0.15 for v3) means the network's probabilities are not calibrated "
           "for crack pixels; the equal-FP rule corrects for this, a fixed 0.5 cut-off would not.\n")
    tbl = [[ctx.label(r["method"]), f"{100 * r['target_fp']:.2f}"] for r in topo]
    (out / "robustness.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

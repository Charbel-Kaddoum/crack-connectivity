"""Choose every threshold and the closing settings on VALIDATION only, then freeze them.

    python select_operating_points.py --data D --manifest M

Rules (written before any test prediction exists):
  1. Each arm's own threshold = the one with the best validation Dice (seed mean),
     searched over 0.30 ... 0.90 in steps of 0.05.
  2. Reference false-positive rate = the baseline's validation FP rate at its threshold.
  3. Matched comparison (the professor's "equal false-positive rate" control):
     closing with 3x3, 5x5, 7x7 ellipses on the baseline, and the soft-clDice model,
     each get the threshold (0.20 ... 0.98, step 0.01) whose validation FP rate is
     closest to the reference rate.
Outputs in results/: frozen_config.json, val_sweep.csv, val_selected.csv, val_curves.png
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import load_manifest
from evaluation import arm_runs, dump, fp_rate, load_probs, load_refs, score, summarize, write_csv
from sites import continuity_sites

COARSE = [round(t, 2) for t in np.arange(0.30, 0.901, 0.05)]
FINE = [round(t, 2) for t in np.arange(0.20, 0.981, 0.01)]
KERNELS = (3, 5, 7)


def seed_mean(summ, method, key):
    return float(np.mean([s[key] for s in summ if s["method"] == method]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "frozen_config.json").exists():
        raise SystemExit("results/frozen_config.json already exists. Delete it only if you have not scored the test set.")

    chosen = json.loads((a.runs / "chosen_weight.json").read_text())["chosen_weight"]
    soft_arm = f"cldice_w{chosen:g}"
    arms = arm_runs(a.runs)
    rows = load_manifest(a.manifest)["validation"]
    refs = load_refs(a.data, rows)
    vsites = {}
    for key, (group, ref, _) in refs.items():
        for i, s in enumerate(continuity_sites(ref)):
            vsites.setdefault(key, []).append(dict(s, site=f"{key}_{i}"))
    print(f"{len(refs)} validation images, {sum(map(len, vsites.values()))} automatic continuity sites")

    probs = {(arm, seed): load_probs(d, "validation") for arm, seeds in arms.items() for seed, d in seeds.items()}

    # 1. coarse sweep with full metrics (for curves and for each arm's own threshold)
    sweep = []
    variants = [(arm, 0) for arm in arms] + [("baseline", k) for k in KERNELS]
    for arm, kernel in variants:
        for t in COARSE:
            for seed in arms[arm]:
                name = f"{arm}|k{kernel}|t{t}"
                r, e = score(name, seed, probs[arm, seed], refs, t, kernel, vsites)
                for s in summarize(r, e):
                    sweep.append(dict(s, arm=arm, kernel=kernel, threshold=t))
        print(f"swept {arm} closing={kernel}", flush=True)
    write_csv(a.out / "val_sweep.csv", sweep)

    def best_t(arm):
        means = {t: np.mean([s["mean_dice"] for s in sweep if s["arm"] == arm and s["kernel"] == 0
                             and s["threshold"] == t]) for t in COARSE}
        t = max(means, key=means.get)
        if t in (COARSE[0], COARSE[-1]):
            print(f"NOTE: best threshold for {arm} is at the edge of the range ({t}).")
        return t, float(means[t])

    t_base, d_base = best_t("baseline")
    t_soft, d_soft = best_t(soft_arm)
    ref_fp = float(np.mean([fp_rate(probs["baseline", s], refs, t_base) for s in arms["baseline"]]))
    print(f"baseline threshold {t_base} (val Dice {d_base:.4f}); reference FP rate {ref_fp:.5f}")

    # 2. matched-FP thresholds on a fine grid (FP counts only, so this is fast)
    def matched(arm, kernel):
        rates = {t: float(np.mean([fp_rate(probs[arm, s], refs, t, kernel) for s in arms[arm]])) for t in FINE}
        t = min(rates, key=lambda t: abs(rates[t] - ref_fp))
        return t, rates[t]

    methods = [dict(name="Baseline", arm="baseline", threshold=t_base, kernel=0, rule="best validation Dice")]
    for k in KERNELS:
        t, r = matched("baseline", k)
        methods.append(dict(name=f"Closing {k}x{k} (matched FP)", arm="baseline", threshold=t, kernel=k,
                            rule="validation FP rate matched to baseline", val_fp_rate=r))
    methods.append(dict(name="Closing 3x3 (same threshold)", arm="baseline", threshold=t_base, kernel=3,
                        rule="November protocol: baseline threshold, then closing"))
    t, r = matched(soft_arm, 0)
    methods.append(dict(name="soft-clDice (matched FP)", arm=soft_arm, threshold=t, kernel=0,
                        rule="validation FP rate matched to baseline", val_fp_rate=r))
    methods.append(dict(name="soft-clDice (own threshold)", arm=soft_arm, threshold=t_soft, kernel=0,
                        rule="best validation Dice"))

    # 3. full validation metrics at the frozen operating points
    allr, alle = [], []
    for m in methods:
        for seed in arms[m["arm"]]:
            r, e = score(m["name"], seed, probs[m["arm"], seed], refs, m["threshold"], m["kernel"], vsites)
            allr += r
            alle += e
    summ = summarize(allr, alle)
    write_csv(a.out / "val_selected.csv", summ)
    for m in methods:
        print(f"{m['name']:32s} t={m['threshold']:.2f}  Dice {seed_mean(summ, m['name'], 'mean_dice'):.4f}  "
              f"FP rate {seed_mean(summ, m['name'], 'fp_rate'):.5f}  "
              f"continuous {seed_mean(summ, m['name'], 'continuity_continuous'):.1f}/"
              f"{seed_mean(summ, m['name'], 'continuity_sites'):.0f}  "
              f"merged(tol) {seed_mean(summ, m['name'], 'total_merged_pred_tol'):.1f}")

    config = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                  chosen_soft_weight=chosen, soft_arm=soft_arm, seeds={k: sorted(v) for k, v in arms.items()},
                  reference_fp_rate=ref_fp, methods=methods,
                  note="All choices made on validation. The test set had not been predicted.")
    dump(a.out / "frozen_config.json", config)
    plot(sweep, soft_arm, ref_fp, a.out / "val_curves.png")
    print(f"Frozen: {a.out / 'frozen_config.json'}")


def plot(sweep, soft_arm, ref_fp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = [("baseline", 0, "Baseline"), ("baseline", 3, "Closing 3x3"), ("baseline", 5, "Closing 5x5"),
            ("baseline", 7, "Closing 7x7"), (soft_arm, 0, "soft-clDice")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for arm, k, label in fams:
        pts = []
        for t in COARSE:
            ss = [s for s in sweep if s["arm"] == arm and s["kernel"] == k and s["threshold"] == t]
            if ss:
                pts.append((t, *(np.mean([s[key] for s in ss]) for key in
                                 ("fp_rate", "mean_dice", "continuity_continuous", "continuity_sites",
                                  "total_merged_pred_tol"))))
        if not pts:
            continue
        t, fp, dice, cont, nsite, merged = map(np.array, zip(*pts))
        axes[0].plot(t, dice, marker="o", label=label)
        axes[1].plot(fp * 100, cont / np.maximum(nsite, 1) * 100, marker="o", label=label)
        axes[2].plot(fp * 100, merged, marker="o", label=label)
    axes[0].set(xlabel="threshold", ylabel="mean image Dice", title="Validation Dice")
    axes[1].set(xlabel="false-positive rate (%)", ylabel="continuous paths (%)", title="Continuity vs FP rate")
    axes[2].set(xlabel="false-positive rate (%)", ylabel="merged predicted components (tolerant)",
                title="Whole-image bridges vs FP rate")
    for ax in axes[1:]:
        ax.axvline(ref_fp * 100, color="gray", ls="--", lw=1)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()

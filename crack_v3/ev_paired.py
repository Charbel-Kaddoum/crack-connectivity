"""Paired comparisons between ANY two methods (ablations, TTA effect, pretraining effect), with
group-bootstrap 95 % intervals. Uses only the existing per-image score files.

    python ev_paired.py

Reads results_v3/test/per_image.csv and results_v3/fresh_<name>/per_image.csv (written by
evaluate_v3_test.py / evaluate_fresh.py with frozen_v3.json, so they hold every method).
Per image the score is averaged over each method's seeds, then B - A is bootstrapped over filename
groups (10,000 draws, same procedure as paired.csv). Writes results_v3/evidence/paired/:
    paired_ablations.csv / .md, fig_paired_ablations.png/.pdf
Note: 1-seed arms (SkelRecall, affinity) carry seed noise that the interval does not include.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from ev_common import DATASET_LABEL, group_bootstrap, md_table, plt_setup, save, SHORT

PAIRS = [  # (A, B, question)
    ("v2 Baseline", "v3 r34 4-view", "ResNet-34 U-Net vs Baseline U-Net"),
    ("v3 r34", "v3 r34 4-view", "4-view test-time averaging"),
    ("v3 r34", "v3 r34_srec", "+ Skeleton Recall loss (1 seed)"),
    ("v3 r34_srec", "v3 r34_srec_aff", "+ affinity head (1 seed)"),
    ("v3 r34 4-view", "v3 ext_r34 4-view", "+ external pretraining (post hoc)"),
    ("v2 Baseline", "v2 soft-clDice (matched FP)", "Baseline U-Net: + soft-clDice"),
    ("v2 Baseline", "v2 Closing 7x7 (matched FP)", "Baseline U-Net: + closing 7x7"),
]
METRICS = {"deepcrack": [("dice", "Dice", 100), ("cldice", "clDice", 100), ("merged_pred_tol", "merges/img", 1),
                         ("fragmented", "fragmented/img", 1), ("missed", "missed/img", 1)],
           "fresh": [("tol_f1", "tol-F1", 100), ("cldice", "clDice", 100), ("dice", "strict Dice", 100),
                     ("fragmented", "fragmented/img", 1), ("missed", "missed/img", 1)]}


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def per_image(rows, method, key):
    acc, groups = {}, {}
    for r in rows:
        if r["method"] == method:
            acc.setdefault(r["image"], []).append(float(r[key]))
            groups[r["image"]] = r["group"]
    return {k: np.mean(v) for k, v in acc.items()}, groups


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results_v3"))
    p.add_argument("--fresh", nargs="*", default=["crkwh100", "crackls315"])
    p.add_argument("--out", type=Path, default=Path("results_v3/evidence/paired"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sets = [("deepcrack", a.results / "test" / "per_image.csv")] + \
           [(f, a.results / f"fresh_{f}" / "per_image.csv") for f in a.fresh]
    out, md_rows = [], []
    for ds, path in sets:
        if not path.exists():
            print(f"skip {ds}: {path} missing")
            continue
        rows = load(path)
        have = {r["method"] for r in rows}
        for A, B, q in PAIRS:
            if A not in have or B not in have:
                continue
            row = dict(dataset=ds, A=A, B=B, question=q)
            cells = []
            for key, lab, sc in METRICS["deepcrack" if ds == "deepcrack" else "fresh"]:
                if key not in rows[0]:
                    continue
                va, groups = per_image(rows, A, key)
                vb, _ = per_image(rows, B, key)
                imgs = sorted(set(va) & set(vb))
                d = np.array([vb[i] - va[i] for i in imgs]) * sc
                mean, lo, hi = group_bootstrap(d, [groups[i] for i in imgs])
                row.update({f"{key}_diff": mean, f"{key}_lo": lo, f"{key}_hi": hi,
                            f"{key}_better_imgs": int((d > 0).sum()), f"{key}_worse_imgs": int((d < 0).sum())})
                star = "" if lo <= 0 <= hi else " *"
                cells.append(f"{lab} {mean:+.2f} [{lo:+.2f}, {hi:+.2f}]{star}")
            out.append(row)
            md_rows.append([DATASET_LABEL.get(ds, ds), q, "<br>".join(cells)])
            print(f"{ds:10s} {q:38s} " + " | ".join(cells))
    from evaluation import write_csv
    write_csv(a.out / "paired_ablations.csv", out)
    md = md_table(["Test set", "Comparison (B minus A)", "Difference [95 % group-bootstrap CI]"], md_rows)
    md += ("\n\n* = interval excludes 0. Per-image values averaged over seeds first. For counts (merges, fragmented, "
           "missed) a positive difference means MORE errors. 1-seed arms: the interval ignores seed noise.\n")
    (a.out / "paired_ablations.md").write_text(md, encoding="utf-8")

    plt = plt_setup()
    dsets = [d for d, _ in sets if any(r["dataset"] == d for r in out)]
    fig, axs = plt.subplots(1, len(dsets), figsize=(7.16, 2.3), squeeze=False, sharey=True)
    qs = [q for _, _, q in PAIRS]
    for ax, ds in zip(axs[0], dsets):
        key = "dice" if ds == "deepcrack" else "tol_f1"
        for i, q in enumerate(qs):
            r = next((r for r in out if r["dataset"] == ds and r["question"] == q), None)
            if not r:
                continue
            lo, hi, m = r[f"{key}_lo"], r[f"{key}_hi"], r[f"{key}_diff"]
            col = "#2ca02c" if lo > 0 else "#d62728" if hi < 0 else "#7f7f7f"
            ax.plot([lo, hi], [i, i], color=col, lw=1.5)
            ax.plot(m, i, "o", color=col, ms=3.5)
        ax.axvline(0, color="k", lw=0.6)
        ax.set(title=DATASET_LABEL.get(ds, ds), xlabel=("Dice" if key == "dice" else "tol-F1") + " difference (points)")
    axs[0, 0].set_yticks(range(len(qs)), qs)
    axs[0, 0].invert_yaxis()
    fig.tight_layout()
    save(fig, a.out / "fig_paired_ablations")
    print(md)


if __name__ == "__main__":
    main()

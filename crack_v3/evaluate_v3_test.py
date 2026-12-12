"""FOLLOW-UP test scoring for v3 on the DeepCrack test set (report it as a follow-up: this test
set was already used for the v2 study). Every setting comes from results_v3/frozen_v3.json.

    python evaluate_v3_test.py --data D --manifest M

Needs: predict_v3.py --split test (v3 maps), the v2 test maps in crack_v2/runs/*/probs_test.npz,
and crack_v2/sites/test_sites_frozen.json (the 343 continuity + 16 separation sites etc.).
Outputs in results_v3/test/: summary.csv (per seed), table.md (mean ± std over seeds),
paired.csv (group-bootstrap differences against the v2 Baseline), per_image.csv, per_site.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import load_manifest
from evaluation import load_probs, load_refs, score, sites_by_image, summarize, write_csv

KEYS = [("mean_dice", "Dice", 100), ("mean_cldice", "clDice", 100), ("pooled_precision", "Precision", 100),
        ("pooled_recall", "Recall", 100), ("fp_rate", "FP rate %", 100), ("total_missed", "Missed comps", 1),
        ("total_fragmented", "Fragmented", 1), ("total_merged_pred_tol", "Merges (gap-tol.)", 1),
        ("mean_betti0_error", "Betti-0 err", 1), ("continuity_continuous", "Paths continuous", 1),
        ("continuity_broken", "Paths broken", 1), ("continuity_endpoint_miss", "Path endpoint miss", 1),
        ("separation_separate", "Pairs separate", 1), ("separation_false_bridge", "Site bridges", 1),
        ("separation_endpoint_miss", "Pair endpoint miss", 1)]


def group_bootstrap(diff, groups, draws=10000, seed=2026):
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    sums = np.array([diff[groups == g].sum() for g in uniq])
    counts = np.array([(groups == g).sum() for g in uniq])
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(draws, len(uniq)))
    stats = sums[idx].sum(1) / counts[idx].sum(1)
    return float(diff.mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def run_dir(frozen, name, family, runs_v3):
    return (Path(frozen["v2_folder"]) / "runs" / name) if family == "v2" else (runs_v3 / name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs_v3"))
    p.add_argument("--frozen", type=Path, default=Path("results_v3/frozen_v3.json"))
    p.add_argument("--sites", type=Path, help="default: <v2 folder>/sites/test_sites_frozen.json")
    p.add_argument("--out", type=Path, default=Path("results_v3/test"))
    a = p.parse_args()
    frozen = json.loads(a.frozen.read_text())
    sites_path = a.sites or Path(frozen["v2_folder"]) / "sites" / "test_sites_frozen.json"
    sites = sites_by_image(json.loads(sites_path.read_text())["sites"])
    a.out.mkdir(parents=True, exist_ok=True)
    refs = load_refs(a.data, load_manifest(a.manifest)["test"])

    rows, events = [], []
    for m in frozen["methods"]:
        for i, name in enumerate(m["runs"]):
            probs = load_probs(run_dir(frozen, name, m["family"], a.runs), "test" + m.get("view", ""))
            seed = int(name.rsplit("_s", 1)[1])
            r, e = score(m["name"], seed, probs, refs, m["threshold"], m.get("kernel", 0), sites)
            rows += r
            events += e
        print(f"scored {m['name']}", flush=True)
    summ = summarize(rows, events)
    write_csv(a.out / "summary.csv", summ)
    write_csv(a.out / "per_image.csv", rows)
    write_csv(a.out / "per_site.csv", events)

    lines = ["| Method | " + " | ".join(k[1] for k in KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
    for m in frozen["methods"]:
        ss = [s for s in summ if s["method"] == m["name"]]
        cells = []
        for key, _, scale in KEYS:
            v = np.array([s[key] for s in ss], float) * scale
            fmt = "{:.2f}" if scale == 100 else "{:.1f}"
            cells.append(fmt.format(v.mean()) + (f" ± {v.std(ddof=1):.2f}" if len(v) > 1 else ""))
        star = " (primary)" if m.get("primary") else ""
        lines.append(f"| {m['name']}{star} | " + " | ".join(cells) + " |")
    n_sites = {k: sum(1 for v in sites.values() for s in v if s["kind"] == k) for k in ("continuity", "separation")}
    note = (f"\nDeepCrack test, {len(refs)} images, FOLLOW-UP (test set seen before). Mean ± std over seeds. "
            f"Sites: {n_sites['continuity']} continuity, {n_sites['separation']} separation. "
            f"All thresholds frozen on validation at FP rate {frozen['reference_fp_rate']:.5f}.\n")
    (a.out / "table.md").write_text("\n".join(lines) + note)
    print("\n".join(lines) + note)

    # paired differences against the v2 Baseline (per image, averaged over each method's seeds)
    def per_image(method, key):
        rr = [r for r in rows if r["method"] == method]
        imgs = sorted({r["image"] for r in rr})
        vals = {i: np.mean([r[key] for r in rr if r["image"] == i]) for i in imgs}
        groups = {r["image"]: r["group"] for r in rr}
        return imgs, np.array([vals[i] for i in imgs]), [groups[i] for i in imgs]

    paired = []
    imgs0, base_d, groups = per_image("v2 Baseline", "dice")
    _, base_c, _ = per_image("v2 Baseline", "cldice")
    for m in frozen["methods"]:
        if m["name"] == "v2 Baseline":
            continue
        _, d, _ = per_image(m["name"], "dice")
        _, c, _ = per_image(m["name"], "cldice")
        md, lo, hi = group_bootstrap(100 * (d - base_d), groups)
        mc, clo, chi = group_bootstrap(100 * (c - base_c), groups)
        paired.append(dict(method=m["name"], dice_diff=md, dice_ci_low=lo, dice_ci_high=hi,
                           cldice_diff=mc, cldice_ci_low=clo, cldice_ci_high=chi,
                           images_improved=int((d > base_d).sum()), images_worse=int((d < base_d).sum())))
        print(f"{m['name']:34s} Dice {md:+.2f} [{lo:+.2f}, {hi:+.2f}]  clDice {mc:+.2f} [{clo:+.2f}, {chi:+.2f}]"
              f"  better on {int((d > base_d).sum())}/{len(d)} images")
    write_csv(a.out / "paired.csv", paired)


if __name__ == "__main__":
    main()

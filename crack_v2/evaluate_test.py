"""Score the frozen methods on the TEST set once and write every table and figure.

    python evaluate_test.py --data D --manifest M

Needs: runs/*/probs_test.npz (from predict.py --split test), results/frozen_config.json,
sites/test_sites_frozen.json. Nothing here is tuned; every setting comes from the frozen files.
Outputs go to results/test/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from common import EIGHT, image_id, load_manifest, read_pair
from evaluation import (load_probs, load_refs, make_mask, score, sites_by_image, summarize, write_csv)

KEY_METRICS = [("mean_dice", "Dice", 100), ("mean_iou", "IoU", 100), ("pooled_precision", "Precision (pooled)", 100),
               ("pooled_recall", "Recall (pooled)", 100), ("mean_cldice", "clDice", 100),
               ("fp_rate", "FP rate %", 100), ("total_missed", "Missed comps", 1),
               ("total_fragmented", "Fragmented comps", 1), ("total_merged_pred", "Merged preds (strict)", 1),
               ("total_merged_pred_tol", "Merged preds (gap-tolerant)", 1), ("mean_betti0_error", "Betti-0 err", 1),
               ("mean_betti1_error", "Betti-1 err", 1), ("mean_abs_length_error", "|Length err| %", 100),
               ("continuity_continuous", "Paths continuous", 1), ("continuity_broken", "Paths broken", 1),
               ("continuity_endpoint_miss", "Paths endpoint missed", 1), ("separation_separate", "Pairs separate", 1),
               ("separation_false_bridge", "False bridges (sites)", 1),
               ("separation_endpoint_miss", "Pairs endpoint missed", 1)]


def mean_std(vals):
    vals = np.asarray(vals, float)
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0


def group_bootstrap(per_image_diff, groups, draws=10000, seed=2026):
    """95% interval of the mean per-image difference, resampling filename groups."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    sums = np.array([per_image_diff[groups == g].sum() for g in uniq])
    counts = np.array([(groups == g).sum() for g in uniq])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(draws, len(uniq)))
    stats = sums[idx].sum(1) / counts[idx].sum(1)
    return float(per_image_diff.mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def image_properties(data, rows):
    """Per test image: median crack width (px) and local brightness around the crack."""
    props = {}
    for r in rows:
        rgb, ref = read_pair(data, r)
        from common import skeleton
        sk = skeleton(ref)
        width = 2 * np.median(ndimage.distance_transform_edt(ref)[sk]) if sk.any() else 0.0
        band = ndimage.binary_dilation(ref, EIGHT, iterations=10) & ~ref
        gray = rgb.mean(axis=2)
        props[image_id(r)] = dict(width=float(width), brightness=float(gray[band].mean()) if band.any() else 0.0)
    return props


def overlay_figures(methods, probs, data, rows, sites, events, out_dir, limit=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    pick = [m for m in methods if m["name"] in ("Baseline", "Closing 3x3 (matched FP)", "soft-clDice (matched FP)")]
    seed = min(probs[pick[0]["arm"]])
    ev = {(e["method"], e["site"]): e["outcome"] for e in events if e["seed"] == seed}
    site_list = [s for ss in sites.values() for s in ss]
    bridges = [s for s in site_list if s["kind"] == "separation"
               and any(ev.get((m["name"], s["site"])) == "false_bridge" for m in pick)]
    differ = [s for s in site_list if s["kind"] == "continuity"
              and len({ev.get((m["name"], s["site"])) for m in pick}) > 1]
    rows_by = {image_id(r): r for r in rows}
    for label, chosen in (("false_bridges", bridges[:limit]), ("continuity_differs", differ[:limit])):
        for s in chosen:
            rgb, ref = read_pair(data, rows_by[s["image"]])
            sl = np.s_[s["y0"]:s["y1"], s["x0"]:s["x1"]]
            fig, axes = plt.subplots(1, 2 + len(pick), figsize=(3.2 * (2 + len(pick)), 3.4))
            axes[0].imshow(rgb[sl]); axes[0].set_title("photo", fontsize=9)
            axes[1].imshow(ref[sl], cmap="gray"); axes[1].set_title("reference", fontsize=9)
            for ax, m in zip(axes[2:], pick):
                pm = make_mask(probs[m["arm"]][seed][s["image"]], m["threshold"], m["kernel"])[sl]
                rr = ref[sl]
                col = np.zeros(pm.shape + (3,))
                col[pm & rr] = (1, 1, 1)          # correct crack: white
                col[pm & ~rr] = (1, 0.15, 0.15)   # false positive: red
                col[~pm & rr] = (0.2, 0.5, 1)     # missed crack: blue
                ax.imshow(col, interpolation="nearest")
                ax.set_title(f"{m['name']}\n{ev.get((m['name'], s['site']), '').replace('_', ' ')}", fontsize=8)
            for ax in axes:
                for px, py, c in ((s["ax"], s["ay"], "cyan"), (s["bx"], s["by"], "orange")):
                    ax.add_patch(plt.Circle((px - s["x0"], py - s["y0"]), s["radius"], fill=False, color=c, lw=1.2))
                ax.axis("off")
            fig.suptitle(f"{s['image']}  site {s['site']} ({s['kind']})  white=correct, red=false positive, blue=missed",
                         fontsize=9)
            fig.tight_layout()
            fig.savefig(out_dir / f"{label}_{s['site']}.png", dpi=130)
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--config", type=Path, default=Path("results/frozen_config.json"))
    p.add_argument("--sites", type=Path, default=Path("sites/test_sites_frozen.json"))
    p.add_argument("--out", type=Path, default=Path("results/test"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.config.read_text())
    frozen = json.loads(a.sites.read_text())
    sites = sites_by_image(frozen["sites"])
    methods = cfg["methods"]
    rows = load_manifest(a.manifest)["test"]
    refs = load_refs(a.data, rows)
    print(f"{len(refs)} test images; sites: {frozen['counts']}; sites sha256 {frozen['sha256'][:16]}")

    arms = sorted({m["arm"] for m in methods})
    probs = {arm: {s: load_probs(a.runs / f"{arm}_s{s}", "test") for s in cfg["seeds"][arm]} for arm in arms}

    # 1. every method x seed on the test set
    per_image, per_site = [], []
    for m in methods:
        for seed, pr in probs[m["arm"]].items():
            r, e = score(m["name"], seed, pr, refs, m["threshold"], m["kernel"], sites)
            per_image += r
            per_site += e
        print(f"scored {m['name']}", flush=True)
    write_csv(a.out / "per_image.csv", per_image)
    write_csv(a.out / "per_site.csv", per_site)
    summ = summarize(per_image, per_site)
    write_csv(a.out / "summary_per_seed.csv", summ)

    # 2. mean +- std across seeds (the main table)
    table = []
    for m in methods:
        ss = [s for s in summ if s["method"] == m["name"]]
        row = dict(method=m["name"], threshold=m["threshold"], closing=m["kernel"] or "-", seeds=len(ss))
        for key, label, scale in KEY_METRICS:
            mu, sd = mean_std([s[key] * scale for s in ss])
            row[label] = f"{mu:.2f} ± {sd:.2f}"
        table.append(row)
    write_csv(a.out / "main_table.csv", table)
    md = ["| " + " | ".join(table[0]) + " |", "|" + "---|" * len(table[0])]
    md += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in table]
    (a.out / "main_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # 3. paired group-bootstrap differences against the baseline (seed-averaged per image)
    def per_image_mean(method, key):
        vals = {}
        for r in per_image:
            if r["method"] == method:
                vals.setdefault(r["image"], []).append(r[key])
        return {k: float(np.mean(v)) for k, v in vals.items()}

    images = [image_id(r) for r in rows]
    groups = [refs[i][0] for i in images]
    diffs = []
    for m in methods[1:]:
        for key in ("dice", "cldice", "recall", "precision", "merged_pred_tol", "fragmented", "betti0_error"):
            base, cand = per_image_mean("Baseline", key), per_image_mean(m["name"], key)
            d = np.array([cand[i] - base[i] for i in images])
            mu, lo, hi = group_bootstrap(d, groups)
            diffs.append(dict(method=m["name"], metric=key, mean_diff_per_image=mu, ci95_low=lo, ci95_high=hi,
                              images_better=int((d > 1e-12).sum()), images_worse=int((d < -1e-12).sum())))
        # site-level: continuity rate and false-bridge rate, seed-averaged per site, groups resampled
        for kind, good in (("continuity", "continuous"), ("separation", "false_bridge")):
            def rate(method):
                v = {}
                for e in per_site:
                    if e["method"] == method and e["kind"] == kind:
                        v.setdefault((e["site"], e["group"]), []).append(e["outcome"] == good)
                return {k: float(np.mean(x)) for k, x in v.items()}
            b, c = rate("Baseline"), rate(m["name"])
            if b:
                keys = sorted(b)
                d = np.array([c[k] - b[k] for k in keys])
                mu, lo, hi = group_bootstrap(d, [k[1] for k in keys])
                diffs.append(dict(method=m["name"], metric=f"{kind}_{good}_rate", mean_diff_per_image=mu,
                                  ci95_low=lo, ci95_high=hi, images_better=int((d > 0).sum()),
                                  images_worse=int((d < 0).sum())))
    write_csv(a.out / "paired_vs_baseline.csv", diffs)

    # 4. subgroups: thin vs wide cracks, dark vs bright surroundings (median splits)
    props = image_properties(a.data, rows)
    wmed = np.median([v["width"] for v in props.values()])
    bmed = np.median([v["brightness"] for v in props.values()])
    sub = []
    for m in methods:
        for label, test_fn in (("thin", lambda v: v["width"] <= wmed), ("wide", lambda v: v["width"] > wmed),
                               ("dark", lambda v: v["brightness"] <= bmed), ("bright", lambda v: v["brightness"] > bmed)):
            keep = {k for k, v in props.items() if test_fn(v)}
            rr = [r for r in per_image if r["method"] == m["name"] and r["image"] in keep]
            ee = [e for e in per_site if e["method"] == m["name"] and e["image"] in keep and e["kind"] == "continuity"]
            sub.append(dict(method=m["name"], subgroup=label, images=len(keep),
                            dice=float(np.mean([r["dice"] for r in rr])), cldice=float(np.mean([r["cldice"] for r in rr])),
                            recall=float(np.mean([r["recall"] for r in rr])),
                            continuity_rate=float(np.mean([e["outcome"] == "continuous" for e in ee])) if ee else float("nan"),
                            merged_tol_per_image=float(np.mean([r["merged_pred_tol"] for r in rr]))))
    write_csv(a.out / "subgroups.csv", sub)
    write_csv(a.out / "image_properties.csv",
              [dict(image=k, **v, thin=v["width"] <= wmed, dark=v["brightness"] <= bmed) for k, v in props.items()])

    # 5. skeletonization sensitivity (clDice and length error with three skeleton methods)
    sens = []
    for m in methods:
        if m["name"] not in ("Baseline", "Closing 3x3 (matched FP)", "soft-clDice (matched FP)"):
            continue
        for method in ("skeletonize", "medial_axis", "thin"):
            vals = []
            for seed, pr in list(probs[m["arm"]].items())[:1]:  # one seed keeps this step short
                r, _ = score(m["name"], seed, pr, refs, m["threshold"], m["kernel"], None, method)
                vals.append((np.mean([x["cldice"] for x in r]), np.mean([abs(x["length_error"]) for x in r])))
            cl, le = vals[0]
            sens.append(dict(method=m["name"], seed=seed, skeleton=method, cldice_pct=round(100 * cl, 2),
                             abs_length_error_pct=round(100 * le, 2)))
        print(f"skeleton sensitivity: {m['name']}", flush=True)
    write_csv(a.out / "skeleton_sensitivity.csv", sens)

    # 6. overlays of false bridges and of paths where the methods disagree
    overlay_figures(methods, probs, a.data, rows, sites, per_site, a.out / "figures")
    print(f"\nAll test outputs in {a.out}")


if __name__ == "__main__":
    main()

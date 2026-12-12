"""Choose the v3 method on VALIDATION only and freeze it (plus every v3 ablation) before any
v3 test prediction exists.

    python select_v3.py --data D --manifest M --v2 ..\\crack_v2

Uses the v2 frozen config (crack_v2/results/frozen_config.json) for the reference
false-positive rate, so every v3 model is compared with v2 at the SAME validation FP rate
(the professor's equal-FP control), exactly like closing and soft-clDice were.

For each v3 arm (runs_v3/<arm>_s<seed>) and view (1 view, 4-view average):
  * matched-FP threshold: bisection so the seed-mean validation FP rate equals the v2
    Baseline's reference rate
  * validation metrics at that threshold: Dice, clDice, components, gap-tolerant merges and
    the automatic continuity sites (same as v2's select step)
Decision rule (written before any v3 test prediction):
  eligible  = validation gap-tolerant merges <= v2 Baseline's AND validation Dice >= v2 Baseline's
              (if nothing is eligible: the fewest merges)
  primary   = the most continuous validation paths; arms within 1 path of the best are
              treated as tied and the higher Dice wins
Only arms with the largest number of seeds compete (normally 3). All other arm/views are
frozen too and reported as ablations, so nothing is hidden after the test is opened.
"""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import load_manifest
from evaluation import dump, fp_rate, load_probs, load_refs, score, summarize, write_csv
from sites import continuity_sites

RUN = re.compile(r"^(.+)_s(\d+)$")
VIEWS = ("", "_tta")


def v3_arms(runs, split="validation"):
    arms = {}
    for d in sorted(Path(runs).iterdir()):
        m = RUN.match(d.name)
        if not m or not (d / "config.json").exists():
            continue
        if json.loads((d / "config.json").read_text()).get("mode") != "deepcrack":
            continue
        if (d / f"probs_{split}.npz").exists():
            arms.setdefault(m.group(1), {})[int(m.group(2))] = d
    return arms


def val_sites(refs):
    out = {}
    for key, (_, ref, _) in refs.items():
        for i, s in enumerate(continuity_sites(ref)):
            out.setdefault(key, []).append(dict(s, site=f"{key}_{i}"))
    return out


def matched_threshold(prob_sets, refs, target, kernel=0):
    lo, hi = 0.02, 0.995
    for _ in range(14):
        mid = (lo + hi) / 2
        r = np.mean([fp_rate(p, refs, mid, kernel) for p in prob_sets])
        lo, hi = (mid, hi) if r > target else (lo, mid)
    t = round((lo + hi) / 2, 4)
    return t, float(np.mean([fp_rate(p, refs, t, kernel) for p in prob_sets]))


def seed_mean(summ, key):
    return float(np.mean([s[key] for s in summ]))


def evaluate_method(name, prob_by_seed, refs, sites, threshold, kernel=0):
    rows, events = [], []
    for seed, probs in prob_by_seed.items():
        r, e = score(name, seed, probs, refs, threshold, kernel, sites)
        rows += r
        events += e
    summ = summarize(rows, events)
    keys = ("mean_dice", "mean_cldice", "pooled_precision", "pooled_recall", "fp_rate", "total_missed",
            "total_fragmented", "total_merged_pred_tol", "mean_betti0_error", "continuity_continuous",
            "continuity_broken", "continuity_endpoint_miss", "continuity_sites")
    return {k: seed_mean(summ, k) for k in keys}, summ


def choose(cands, ref):
    """cands: list of dicts with metrics. ref: v2 Baseline validation metrics."""
    for c in cands:
        c["eligible"] = bool(c["total_merged_pred_tol"] <= ref["total_merged_pred_tol"] + 1e-9
                             and c["mean_dice"] >= ref["mean_dice"] - 1e-9)
    pool = [c for c in cands if c["eligible"]] or [min(cands, key=lambda c: c["total_merged_pred_tol"])]
    best_paths = max(c["continuity_continuous"] for c in pool)
    tied = [c for c in pool if c["continuity_continuous"] >= best_paths - 1]
    return max(tied, key=lambda c: c["mean_dice"])


def v2_reference(a, refs, sites):
    cfg = json.loads((a.v2 / "results" / "frozen_config.json").read_text())
    runs = a.v2 / "runs"
    out = []
    wanted = {"Baseline": "v2 Baseline", "soft-clDice (matched FP)": "v2 soft-clDice (matched FP)",
              "Closing 7x7 (matched FP)": "v2 Closing 7x7 (matched FP)"}
    for m in cfg["methods"]:
        if m["name"] not in wanted:
            continue
        seeds = cfg["seeds"][m["arm"]]
        names = [f"{m['arm']}_s{s}" for s in seeds]
        probs = {s: load_probs(runs / n, "validation") for s, n in zip(seeds, names)}
        metrics, summ = evaluate_method(wanted[m["name"]], probs, refs, sites, m["threshold"], m["kernel"])
        out.append(dict(name=wanted[m["name"]], family="v2",
                        runs=names, view="", threshold=m["threshold"], kernel=m["kernel"],
                        rule="frozen in crack_v2", **metrics))
    return cfg, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--v2", type=Path, required=True, help="crack_v2 folder (with runs/ and results/frozen_config.json)")
    p.add_argument("--runs", type=Path, default=Path("runs_v3"))
    p.add_argument("--out", type=Path, default=Path("results_v3"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "frozen_v3.json").exists():
        raise SystemExit("results_v3/frozen_v3.json exists. Delete it only if no v3 test prediction was made.")

    refs = load_refs(a.data, load_manifest(a.manifest)["validation"])
    sites = val_sites(refs)
    cfg2, v2_methods = v2_reference(a, refs, sites)
    target = cfg2["reference_fp_rate"]
    base = next(m for m in v2_methods if m["name"] == "v2 Baseline")
    print(f"v2 Baseline on validation: Dice {base['mean_dice']:.4f}  continuous {base['continuity_continuous']:.1f}"
          f"  merges {base['total_merged_pred_tol']:.1f}  reference FP rate {target:.5f}")

    arms = v3_arms(a.runs)
    if not arms:
        raise SystemExit("No v3 runs with probs_validation.npz; run predict_v3.py --split validation first.")
    cands, all_summ = [], []
    for arm, seeds in sorted(arms.items()):
        for view in VIEWS:
            probs = {s: load_probs(d, "validation" + view) for s, d in seeds.items()}
            t, r = matched_threshold(list(probs.values()), refs, target)
            metrics, summ = evaluate_method(arm + view, probs, refs, sites, t)
            all_summ += summ
            c = dict(name=f"v3 {arm}{' 4-view' if view else ''}", family="v3", arm=arm, view=view,
                     runs=[d.name for d in seeds.values()], seeds=sorted(seeds), threshold=t, kernel=0,
                     val_fp_rate=r, rule="validation FP rate matched to v2 Baseline", **metrics)
            cands.append(c)
            print(f"{c['name']:34s} seeds {len(seeds)}  t={t:.3f}  Dice {metrics['mean_dice']:.4f}  clDice "
                  f"{metrics['mean_cldice']:.4f}  continuous {metrics['continuity_continuous']:.1f}  "
                  f"merges {metrics['total_merged_pred_tol']:.1f}", flush=True)
    most = max(len(c["seeds"]) for c in cands)
    primary = choose([c for c in cands if len(c["seeds"]) == most], base)
    for c in cands:
        c["primary"] = c is primary
    print(f"\nPRIMARY v3 method: {primary['name']}  (threshold {primary['threshold']:.3f})")
    methods = v2_methods + cands
    write_csv(a.out / "val_selected_v3.csv", [{k: v for k, v in m.items() if k not in ("runs", "seeds")}
                                               for m in methods])
    write_csv(a.out / "val_per_seed_v3.csv", all_summ)
    frozen = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                  reference_fp_rate=target, v2_folder=str(a.v2.resolve()), primary=primary["name"],
                  rule=("eligible: val gap-tolerant merges <= v2 Baseline and val Dice >= v2 Baseline; "
                        "primary: most continuous val paths (within 1 path = tie, higher Dice wins)"),
                  note="All choices made on DeepCrack validation. No v3 test or fresh-dataset prediction existed.",
                  methods=methods)
    dump(a.out / "frozen_v3.json", frozen)
    print(f"Frozen: {a.out / 'frozen_v3.json'}")


if __name__ == "__main__":
    main()

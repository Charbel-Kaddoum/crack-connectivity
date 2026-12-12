"""Zero-shot evaluation on a FRESH external dataset that no model was trained or tuned on.

    python predict_v3.py --data D --manifest M --fresh crkwh100 --v2-runs ..\\crack_v2\\runs
    python evaluate_fresh.py --fresh crkwh100

Every threshold is the one frozen on DeepCrack validation (results_v3/frozen_v3.json); nothing
is tuned on these images. Because other datasets annotate cracks with a different width
(several are thin centre-lines, DeepCrack is full width), strict Dice mixes "found the crack"
with "drew it as wide as the annotator". So the main fresh-data numbers are width-robust:
  tol-F1 (2 px) : precision = predicted pixels within 2 px of a reference crack, recall =
                  reference pixels within 2 px of a prediction (standard crack-detection style)
  clDice        : centre-line overlap
  AP            : pooled average precision over all thresholds (threshold-free ranking)
plus strict Dice, components and gap-tolerant merges for completeness.
Outputs in results_v3/fresh_<name>/: summary.csv, table.md, paired.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from common import closing, image_metrics, read_pair, skeleton
from evaluation import write_csv
from evaluate_v3_test import group_bootstrap, run_dir


def tolerant(pred, ref, tol=2):
    if not pred.any() or not ref.any():
        return 0.0, 0.0, 0.0
    d_ref = ndimage.distance_transform_edt(~ref)
    d_pred = ndimage.distance_transform_edt(~pred)
    p = float((d_ref[pred] <= tol).mean())
    r = float((d_pred[ref] <= tol).mean())
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def average_precision(probs, refs):
    hist_pos = np.zeros(256)
    hist_neg = np.zeros(256)
    for k, (_, ref, _) in refs.items():
        q = probs[k]
        hist_pos += np.bincount(q[ref], minlength=256)
        hist_neg += np.bincount(q[~ref], minlength=256)
    tp = np.cumsum(hist_pos[::-1])
    fp = np.cumsum(hist_neg[::-1])
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(hist_pos.sum(), 1)
    return float(np.sum(np.diff(np.concatenate(([0], rec))) * prec))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fresh", required=True)
    p.add_argument("--external", type=Path, default=Path("ext/index.json"))
    p.add_argument("--runs", type=Path, default=Path("runs_v3"))
    p.add_argument("--frozen", type=Path, default=Path("results_v3/frozen_v3.json"))
    p.add_argument("--tol", type=float, default=2.0)
    a = p.parse_args()
    frozen = json.loads(a.frozen.read_text())
    idx = json.loads(a.external.read_text())
    recs = [r for r in idx["records"] if r["dataset"] == a.fresh and r["split"] == "test" and not r.get("excluded")]
    refs = {}
    for r in recs:
        _, ref = read_pair(idx["root"], r)
        refs[f"{a.fresh}__{Path(r['image']).name}"] = (r["group"], ref, skeleton(ref))
    out = Path("results_v3") / f"fresh_{a.fresh}"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"fresh_{a.fresh}"

    rows, summ = [], []
    for m in frozen["methods"]:
        for name in m["runs"]:
            f = run_dir(frozen, name, m["family"], a.runs) / f"probs_{tag}{m.get('view', '')}.npz"
            if not f.exists():
                raise SystemExit(f"Missing {f}; run predict_v3.py --fresh {a.fresh} first.")
            with np.load(f) as z:
                probs = {k: z[k] for k in z.files}
            seed = int(name.rsplit("_s", 1)[1])
            per = []
            for key, (group, ref, rs) in refs.items():
                pred = closing(probs[key].astype(np.float32) / 255 >= m["threshold"] - 1e-9, m.get("kernel", 0))
                im = image_metrics(pred, ref, rs)
                tp_, tr_, tf_ = tolerant(pred, ref, a.tol)
                row = dict(method=m["name"], seed=seed, image=key, group=group, tol_precision=tp_, tol_recall=tr_,
                           tol_f1=tf_, **{k: im[k] for k in ("dice", "cldice", "precision", "recall", "missed",
                                                             "fragmented", "merged_pred_tol", "betti0_error",
                                                             "TP", "FP", "FN", "TN")})
                per.append(row)
            rows += per
            summ.append(dict(method=m["name"], seed=seed, images=len(per),
                             tol_f1=np.mean([r["tol_f1"] for r in per]),
                             tol_precision=np.mean([r["tol_precision"] for r in per]),
                             tol_recall=np.mean([r["tol_recall"] for r in per]),
                             cldice=np.mean([r["cldice"] for r in per]), dice=np.mean([r["dice"] for r in per]),
                             ap=average_precision(probs, refs),
                             fp_rate=sum(r["FP"] for r in per) / max(1, sum(r["FP"] + r["TN"] for r in per)),
                             missed=sum(r["missed"] for r in per), fragmented=sum(r["fragmented"] for r in per),
                             merges_tol=sum(r["merged_pred_tol"] for r in per),
                             betti0=np.mean([r["betti0_error"] for r in per])))
        print(f"scored {m['name']}", flush=True)
    write_csv(out / "summary.csv", summ)
    write_csv(out / "per_image.csv", rows)

    keys = [("tol_f1", "tol-F1", 100), ("tol_precision", "tol-P", 100), ("tol_recall", "tol-R", 100),
            ("cldice", "clDice", 100), ("dice", "strict Dice", 100), ("ap", "AP", 100), ("fp_rate", "FP %", 100),
            ("missed", "Missed", 1), ("fragmented", "Fragmented", 1), ("merges_tol", "Merges", 1),
            ("betti0", "Betti-0 err", 1)]
    lines = ["| Method | " + " | ".join(k[1] for k in keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for m in frozen["methods"]:
        ss = [s for s in summ if s["method"] == m["name"]]
        cells = []
        for k, _, sc in keys:
            v = np.array([s[k] for s in ss], float) * sc
            cells.append(("{:.2f}" if sc == 100 else "{:.1f}").format(v.mean())
                         + (f" ± {v.std(ddof=1):.2f}" if len(v) > 1 else ""))
        lines.append(f"| {m['name']}{' (primary)' if m.get('primary') else ''} | " + " | ".join(cells) + " |")
    note = (f"\nFresh dataset '{a.fresh}', {len(refs)} images, never used for training or any choice. "
            f"Thresholds frozen on DeepCrack validation. Tolerance {a.tol:g} px. Mean ± std over seeds.\n")
    (out / "table.md").write_text("\n".join(lines) + note)
    print("\n".join(lines) + note)

    def per_image(method, key):
        rr = [r for r in rows if r["method"] == method]
        imgs = sorted(refs)
        return np.array([np.mean([r[key] for r in rr if r["image"] == i]) for i in imgs])

    groups = [refs[i][0] for i in sorted(refs)]
    paired = []
    for m in frozen["methods"]:
        if m["name"] == "v2 Baseline":
            continue
        row = dict(method=m["name"])
        for key in ("tol_f1", "cldice", "dice"):
            d, lo, hi = group_bootstrap(100 * (per_image(m["name"], key) - per_image("v2 Baseline", key)), groups)
            row.update({f"{key}_diff": d, f"{key}_ci_low": lo, f"{key}_ci_high": hi})
        paired.append(row)
        print(f"{m['name']:34s} tol-F1 {row['tol_f1_diff']:+.2f} [{row['tol_f1_ci_low']:+.2f}, "
              f"{row['tol_f1_ci_high']:+.2f}]  clDice {row['cldice_diff']:+.2f}")
    write_csv(out / "paired.csv", paired)


if __name__ == "__main__":
    main()

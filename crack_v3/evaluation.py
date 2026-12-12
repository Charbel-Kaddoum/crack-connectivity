"""Turn saved probability maps into masks and score them (used by select and test scripts)."""
import json
import re
from pathlib import Path

import numpy as np

from common import closing, image_id, image_metrics, read_pair, site_outcome, skeleton

RUN = re.compile(r"^(baseline|cldice_w[0-9.]+)_s(\d+)$")


def arm_runs(runs):
    """{'baseline': {42: path, ...}, 'cldice_w0.2': {...}, ...} from the runs folder."""
    out = {}
    for d in sorted(Path(runs).iterdir()):
        m = RUN.match(d.name)
        if m and (d / "best_model.pt").exists():
            out.setdefault(m.group(1), {})[int(m.group(2))] = d
    return out


def load_probs(run_dir, split):
    with np.load(Path(run_dir) / f"probs_{split}.npz") as z:
        return {k: z[k] for k in z.files}


def make_mask(q, threshold, kernel=0):
    return closing(q.astype(np.float32) / 255.0 >= threshold - 1e-9, kernel)


def load_refs(data, rows):
    refs = {}
    for r in rows:
        _, ref = read_pair(data, r)
        refs[image_id(r)] = (r["group"], ref, skeleton(ref))
    return refs


def fp_rate(probs, refs, threshold, kernel=0):
    fp = neg = 0
    for key, (_, ref, _) in refs.items():
        m = make_mask(probs[key], threshold, kernel)
        fp += int(np.count_nonzero(m & ~ref))
        neg += int(np.count_nonzero(~ref))
    return fp / neg


def score(method, seed, probs, refs, threshold, kernel=0, sites=None, skel_method="skeletonize"):
    """Per-image metric rows and per-site outcome rows for one method/seed."""
    rows, events = [], []
    for key, (group, ref, ref_skel) in refs.items():
        m = make_mask(probs[key], threshold, kernel)
        rs = ref_skel if skel_method == "skeletonize" else skeleton(ref, skel_method)
        rows.append(dict(method=method, seed=seed, image=key, group=group,
                         **image_metrics(m, ref, rs, skel_method)))
        for s in (sites or {}).get(key, []):
            events.append(dict(method=method, seed=seed, image=key, group=group, site=s["site"],
                               kind=s["kind"], source=s.get("source", ""), outcome=site_outcome(m, s)))
    return rows, events


def summarize(rows, events):
    """One summary row per method/seed."""
    out = []
    keys = sorted({(r["method"], r["seed"]) for r in rows}, key=lambda k: (str(k[0]), k[1]))
    for method, seed in keys:
        rr = [r for r in rows if r["method"] == method and r["seed"] == seed]
        ee = [e for e in events if e["method"] == method and e["seed"] == seed]
        tp, fp, fn, tn = (sum(r[k] for r in rr) for k in ("TP", "FP", "FN", "TN"))
        s = dict(method=method, seed=seed, images=len(rr))
        for k in ("dice", "iou", "precision", "recall", "cldice", "cl_precision", "cl_recall"):
            s["mean_" + k] = float(np.mean([r[k] for r in rr]))
        s.update(pooled_precision=tp / max(1, tp + fp), pooled_recall=tp / max(1, tp + fn),
                 pooled_dice=2 * tp / max(1, 2 * tp + fp + fn), pixel_accuracy=(tp + tn) / (tp + fp + fn + tn),
                 fp_rate=fp / max(1, fp + tn))
        for k in ("missed", "fragmented", "merged_pred", "merged_pred_tol", "merged_ref", "ref_components"):
            s["total_" + k] = int(sum(r[k] for r in rr))
        for k in ("betti0_error", "betti1_error"):
            s["mean_" + k] = float(np.mean([r[k] for r in rr]))
        s["mean_abs_length_error"] = float(np.mean([abs(r["length_error"]) for r in rr]))
        s["mean_length_error"] = float(np.mean([r["length_error"] for r in rr]))
        for kind, outcomes in (("continuity", ("continuous", "broken", "endpoint_miss")),
                               ("separation", ("separate", "false_bridge", "endpoint_miss"))):
            ek = [e for e in ee if e["kind"] == kind]
            s[f"{kind}_sites"] = len(ek)
            for o in outcomes:
                s[f"{kind}_{o}"] = sum(e["outcome"] == o for e in ek)
        out.append(s)
    return out


def sites_by_image(sites):
    out = {}
    for s in sites:
        out.setdefault(s["image"], []).append(s)
    return out


def write_csv(path, rows):
    import csv
    if not rows:
        return
    fields = list(rows[0])
    for r in rows[1:]:
        fields += [k for k in r if k not in fields]
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))

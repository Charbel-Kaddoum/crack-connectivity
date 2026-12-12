"""v4 follow-up analyses on SAVED probability maps (no retraining, no choice made on a test set).

Run from inside crack_v3 (so common.py, evaluation.py, sites.py ... import), with this folder's files
copied next to them:
    python followup_v4.py --data D --manifest M [--frozen results_v3/frozen_v3_before_pretrain.json]
                          [--fresh crkwh100 crackls315] [--methods "v3 r34 4-view" "v3 r34_srec 4-view"]

Writes results_v4/:
  A_tipaware_merges.csv   every frozen method on DeepCrack test: gap-tolerant merges vs tip-aware merges
                          (a merge is not counted when the joined annotation pieces meet tip-to-tip within
                          15 px, i.e. one crack drawn in pieces). GT-only rule, fixed before looking.
  B_operating_points.csv  chosen methods at validation FP rates 0.25/0.5/0.83/1.25/2 %: thresholds set on
                          validation, then DeepCrack test (+ fresh sets) scored.
  C_linker.csv            learned endpoint linker (trained on VALIDATION maps of all seeds, link threshold by
                          5-fold group CV on validation) vs the rule linker, on test (+ fresh).
  D_fresh_widthfair.csv   fresh sets: tolerance-F1 of the prediction SKELETON (width-fair), plus ODS/OIS
                          F1 (oracle thresholds, literature style; label them as oracle).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage
from skimage.morphology import skeletonize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from common import load_manifest, read_pair, image_id, image_metrics, skeleton, site_outcome, closing
from evaluation import load_refs, fp_rate, make_mask, sites_by_image, write_csv
import metrics_x, linker

FP_TARGETS = (0.0025, 0.005, None, 0.0125, 0.02)   # None = the frozen threshold (0.83 %)

def load_npz(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}

def run_dir(frozen, name, family, runs):
    return (Path(frozen["v2_folder"]) / "runs" / name) if family == "v2" else (runs / name)

def maps(frozen, m, runs, tag):
    return {int(n.rsplit("_s", 1)[1]): load_npz(run_dir(frozen, n, m["family"], runs) / f"probs_{tag}{m.get('view', '')}.npz")
            for n in m["runs"]}

def matched(prob_sets, refs, target, kernel=0):
    lo, hi = 0.005, 0.995
    for _ in range(16):
        mid = (lo + hi) / 2
        r = np.mean([fp_rate(p, refs, mid, kernel) for p in prob_sets])
        lo, hi = (mid, hi) if r > target else (lo, mid)
    return round((lo + hi) / 2, 4)

def tolerant(pred, ref, tol=2):
    if not pred.any() or not ref.any():
        return 0.0, 0.0, 0.0
    p = float((ndimage.distance_transform_edt(~ref)[pred] <= tol).mean())
    r = float((ndimage.distance_transform_edt(~pred)[ref] <= tol).mean())
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def score_dc(masks, refs, gg, sites):
    """DeepCrack-style scoring of one seed's masks."""
    out = dict(dice=[], cldice=[], abs_len_err=[]); tot = dict(FP=0, TN=0, missed=0, fragmented=0, merges_tol=0,
                                                               merges_tipaware=0, continuous=0, broken=0, endpoint_miss=0,
                                                               separate=0, false_bridge=0, sep_endpoint_miss=0)
    for k, (g, ref, rs) in refs.items():
        m = masks[k]; im = image_metrics(m, ref, rs)
        out["dice"].append(im["dice"]); out["cldice"].append(im["cldice"]); out["abs_len_err"].append(abs(im["length_error"]))
        for t in ("FP", "TN", "missed", "fragmented"): tot[t] += im[t]
        a, b = metrics_x.tip_aware_merges(m, ref, gg[k]); tot["merges_tol"] += a; tot["merges_tipaware"] += b
        for s in sites.get(k, []):
            o = site_outcome(m, s)
            if s["kind"] == "continuity": tot[o] += 1
            else: tot["sep_endpoint_miss" if o == "endpoint_miss" else o] += 1
    res = {k: 100 * float(np.mean(v)) for k, v in out.items()}
    fp, tn = tot.pop("FP"), tot.pop("TN")
    res["fp_rate_pct"] = 100 * fp / max(1, fp + tn)
    res.update(tot)
    return res

def mean_over_seeds(rows):
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}

def fresh_refs(index, name):
    idx = json.loads(Path(index).read_text())
    recs = [r for r in idx["records"] if r["dataset"] == name and r["split"] == "test" and not r.get("excluded")]
    return {f"{name}__{Path(r['image']).name}": (r["group"], read_pair(idx["root"], r)[1]) for r in recs}

def score_fresh(masks, frefs, skel=False):
    f = []
    for k, (g, ref) in frefs.items():
        m = masks[k]
        if skel: m = skeletonize(m)
        f.append(tolerant(m, ref)[2])
    return 100 * float(np.mean(f))

def ods_ois(probs, frefs, tol=2, levels=np.arange(5, 255, 10)):
    per = np.zeros((len(frefs), len(levels), 3))   # tp_pred_ok, n_pred, ref_hit  (for pooled ODS)
    f_img = np.zeros((len(frefs), len(levels)))
    for i, (k, (g, ref)) in enumerate(frefs.items()):
        dref = ndimage.distance_transform_edt(~ref)
        for j, L in enumerate(levels):
            m = probs[k] >= L
            p, r, f = tolerant(m, ref, tol); f_img[i, j] = f
    ods = float(f_img.mean(0).max()); ois = float(f_img.max(1).mean())
    return 100 * ods, 100 * ois, int(levels[f_img.mean(0).argmax()])

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True); p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--frozen", type=Path, default=Path("results_v3/frozen_v3_before_pretrain.json"))
    p.add_argument("--runs", type=Path, default=Path("runs_v3"))
    p.add_argument("--sites", type=Path)
    p.add_argument("--external", type=Path, default=Path("ext/index.json"))
    p.add_argument("--fresh", nargs="*", default=[])
    p.add_argument("--methods", nargs="*", help="methods for parts B-D (default: the primary)")
    p.add_argument("--out", type=Path, default=Path("results_v4"))
    a = p.parse_args(); a.out.mkdir(exist_ok=True)
    frozen = json.loads(a.frozen.read_text())
    man = load_manifest(a.manifest)
    vrefs, trefs = load_refs(a.data, man["validation"]), load_refs(a.data, man["test"])
    sites_path = a.sites or Path(frozen["v2_folder"]) / "sites" / "test_sites_frozen.json"
    tsites = sites_by_image(json.loads(sites_path.read_text())["sites"])
    from sites import continuity_sites
    vsites = {k: [dict(s, site=f"{k}_{i}") for i, s in enumerate(continuity_sites(v[1]))] for k, v in vrefs.items()}
    vgg = {k: metrics_x.gt_groups(v[1]) for k, v in vrefs.items()}
    tgg = {k: metrics_x.gt_groups(v[1]) for k, v in trefs.items()}
    fr = {n: fresh_refs(a.external, n) for n in a.fresh}
    greys = {s: {image_id(r): cv2.cvtColor(read_pair(a.data, r)[0], cv2.COLOR_RGB2GRAY) for r in man[s]}
             for s in ("validation", "test")}
    for n in a.fresh:
        idx = json.loads(a.external.read_text())
        greys[n] = {f"{n}__{Path(r['image']).name}": cv2.cvtColor(read_pair(idx["root"], r)[0], cv2.COLOR_RGB2GRAY)
                    for r in idx["records"] if r["dataset"] == n and r["split"] == "test" and not r.get("excluded")}

    # A. tip-aware merges for every frozen method
    rowsA = []
    for m in frozen["methods"]:
        pt = maps(frozen, m, a.runs, "test")
        per = [score_dc({k: make_mask(v, m["threshold"], m.get("kernel", 0)) for k, v in P.items()}, trefs, tgg, tsites)
               for P in pt.values()]
        r = mean_over_seeds(per); rowsA.append(dict(method=m["name"], seeds=len(per), **r))
        print(f"A {m['name']:32s} merges tol {r['merges_tol']:.1f} -> tip-aware {r['merges_tipaware']:.1f}  "
              f"continuous {r['continuous']:.1f} broken {r['broken']:.1f}", flush=True)
    write_csv(a.out / "A_tipaware_merges.csv", rowsA)

    chosen = [m for m in frozen["methods"] if (m["name"] in a.methods if a.methods else m.get("primary"))]
    rowsB, rowsC, rowsD = [], [], []
    for m in chosen:
        pv, pt = maps(frozen, m, a.runs, "validation"), maps(frozen, m, a.runs, "test")
        pf = {n: maps(frozen, m, a.runs, f"fresh_{n}") for n in a.fresh}
        # B. operating points (validation-chosen)
        for tgt in FP_TARGETS:
            t = m["threshold"] if tgt is None else matched(list(pv.values()), vrefs, tgt)
            per = [score_dc({k: make_mask(v, t) for k, v in P.items()}, trefs, tgg, tsites) for P in pt.values()]
            row = dict(method=m["name"], val_fp_target=(tgt or frozen["reference_fp_rate"]) * 100, threshold=t, **mean_over_seeds(per))
            for n in a.fresh:
                row[f"{n}_tolF1"] = float(np.mean([score_fresh({k: make_mask(v, t) for k, v in P.items()}, fr[n]) for P in pf[n].values()]))
            rowsB.append(row); print("B", row, flush=True)
        # C. linker trained on validation maps (all seeds), tau by group CV
        t = m["threshold"]
        X, Y, G = [], [], []
        for P in pv.values():
            for k, v in P.items():
                x, pairs = linker.candidates(v.astype(np.float32) / 255, make_mask(v, t), greys["validation"][k])
                if not len(pairs): continue
                X.append(x); Y.append(linker.labels_for(pairs, vgg[k][0] * vrefs[k][1])); G += [vrefs[k][0]] * len(pairs)
        X, Y, G = np.concatenate(X), np.concatenate(Y), np.array(G)
        ug = np.unique(G); np.random.default_rng(0).shuffle(ug); oof = np.zeros(len(Y))
        for fo in np.array_split(ug, 5):
            te = np.isin(G, fo)
            oof[te] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0) \
                .fit(X[~te], Y[~te]).predict_proba(X[te])[:, 1]
        tau = next((float(c) for c in np.arange(0.3, 0.96, 0.05) if (oof >= c).any() and Y[oof >= c].mean() >= 0.9), 0.95)
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X, Y)
        def linked(P, grey, rule=False):
            out = {}
            for k, v in P.items():
                mk = make_mask(v, t); x, pairs = linker.candidates(v.astype(np.float32) / 255, mk, grey[k])
                if not len(pairs): out[k] = mk; continue
                if rule:
                    s = ((x[:, 0] <= 15) & (x[:, 1] >= 0.7) & ((x[:, 3] == 0) | (x[:, 2] >= 0.7))).astype(float)
                    out[k] = linker.apply_links(mk, pairs, s, 0.5)
                else:
                    out[k] = linker.apply_links(mk, pairs, clf.predict_proba(x)[:, 1], tau)
            return out
        for variant in ("none", "rule", "learned"):
            per, fres = [], {n: [] for n in a.fresh}
            for s, P in pt.items():
                mk = {k: make_mask(v, t) for k, v in P.items()} if variant == "none" else linked(P, greys["test"], variant == "rule")
                per.append(score_dc(mk, trefs, tgg, tsites))
                for n in a.fresh:
                    Pf = pf[n][s]
                    mf = {k: make_mask(v, t) for k, v in Pf.items()} if variant == "none" else linked(Pf, greys[n], variant == "rule")
                    fres[n].append(score_fresh(mf, fr[n]))
            row = dict(method=m["name"], linker=variant, tau=tau, val_cv_auc=float(roc_auc_score(Y, oof)), **mean_over_seeds(per))
            for n in a.fresh: row[f"{n}_tolF1"] = float(np.mean(fres[n]))
            rowsC.append(row); print("C", row, flush=True)
        # D. fresh width-fair metrics
        for n in a.fresh:
            ods, ois, lvl = zip(*[ods_ois(P, fr[n]) for P in pf[n].values()])
            rowsD.append(dict(method=m["name"], dataset=n,
                              tolF1_frozen=float(np.mean([score_fresh({k: make_mask(v, t) for k, v in P.items()}, fr[n]) for P in pf[n].values()])),
                              tolF1_skeleton=float(np.mean([score_fresh({k: make_mask(v, t) for k, v in P.items()}, fr[n], skel=True) for P in pf[n].values()])),
                              ODS_oracle=float(np.mean(ods)), OIS_oracle=float(np.mean(ois)), ODS_level=float(np.mean(lvl)) / 255))
            print("D", rowsD[-1], flush=True)
    write_csv(a.out / "B_operating_points.csv", rowsB); write_csv(a.out / "C_linker.csv", rowsC)
    write_csv(a.out / "D_fresh_widthfair.csv", rowsD)
    print("Done:", a.out)

if __name__ == "__main__":
    main()

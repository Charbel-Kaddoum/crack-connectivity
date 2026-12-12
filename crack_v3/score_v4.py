"""Score the v4 runs (Dec 8 GPU chain) against the v2 and v3 models. Run from inside crack_v3.

    python score_v4.py --data D --manifest M

Protocol (same as v3, written down before scoring):
  * Every v3-family arm is scored with 4-view averaging, pooled over its seeds.
  * Its threshold is set on DeepCrack VALIDATION so that the mean validation FP rate equals the v2
    Baseline's reference rate (from frozen_v3_before_pretrain.json). For the thin-target arm the FP
    rate is measured against the thin centre-line tube it was trained on (otherwise "FP" would count
    every pixel it rightly leaves out of a wide annotation).
  * v2 methods keep their frozen thresholds/kernels.
  * Thresholds are written to results_v4/frozen_v4.json before any test or fresh map is read.
  * The DeepCrack test set and the fresh sets were seen before; these arms are post-hoc follow-ups.

Outputs (results_v4/):
  frozen_v4.json, table_deepcrack.md, table_fresh.md, table_paired.md, summary_*.csv,
  fig_v4_fresh.png/.pdf (fresh tolerance-F1 per arm, seed dots), fig_v4_paired.png/.pdf (paired
  differences with 95% group-bootstrap intervals), fig_v4_tradeoff.png/.pdf (continuous paths vs
  tip-aware merges on DeepCrack test).
"""
import argparse, json, re, time
from pathlib import Path
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from common import load_manifest, read_pair, image_metrics, site_outcome, skeleton
from evaluation import load_refs, fp_rate, make_mask, sites_by_image, write_csv
from evaluate_v3_test import group_bootstrap
from data import tubed_skeleton
import metrics_x

RUN = re.compile(r"^(.+)_s(\d+)$")
# report name, run prefix in runs_v3  (arms that are missing are skipped)
ARMS = [("ResNet-34 U-Net", "r34"),
        ("+ Skeleton Recall", "r34_srec"),
        ("+ Skeleton Recall + affinity", "r34_srec_aff"),
        ("+ Skeleton Recall, thin target", "r34_thin_srec"),
        ("+ CRACK500+CFD pretraining", "ext_r34"),
        ("+ CFD-only pretraining", "extcfd_r34")]
V2 = [("Baseline U-Net", "v2 Baseline"), ("Baseline + closing 7x7", "v2 Closing 7x7 (matched FP)"),
      ("Baseline + soft-clDice", "v2 soft-clDice (matched FP)")]
PAIRS = [("+ Skeleton Recall", "ResNet-34 U-Net"), ("+ Skeleton Recall + affinity", "+ Skeleton Recall"),
         ("+ Skeleton Recall, thin target", "+ Skeleton Recall"), ("+ CFD-only pretraining", "ResNet-34 U-Net"),
         ("+ CFD-only pretraining", "+ CRACK500+CFD pretraining"), ("ResNet-34 U-Net", "Baseline U-Net")]
FRESH = ("crkwh100", "crackls315")


def npz(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def matched(prob_sets, refs, target):
    lo, hi = 0.002, 0.998
    for _ in range(16):
        mid = (lo + hi) / 2
        r = np.mean([fp_rate(p, refs, mid) for p in prob_sets])
        lo, hi = (mid, hi) if r > target else (lo, mid)
    t = round((lo + hi) / 2, 4)
    return t, float(np.mean([fp_rate(p, refs, t) for p in prob_sets]))


def tol_prf(pred, ref, tol=2):
    if not pred.any() or not ref.any():
        return 0.0, 0.0, 0.0
    p = float((ndimage.distance_transform_edt(~ref)[pred] <= tol).mean())
    r = float((ndimage.distance_transform_edt(~pred)[ref] <= tol).mean())
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def average_precision(probs, refs):
    hp, hn = np.zeros(256), np.zeros(256)
    for k, ref in refs.items():
        q = probs[k]; hp += np.bincount(q[ref], minlength=256); hn += np.bincount(q[~ref], minlength=256)
    tp, fp = np.cumsum(hp[::-1]), np.cumsum(hn[::-1])
    prec, rec = tp / np.maximum(tp + fp, 1), tp / max(hp.sum(), 1)
    return float(np.sum(np.diff(np.concatenate(([0], rec))) * prec))


def ods_ois(probs, refs, levels=np.arange(10, 250, 20)):
    f = np.array([[tol_prf(probs[k] >= L, ref)[2] for L in levels] for k, ref in refs.items()])
    return 100 * float(f.mean(0).max()), 100 * float(f.max(1).mean())


def fmt(v, sc):
    v = np.asarray(v, float) * sc
    s = ("{:.1f}" if sc == 100 else "{:.1f}").format(v.mean())
    return s + (f" ± {v.std(ddof=1):.1f}" if len(v) > 1 else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--frozen", type=Path, default=Path("results_v3/frozen_v3_before_pretrain.json"))
    ap.add_argument("--runs", type=Path, default=Path("runs_v3"))
    ap.add_argument("--external", type=Path, default=Path("ext/index.json"))
    ap.add_argument("--out", type=Path, default=Path("results_v4"))
    ap.add_argument("--no-ods", action="store_true", help="skip the slow oracle ODS/OIS columns")
    ap.add_argument("--reuse", action="store_true", help="rebuild paired table and figures from results_v4/cache.pkl")
    a = ap.parse_args(); a.out.mkdir(exist_ok=True); t0 = time.time()
    import pickle
    if a.reuse:
        methods, dc_rows, fr_rows, per_img, groups_dc = pickle.load(open(a.out / "cache.pkl", "rb"))
        return report(a, methods, dc_rows, fr_rows, per_img, groups_dc, t0)
    frozen = json.loads(a.frozen.read_text()); target = frozen["reference_fp_rate"]
    v2_runs = Path(frozen["v2_folder"]) / "runs"
    man = load_manifest(a.manifest)

    # ---------- 1. methods and validation thresholds (frozen before reading test) ----------
    vrefs = load_refs(a.data, man["validation"])
    vrefs_thin = {k: (g, tubed_skeleton(r), None) for k, (g, r, _) in vrefs.items()}
    found = {}
    for d in sorted(a.runs.iterdir()):
        m = RUN.match(d.name)
        if m and (d / "probs_validation_tta.npz").exists():
            found.setdefault(m.group(1), []).append(d.name)
    methods = []
    for label, prefix in ARMS:
        runs = sorted(found.get(prefix, []))
        if not runs:
            print(f"skip {label}: no runs named {prefix}_s<seed> with validation maps"); continue
        refs = vrefs_thin if "thin" in prefix else vrefs
        t, r = matched([npz(a.runs / n / "probs_validation_tta.npz") for n in runs], refs, target)
        methods.append(dict(name=label, family="v3", runs=runs, view="_tta", threshold=t, kernel=0, val_fp_rate=r,
                            fp_reference="thin tube" if "thin" in prefix else "full mask"))
        print(f"{label:34s} seeds {len(runs)}  threshold {t:.4f}  val FP {100 * r:.3f}%", flush=True)
    for label, old in V2:
        m = next((x for x in frozen["methods"] if x["name"] == old), None)
        if m:
            methods.append(dict(name=label, family="v2", runs=m["runs"], view="", threshold=m["threshold"],
                                kernel=m.get("kernel", 0)))
    (a.out / "frozen_v4.json").write_text(json.dumps(dict(
        frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), reference_fp_rate=target, rule=__doc__.split("Outputs")[0],
        methods=methods), indent=1), encoding="utf-8")
    print(f"thresholds frozen in {a.out / 'frozen_v4.json'}")

    def run_path(m, n):
        return (v2_runs if m["family"] == "v2" else a.runs) / n

    # ---------- 2. DeepCrack test ----------
    trefs = load_refs(a.data, man["test"])
    tgg = {k: metrics_x.gt_groups(r) for k, (_, r, _) in trefs.items()}
    sites = sites_by_image(json.loads((Path(frozen["v2_folder"]) / "sites" / "test_sites_frozen.json").read_text())["sites"])
    keys_img = sorted(trefs); groups_dc = [trefs[k][0] for k in keys_img]
    per_img = {}            # (dataset, method) -> {metric: array over images, seed-averaged}
    dc_rows = []
    for m in methods:
        seeds_rows, img_acc = [], {}
        for n in m["runs"]:
            P = npz(run_path(m, n) / f"probs_test{m['view']}.npz")
            tot = dict(FP=0, TN=0, missed=0, fragmented=0, merges_tol=0, merges_tip=0, cont=0, broken=0, epm=0,
                       sep=0, bridge=0)
            vals = {x: [] for x in ("dice", "cldice", "tolf1", "abslen", "betti0")}
            for k in keys_img:
                g, ref, rs = trefs[k]
                pm = make_mask(P[k], m["threshold"], m["kernel"]); im = image_metrics(pm, ref, rs)
                mt, mtip = metrics_x.tip_aware_merges(pm, ref, tgg[k])
                vals["dice"].append(im["dice"]); vals["cldice"].append(im["cldice"]); vals["tolf1"].append(tol_prf(pm, ref)[2])
                vals["abslen"].append(abs(im["length_error"])); vals["betti0"].append(im["betti0_error"])
                tot["FP"] += im["FP"]; tot["TN"] += im["TN"]; tot["missed"] += im["missed"]; tot["fragmented"] += im["fragmented"]
                tot["merges_tol"] += mt; tot["merges_tip"] += mtip
                img_acc.setdefault("dice", {}).setdefault(k, []).append(im["dice"])
                img_acc.setdefault("cldice", {}).setdefault(k, []).append(im["cldice"])
                img_acc.setdefault("merges_tip", {}).setdefault(k, []).append(mtip)
                img_acc.setdefault("tolf1", {}).setdefault(k, []).append(vals["tolf1"][-1])
                img_acc.setdefault("merges_tol", {}).setdefault(k, []).append(mt)
                for s in sites.get(k, []):
                    o = site_outcome(pm, s)
                    if s["kind"] == "continuity":
                        tot["cont"] += o == "continuous"; tot["broken"] += o == "broken"; tot["epm"] += o == "endpoint_miss"
                    else:
                        tot["sep"] += o == "separate"; tot["bridge"] += o == "false_bridge"
            fp, tn = tot.pop("FP"), tot.pop("TN")
            row = dict(method=m["name"], seed=int(n.rsplit("_s", 1)[1]), fp_rate=fp / max(1, fp + tn),
                       **{x: float(np.mean(v)) for x, v in vals.items()}, **tot)
            seeds_rows.append(row)
        dc_rows += seeds_rows
        per_img[("dc", m["name"])] = {x: np.array([np.mean(d[k]) for k in keys_img]) for x, d in img_acc.items()}
        print(f"DeepCrack test scored: {m['name']}", flush=True)
    write_csv(a.out / "summary_deepcrack.csv", dc_rows)
    cols = [("dice", "Dice", 100), ("cldice", "clDice", 100), ("tolf1", "tol-F1 2px", 100), ("fp_rate", "FP %", 100),
            ("cont", "Paths cont. (of 343)", 1), ("broken", "Broken", 1), ("missed", "Missed comps", 1),
            ("fragmented", "Fragm.", 1), ("merges_tol", "Merges gap-tol.", 1), ("merges_tip", "Merges tip-aware", 1),
            ("bridge", "Site bridges (of 16)", 1), ("abslen", "|Length err| %", 100), ("betti0", "Betti-0 err", 1)]
    lines = ["| Method | Seeds | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for m in methods:
        rr = [r for r in dc_rows if r["method"] == m["name"]]
        lines.append(f"| {m['name']} | {len(rr)} | " + " | ".join(fmt([r[c] for r in rr], s) for c, _, s in cols) + " |")
    (a.out / "table_deepcrack.md").write_text(
        "DeepCrack test (237 images, follow-up; post-hoc for the v4 arms). Mean ± sd over seeds. v3-family arms: "
        "4-view, threshold matched on validation to the v2 Baseline FP rate. Tip-aware merges ignore joins between "
        "annotation pieces that meet tip to tip within 15 px.\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---------- 3. Fresh sets ----------
    fr_rows, fr_tables = [], []
    idx = json.loads(a.external.read_text()) if a.external.exists() else {"records": []}
    for fs in FRESH:
        recs = [r for r in idx["records"] if r["dataset"] == fs and r["split"] == "test" and not r.get("excluded")]
        if not recs:
            continue
        frefs = {f"{fs}__{Path(r['image']).name}": read_pair(idx["root"], r)[1] for r in recs}
        fgroups = {f"{fs}__{Path(r['image']).name}": str(r.get("group", r["image"])) for r in recs}
        fk = sorted(frefs)
        for m in methods:
            img_acc = {}
            for n in m["runs"]:
                f = run_path(m, n) / f"probs_fresh_{fs}{m['view']}.npz"
                if not f.exists():
                    print(f"missing {f}, skipped"); continue
                P = npz(f); tf, sk, cl, dc = [], [], [], []
                for k in fk:
                    ref = frefs[k]; pm = make_mask(P[k], m["threshold"], m["kernel"])
                    tf.append(tol_prf(pm, ref)[2]); sk.append(tol_prf(skeletonize(pm), ref)[2])
                    im = image_metrics(pm, ref, skeleton(ref)); cl.append(im["cldice"]); dc.append(im["dice"])
                    img_acc.setdefault("tolf1", {}).setdefault(k, []).append(tf[-1])
                    img_acc.setdefault("skel_tolf1", {}).setdefault(k, []).append(sk[-1])
                row = dict(dataset=fs, method=m["name"], seed=int(n.rsplit("_s", 1)[1]), tolf1=np.mean(tf),
                           skel_tolf1=np.mean(sk), cldice=np.mean(cl), dice=np.mean(dc), ap=average_precision(P, frefs))
                if not a.no_ods and m["family"] == "v3":
                    row["ods"], row["ois"] = ods_ois(P, frefs)
                fr_rows.append(row)
            if img_acc:
                per_img[(fs, m["name"])] = {x: np.array([np.mean(d[k]) for k in fk]) for x, d in img_acc.items()}
                per_img[(fs, "_groups")] = [fgroups[k] for k in fk]
            print(f"{fs} scored: {m['name']}", flush=True)
        fcols = [("tolf1", "tol-F1", 100), ("skel_tolf1", "skeleton tol-F1", 100), ("cldice", "clDice", 100),
                 ("ap", "AP", 100), ("dice", "strict Dice", 100), ("ods", "ODS (oracle)", 1), ("ois", "OIS (oracle)", 1)]
        L = [f"**{fs}** ({len(fk)} images, zero-shot)\n", "| Method | " + " | ".join(c[1] for c in fcols) + " |",
             "|---" * (len(fcols) + 1) + "|"]
        for m in methods:
            rr = [r for r in fr_rows if r["dataset"] == fs and r["method"] == m["name"]]
            if rr:
                L.append(f"| {m['name']} | " + " | ".join(fmt([r[c] for r in rr], s) if c in rr[0] else "–"
                                                       for c, _, s in fcols) + " |")
        fr_tables.append("\n".join(L))
    write_csv(a.out / "summary_fresh.csv", fr_rows)
    (a.out / "table_fresh.md").write_text(
        "Fresh datasets, never used for training or any choice. Thresholds from DeepCrack validation. tol-F1: 2 px "
        "tolerance. Skeleton tol-F1 thins the prediction first, so drawing cracks wider than the 1-px annotation is "
        "not penalised. ODS/OIS pick the best threshold on the test images themselves (oracle, literature style).\n\n"
        + "\n\n".join(fr_tables) + "\n", encoding="utf-8")
    print("\n\n".join(fr_tables))

    pickle.dump((methods, dc_rows, fr_rows, per_img, groups_dc), open(a.out / "cache.pkl", "wb"))
    return report(a, methods, dc_rows, fr_rows, per_img, groups_dc, t0)


def report(a, methods, dc_rows, fr_rows, per_img, groups_dc, t0):
    # ---------- 4. Paired comparisons ----------
    pr = []
    for b, a_ in PAIRS:
        for ds, metrics in (("dc", ("dice", "cldice", "tolf1", "merges_tip")), ("crkwh100", ("tolf1", "skel_tolf1")),
                            ("crackls315", ("tolf1", "skel_tolf1"))):
            if (ds, b) not in per_img or (ds, a_) not in per_img:
                continue
            grp = groups_dc if ds == "dc" else per_img[(ds, "_groups")]
            for x in metrics:
                if x not in per_img[(ds, b)] or x not in per_img[(ds, a_)]:
                    continue
                sc = 1 if x.startswith("merges") else 100
                d, lo, hi = group_bootstrap(sc * (per_img[(ds, b)][x] - per_img[(ds, a_)][x]), grp)
                pr.append(dict(comparison=f"{b} vs {a_}", dataset={"dc": "DeepCrack test"}.get(ds, ds), metric=x,
                               diff=d, ci_low=lo, ci_high=hi, significant=bool(lo > 0 or hi < 0)))
    write_csv(a.out / "summary_paired.csv", pr)
    L = ["| Comparison (B vs A) | Dataset | Metric | B - A [95% group-bootstrap CI] |", "|---|---|---|---|"]
    for r in pr:
        L.append(f"| {r['comparison']} | {r['dataset']} | {r['metric']} | {r['diff']:+.2f} [{r['ci_low']:+.2f}, "
                 f"{r['ci_high']:+.2f}]{' *' if r['significant'] else ''} |")
    (a.out / "table_paired.md").write_text("Per-image values averaged over seeds, then paired; * = interval excludes 0. "
                                           "merges_tip is per image (positive = more merges).\n\n" + "\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    # ---------- 5. Figures ----------
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    v3names = [m["name"] for m in methods if m["family"] == "v3"]
    sets = [fs for fs in FRESH if any(r["dataset"] == fs for r in fr_rows)]
    if sets:
        fig, axes = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 3.6), squeeze=False)
        for ax, fs in zip(axes[0], sets):
            names = [m["name"] for m in methods if any(r["dataset"] == fs and r["method"] == m["name"] for r in fr_rows)]
            for i, nm in enumerate(names):
                v = [100 * r["tolf1"] for r in fr_rows if r["dataset"] == fs and r["method"] == nm]
                ax.barh(i, np.mean(v), color="#3b6ea8" if nm in v3names else "#9a9a9a", alpha=0.85)
                ax.plot(v, [i] * len(v), "k.", ms=4)
            ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
            ax.set_xlabel("tolerance-F1 (2 px), %"); ax.set_title(fs.upper(), fontsize=10)
        fig.tight_layout()
        for ext in ("png", "pdf"): fig.savefig(a.out / f"fig_v4_fresh.{ext}", dpi=200)
        plt.close(fig)
    if pr:
        sel = [r for r in pr if (r["dataset"] != "DeepCrack test" and r["metric"] == "tolf1")
               or (r["dataset"] == "DeepCrack test" and r["metric"] == ("tolf1" if "thin" in r["comparison"] else "dice"))]
        fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(sel) + 1))
        for i, r in enumerate(sel):
            c = "#2e7d32" if r["ci_low"] > 0 else "#c62828" if r["ci_high"] < 0 else "#757575"
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=c, lw=2); ax.plot(r["diff"], i, "o", color=c)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(sel))); ax.set_yticklabels([f"{r['comparison']} ({r['dataset']}, {r['metric']})" for r in sel], fontsize=7)
        ax.invert_yaxis(); ax.set_xlabel("B - A, points (95% group-bootstrap CI)"); fig.tight_layout()
        for ext in ("png", "pdf"): fig.savefig(a.out / f"fig_v4_paired.{ext}", dpi=200)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for m in methods:
        rr = [r for r in dc_rows if r["method"] == m["name"]]
        x, y = np.mean([r["merges_tip"] for r in rr]), np.mean([r["cont"] for r in rr])
        ax.plot(x, y, "o", color="#3b6ea8" if m["family"] == "v3" else "#9a9a9a")
        ax.annotate(m["name"], (x, y), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("tip-aware merges on DeepCrack test (lower is better)"); ax.set_ylabel("continuous paths of 343 (higher is better)")
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(a.out / f"fig_v4_tradeoff.{ext}", dpi=200)
    plt.close(fig)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Tables and figures in {a.out}")


if __name__ == "__main__":
    main()

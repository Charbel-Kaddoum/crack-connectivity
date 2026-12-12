"""Score false bridges (and, for the trade-off, broken paths) on the frozen transfer-set sites. CPU, minutes.

    python score_bridges.py                 (after make_bridge_sites.py freeze)

What it does
  * Reads bridges/bridge_sites_frozen.json and checks its SHA-256.
  * Models are FROZEN: each uses its saved 4-view probability maps and its frozen DeepCrack-validation
    threshold (matched to the v2 Baseline FP rate), looked up in results_v7, v6, v5, v4 frozen files.
    No training, no new threshold, no choice is made from these labels.
      CRKWH100 / CrackLS315 maps: runs_v3/<run>/probs_fresh_<set>_tta.npz
      LSU iPhone maps (only if LSU sites exist): results_sealed_v7/maps/ (READ ONLY; the sealed scoring
      is not touched and not re-run). Only the models frozen in frozen_final_v7.json have LSU maps.
  * Separation site outcome (same rule as the DeepCrack sites, common.site_outcome):
      false_bridge  = an 8-connected predicted path joins the two anchor disks inside the site crop
      separate      = both anchors detected, not joined
      endpoint_miss = at least one anchor not detected (cannot bridge; reported so that a model
                      cannot look good just by missing cracks)
    Continuity sites (automatic): continuous / broken / endpoint_miss.
  * Seed models: per-site value = fraction of seeds; ensembles: 0/1.
  * Paired comparisons: difference in false-bridge rate (and in bridges among detected pairs, and in
    broken paths) with a 95% cluster bootstrap over image groups (10,000 draws), plus discordant counts.

Outputs (results_bridges/): table_bridges.md, summary_bridges.csv, paired_bridges.csv, per_site.csv,
fig_bridges_tradeoff.png/.pdf, gallery_bridges_XX.png (each separate site with every model's mask),
SCORED_BRIDGES.json (which blocks re-freezing the sites).
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from common import closing, site_outcome

DEFAULT_MODELS = [("ResNet-34 U-Net", "r34"), ("R34 + Skeleton Recall", "r34_srec"),
                  ("Ensemble R34 (v6 pick)", "ens_r34"), ("Ensemble mix + AdaBN (v7 pick)", "ens_mix_adabn"),
                  ("R34 + DINOv2", "r34dino")]
# v2 proposal models: (label, prefix, names they carry in the frozen files)
V2_MODELS = [("v2 Baseline U-Net", "v2_base", ("Baseline U-Net", "v2 Baseline")),
             ("v2 Baseline + closing 7x7", "v2_close", ("Baseline + closing 7x7", "v2 Closing 7x7 (matched FP)")),
             ("v2 Baseline + soft-clDice", "v2_cldice", ("Baseline + soft-clDice", "v2 soft-clDice (matched FP)"))]
PAIRS = [("r34", "v2_base"), ("v2_close", "v2_base"), ("v2_cldice", "v2_base"), ("r34_srec", "r34"), ("ens_r34", "r34"), ("ens_mix_adabn", "r34"), ("ens_mix_adabn", "ens_r34"),
         ("r34dino", "r34")]


# ----------------------------------------------------------------------------- models and maps
def find_method(prefix, frozen_files):
    pat = re.compile(rf"^{re.escape(prefix)}_s\d+$")
    for f in frozen_files:
        for m in json.loads(f.read_text(encoding="utf-8"))["methods"]:
            runs = m.get("runs", [])
            if m.get("family", "v3") == "v3" and runs and all(pat.match(r) for r in runs):
                return dict(m, source=str(f))
    return None


def find_v2(names, frozen_files):
    for f in frozen_files:
        for m in json.loads(f.read_text(encoding="utf-8"))["methods"]:
            if m.get("family") == "v2" and m["name"] in names:
                return dict(m, source=str(f))
    return None


class V2Maps:
    """v2 maps: crack_v2/runs/<run>/probs_fresh_<set>.npz (made in v3), else bridges/maps_v2/<run>__<set>.npz
    (made by predict_v2_bridges.py)."""
    def __init__(self, v2_runs, extra, run):
        self.v2_runs, self.extra, self.run, self.open = Path(v2_runs), Path(extra), run, {}

    def get(self, ds, key):
        if ds not in self.open:
            self.open[ds] = [np.load(f) for f in (self.v2_runs / self.run / f"probs_fresh_{ds}.npz",
                                                  self.extra / f"{self.run}__{ds}.npz") if f.exists()]
        for z in self.open[ds]:
            if key in z.files:
                return z[key]
        return None


class DevMaps:
    """Lazy per-image access to runs_v3/<run>/probs_fresh_<set><view>.npz, falling back to
    bridges/maps_v3/<run>__<set>.npz (made by predict_missing_bridges.py, same 4-view recipe)."""
    def __init__(self, runs, run, view, extra=Path("bridges/maps_v3")):
        self.runs, self.run, self.view, self.extra, self.open = Path(runs), run, view, Path(extra), {}

    def get(self, ds, key):
        if ds not in self.open:
            self.open[ds] = [np.load(f) for f in (self.runs / self.run / f"probs_fresh_{ds}{self.view}.npz",
                                                  self.extra / f"{self.run}__{ds}.npz") if f.exists()]
        for z in self.open[ds]:
            if key in z.files:
                return z[key]
        return None


class SealedMaps:
    """Rebuild one frozen v7 variant per image from results_sealed_v7/maps (read only), exactly like
    post_v7.evaluate_recipe / mean_maps, but one image at a time to save memory."""
    def __init__(self, maps_dir, recipe):
        self.dir, self.recipe, self.open = Path(maps_dir), recipe, {}

    def _model(self, run, adabn, ds, key):
        f = self.dir / f"{run}{'__adabn' if adabn else ''}__{ds}.npz"
        if f not in self.open:
            self.open[f] = np.load(f) if f.exists() else None
        z = self.open[f]
        if z is None or key not in z.files:
            raise KeyError(str(f))
        return z[key]

    def _eval(self, r, ds, key):
        if r["op"] == "model":
            return self._model(r["run"], r["adabn"], ds, key)
        if r["op"] == "hysteresis":
            from post_v7 import hyst_map
            return hyst_map(self._eval(r["of"], ds, key))
        ms = [self._eval(m, ds, key) for m in r["members"]]
        return np.round(sum(w * m.astype(np.float32) for w, m in zip(r["weights"], ms))).clip(0, 255).astype(np.uint8)

    def get(self, ds, key):
        try:
            return self._eval(self.recipe, ds, key)
        except KeyError:
            return None


TOL = 2          # px; the project's standard tolerance (tol-F1 uses the same 2 px)
COVER = 0.5      # a reference piece counts as found if >= half of it (inside the window) is within TOL of the prediction
NEAR = 25        # px around the anchor = the largest gap a candidate pair can have
HALF = 60        # 120 x 120 px window around the pair, the same window as the review sheets

RULE_TEXT = {
    "piece": ("CENTRE-LINE rule (main): inside the 120 x 120 px window of the review sheets, each reference crack "
              "piece is reduced to its centre-line; the piece counts as FOUND if at least 50% of its centre-line (in the window, or within 25 px of its "
              "anchor, the part next to the gap) has prediction within (local annotation half-width + 2 px), i.e. the model drew that crack inside its "
              "annotation, give or take 2 px. Works for thin (CRKWH100, CrackLS315) and wide (LSU) annotations alike. "
              "A pair is JOINED (false bridge) if one 8-connected predicted component in the window comes within 2 px "
              "of both pieces. Continuity sites: anchor disks widened to the annotation half-width + 2 px."),
    "strict": ("STRICT CENTRE-LINE rule (sensitivity check): as the centre-line rule but WITHOUT the 25 px clause, "
               "so a crack counts as found only if at least 50% of its whole centre-line in the 120 px window is drawn "
               "(within annotation half-width + 2 px). Continuity sites as in the centre-line rule."),
    "anchor": ("ANCHOR rule (first version): a piece counts as found only if the prediction touches a 3-px disk at "
               "its anchor point; joined = a predicted path links the two disks inside the small site crop. Too strict "
               "when the prediction stops a few px short of the annotated tip, so it undercounts found pairs."),
}


def site_window(s, shape, half=HALF):
    cy, cx = (s["ay"] + s["by"]) // 2, (s["ax"] + s["bx"]) // 2
    return max(0, cy - half), min(shape[0], cy + half), max(0, cx - half), min(shape[1], cx + half)


def outcome_piece(mask, s, ref_labels, local_clause=True):
    """CENTRE-LINE rule. Works the same for 1-px centre-line annotations (CRKWH100, CrackLS315) and wide
    annotations (LSU): each reference piece is reduced to its centre-line, and a centre-line point counts as
    covered if the prediction comes within (local half-width of the annotation + TOL) of it, i.e. the prediction
    lies inside the annotated crack, give or take 2 px. Separation: endpoint_miss / separate / false_bridge."""
    from scipy import ndimage
    from common import EIGHT, skeleton
    y0, y1, x0, x1 = site_window(s, mask.shape)
    w, L = mask[y0:y1, x0:x1], ref_labels[y0:y1, x0:x1]
    half_w = ndimage.distance_transform_edt(L > 0)            # distance to background = local half-width
    if s["kind"] != "separation":
        hw = max(half_w[s["ay"] - y0, s["ax"] - x0], half_w[s["by"] - y0, s["bx"] - x0])
        return site_outcome(mask, dict(s, radius=int(np.ceil(max(s["radius"], hw) + TOL))))
    la, lb = ref_labels[s["ay"], s["ax"]], ref_labels[s["by"], s["bx"]]
    if not w.any():
        return "endpoint_miss"
    d_pred = ndimage.distance_transform_edt(~w)
    near = []
    for lab in (la, lb):
        piece = L == lab
        cl = skeleton(piece) & piece
        if not cl.any():
            cl = piece
        ok = d_pred <= half_w + TOL
        ay, ax = (s["ay"], s["ax"]) if lab == la else (s["by"], s["bx"])
        yy, xx = np.ogrid[y0:y1, x0:x1]
        local = cl & ((yy - ay) ** 2 + (xx - ax) ** 2 <= NEAR ** 2)   # the part of the crack next to the gap
        if not cl.any() or ((ok[cl].mean() < COVER) and (not local_clause or not local.any() or ok[local].mean() < COVER)):
            return "endpoint_miss"
        near.append(ndimage.distance_transform_edt(~piece) <= TOL)
    comps, _ = ndimage.label(w, EIGHT)
    ids_a = set(np.unique(comps[near[0] & w])) - {0}
    ids_b = set(np.unique(comps[near[1] & w])) - {0}
    return "false_bridge" if ids_a & ids_b else "separate"


def site_paths(sites):
    """(photo, mask) path per (dataset, key)."""
    paths = {(s["dataset"], s["key"]): (s["photo_path"], s["mask_path"]) for s in sites if s.get("photo_path")}
    for f in (Path("ext/index.json"), Path("ext_sealed_v7/index.json")):
        if f.exists():
            idx = json.loads(f.read_text(encoding="utf-8"))
            root = Path(idx.get("root", "."))
            for r in idx["records"]:
                name = Path(r["image"]).name
                for key in (name, f"{r['dataset']}__{name}"):
                    paths.setdefault((r["dataset"], key), (str(root / r["image"]), str(root / r["mask"])))
    return paths


def bootstrap(per_site_a, per_site_b, groups, ratio_den_a=None, ratio_den_b=None, draws=10000, seed=2026):
    """Cluster bootstrap over groups. Plain mean difference, or (with denominators) difference of ratios of sums."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    def sums(v):
        return np.bincount(inv, weights=np.asarray(v, float), minlength=len(uniq))
    na, nb = sums(per_site_a), sums(per_site_b)
    da = sums(ratio_den_a) if ratio_den_a is not None else sums(np.ones(len(groups)))
    db = sums(ratio_den_b) if ratio_den_b is not None else da
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(draws, len(uniq)))
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = na[idx].sum(1) / da[idx].sum(1) - nb[idx].sum(1) / db[idx].sum(1)
        point = na.sum() / da.sum() - nb.sum() / db.sum()
    stats = stats[np.isfinite(stats)]
    if not len(stats) or not np.isfinite(point):
        return (np.nan,) * 3
    return 100 * float(point), 100 * float(np.percentile(stats, 2.5)), 100 * float(np.percentile(stats, 97.5))


# ----------------------------------------------------------------------------- main
def common_args(ap):
    ap.add_argument("--sites", type=Path, default=Path("bridges/bridge_sites_frozen.json"))
    ap.add_argument("--runs", type=Path, default=Path("runs_v3"))
    ap.add_argument("--frozen", type=Path, nargs="+",
                    default=[Path("results_v7/frozen_v7.json"), Path("results_v6/frozen_v6.json"),
                             Path("results_v5/frozen_v5.json"), Path("results_v4/frozen_v4.json")])
    ap.add_argument("--final-v7", type=Path, default=Path("frozen_final_v7.json"))
    ap.add_argument("--sealed-maps", type=Path, default=Path("results_sealed_v7/maps"))
    ap.add_argument("--models", nargs="+", default=None,
                    help="prefixes (default all: v2_base v2_close v2_cldice r34 r34_srec ens_r34 ens_mix_adabn r34dino)")
    ap.add_argument("--v2-folder", type=Path, default=None, help="crack_v2 folder (default: from results_v3 frozen file)")
    ap.add_argument("--v2-maps", type=Path, default=Path("bridges/maps_v2"))
    ap.add_argument("--v3-maps", type=Path, default=Path("bridges/maps_v3"))


def load_models(a, dev_sets, lsu_sets):
    """Every frozen model with its map sources and threshold."""
    frozen_files = [f for f in a.frozen if f.exists()]
    if not frozen_files:
        raise SystemExit("No frozen_v*.json found (results_v7/frozen_v7.json ...). Run from inside crack_v3.")
    final = json.loads(a.final_v7.read_text(encoding="utf-8")) if a.final_v7.exists() else {"models": []}
    wanted = [(l, p) for l, p in DEFAULT_MODELS if a.models is None or p in a.models]
    wanted += [(p, p) for p in (a.models or []) if p not in {q for _, q in DEFAULT_MODELS} | {q for _, q, _ in V2_MODELS}]

    models = []          # each: label, prefix, threshold, variants {variant: {dataset: maps}}
    for label, prefix in wanted:
        m = find_method(prefix, frozen_files)
        if m is None:
            print(f"skip {label}: no frozen threshold for runs '{prefix}_s*' in {[str(f) for f in frozen_files]}")
            continue
        variants = {}
        for run in m["runs"]:
            v = run.rsplit("_s", 1)[1]
            src = DevMaps(a.runs, run, m.get("view", "_tta"), a.v3_maps)
            variants[v] = {ds: src for ds in dev_sets + lsu_sets}     # LSU replaced below if v7 maps exist
        fm = next((x for x in final["models"] if x.get("prefix") == prefix), None)
        lsu_note = "LSU maps from predict_missing_bridges.py"
        if fm and lsu_sets:
            if abs(fm["threshold"] - m["threshold"]) > 1e-6:
                print(f"  note {label}: threshold {m['threshold']} (dev) vs {fm['threshold']} (frozen_final_v7); using each where it applies")
            for per_ds in variants.values():
                for ds in lsu_sets:
                    per_ds.pop(ds, None)
            for v, rec in fm["variants"].items():
                if v == "ens" and len(m["runs"]) == 1:          # same ensemble: keep one variant key
                    v = m["runs"][0].rsplit("_s", 1)[1]
                for ds in lsu_sets:
                    variants.setdefault(v, {})[ds] = (SealedMaps(a.sealed_maps, rec), fm["threshold"])
            lsu_note = "LSU maps from results_sealed_v7 (read only)"
        models.append(dict(label=label, prefix=prefix, threshold=m["threshold"], source=m["source"],
                           variants=variants, lsu=lsu_note))
        print(f"{label:34s} {len(variants)} variant(s)  threshold {m['threshold']:.4f}  from {m['source']}  [{lsu_note}]")
    v2 = a.v2_folder
    if v2 is None and Path("results_v3/frozen_v3_before_pretrain.json").exists():
        v2 = Path(json.loads(Path("results_v3/frozen_v3_before_pretrain.json").read_text())["v2_folder"])
    for label, prefix, names in V2_MODELS:
        if a.models is not None and prefix not in a.models:
            continue
        m = find_v2(names, frozen_files)
        if m is None or v2 is None:
            print(f"skip {label}: no frozen v2 threshold or no crack_v2 folder")
            continue
        variants = {}
        for run in m["runs"]:
            src = V2Maps(v2 / "runs", a.v2_maps, run)
            variants[run.rsplit("_s", 1)[1]] = {ds: src for ds in dev_sets + lsu_sets}
        models.append(dict(label=label, prefix=prefix, threshold=m["threshold"], kernel=m.get("kernel", 0),
                           source=m["source"], variants=variants, lsu="v2 maps (predict_v2_bridges.py)"))
        print(f"{label:34s} {len(variants)} seeds  threshold {m['threshold']:.4f}  closing {m.get('kernel', 0)}  from {m['source']}")
    order = [p for _, p, _ in V2_MODELS] + [p for _, p in DEFAULT_MODELS]
    models.sort(key=lambda m: order.index(m["prefix"]) if m["prefix"] in order else len(order))
    if not models:
        raise SystemExit("No models found.")
    return models


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap)
    ap.add_argument("--out", type=Path, default=Path("results_bridges"))
    ap.add_argument("--gallery", type=int, default=0, help="old-style mask gallery (anchor rule); show_bridges.py is the better view")
    a = ap.parse_args()
    t0 = time.time()

    F = json.loads(a.sites.read_text(encoding="utf-8"))
    if hashlib.sha256(json.dumps(F["sites"], sort_keys=True).encode()).hexdigest() != F["sha256"]:
        raise SystemExit(f"{a.sites} was edited after freezing (SHA-256 differs). Stop and check.")
    sites = F["sites"]
    print(f"sites frozen {F['frozen_at_utc']}: {F['counts']['separate']} separation, {F['counts']['continuity']} continuity")
    datasets = sorted({s["dataset"] for s in sites})
    dev_sets = [d for d in datasets if not d.startswith("lsu")]
    lsu_sets = [d for d in datasets if d.startswith("lsu")]

    models = load_models(a, dev_sets, lsu_sets)

    # ---------------- outcomes per site, model, variant
    per_site = []        # rows: site, dataset, group, kind, model, n, bridge/separate/miss or cont/broken/miss fractions
    missing = {}
    by_key = {}
    for s in sites:
        by_key.setdefault((s["dataset"], s["key"]), []).append(s)
    masks_for_gallery = {}
    gal_ids = [s["site"] for s in sites if s["kind"] == "separation"][:a.gallery]
    from PIL import Image
    from scipy import ndimage
    from common import EIGHT
    paths = site_paths(sites)
    ref_lab = {}
    for (ds, key) in by_key:
        p = paths.get((ds, key))
        if p is None:
            raise SystemExit(f"Cannot find the reference mask for {ds} {key}")
        ref_lab[(ds, key)] = ndimage.label(np.array(Image.open(p[1]).convert("L")) > 127, EIGHT)[0]
    per_rule = {"piece": [], "strict": [], "anchor": []}
    for m in models:
        accs = {"piece": {}, "strict": {}, "anchor": {}}
        for (ds, key), ss in by_key.items():
            for v, per_ds in m["variants"].items():
                src = per_ds.get(ds)
                if src is None:
                    continue
                maps, thr = src if isinstance(src, tuple) else (src, m["threshold"])
                q = maps.get(ds, key)
                if q is None:
                    missing.setdefault((m["label"], ds), 0)
                    missing[(m["label"], ds)] += 1
                    continue
                mask = closing(q.astype(np.float32) / 255 >= thr - 1e-9, m.get("kernel", 0))
                for s in ss:
                    accs["anchor"].setdefault(s["site"], []).append(site_outcome(mask, s))
                    accs["piece"].setdefault(s["site"], []).append(outcome_piece(mask, s, ref_lab[(ds, key)]))
                    accs["strict"].setdefault(s["site"], []).append(
                        outcome_piece(mask, s, ref_lab[(ds, key)], local_clause=False))
                    if s["site"] in gal_ids and (m["label"], s["site"]) not in masks_for_gallery:
                        masks_for_gallery[(m["label"], s["site"])] = mask[s["y0"]:s["y1"], s["x0"]:s["x1"]].copy()
        for rule, acc in accs.items():
          for s in sites:
            o = acc.get(s["site"])
            if not o:
                continue
            n = len(o)
            row = dict(site=s["site"], dataset=s["dataset"], group=s["group"], kind=s["kind"], model=m["label"],
                       prefix=m["prefix"], variants=n)
            if s["kind"] == "separation":
                row.update(bridge=o.count("false_bridge") / n, separate=o.count("separate") / n,
                           miss=o.count("endpoint_miss") / n)
            else:
                row.update(continuous=o.count("continuous") / n, broken=o.count("broken") / n,
                           miss=o.count("endpoint_miss") / n)
            per_rule[rule].append(row)
        print(f"scored {m['label']}", flush=True)
    per_site = per_rule["piece"]
    n_sites = len(sites)
    cover = []
    for m in models:
        got = sum(1 for r in per_site if r["model"] == m["label"])
        cover.append(f"| {m['label']} | {got} / {n_sites} |")
    complete = all(sum(1 for r in per_site if r["model"] == m["label"]) == n_sites for m in models)
    print("COMPLETE: every model scored on every site." if complete else
          "NOT COMPLETE: some models lack maps (see WARNING lines and the coverage table).")
    for (lab, ds), n in missing.items():
        print(f"WARNING: {lab} has no map for {n} site images in {ds} (those sites are skipped for it); run "
              + ("predict_v2_bridges.py" if lab.startswith("v2") else "predict_missing_bridges.py") + " first")

    a.out.mkdir(exist_ok=True)
    for rule, suffix in (("anchor", "_anchor_rule"), ("strict", "_strict_rule"), ("piece", "")):
        summary, blocks = report(a, F, sites, models, per_rule[rule], dev_sets, lsu_sets, cover, suffix, RULE_TEXT[rule])
    try:
        figure(a.out, summary, blocks[0][0])
    except Exception as e:  # figure is optional
        print("figure skipped:", e)
    if a.gallery:
        gallery(a.out, [s for s in sites if s["site"] in gal_ids], models, masks_for_gallery, by_key)
    (a.out / "SCORED_BRIDGES.json").write_text(json.dumps(dict(
        scored_at=time.strftime("%Y-%m-%d %H:%M:%S"), sites_sha256=F["sha256"], rules=RULE_TEXT,
        models=[dict(label=m["label"], threshold=m["threshold"], kernel=m.get("kernel", 0), source=m["source"],
                     lsu=m["lsu"]) for m in models]),
        indent=1), encoding="utf-8")
    print(f"Done in {time.time() - t0:.0f} s. Results in {a.out} (main = CENTRE-LINE rule; *_strict_rule = without the 25 px clause; *_anchor_rule = first version)")


def report(a, F, sites, models, per_site, dev_sets, lsu_sets, cover, suffix, rule_text):
    write_csv(a.out / f"per_site{suffix}.csv", per_site)

    # ---------------- summary tables (dev sets pooled, each dev set, each LSU set)
    blocks = []
    if len(dev_sets) > 1:
        blocks.append(("CRKWH100 + CrackLS315 (pooled)", dev_sets))
    blocks += [(d, [d]) for d in dev_sets] + [(d + " (sealed set, already scored once; measurement only)", [d]) for d in lsu_sets]
    summary, lines = [], []
    for title, dss in blocks:
        sep_ids = [s["site"] for s in sites if s["kind"] == "separation" and s["dataset"] in dss]
        con_ids = [s["site"] for s in sites if s["kind"] == "continuity" and s["dataset"] in dss]
        lines += [f"\n**{title}**: {len(sep_ids)} human-checked separate pairs, {len(con_ids)} automatic continuity sites\n",
                  "| Model | Seeds | False bridges (% of pairs) | Bridges among detected pairs (%) | Pair anchor missed (%) "
                  "| Paths continuous (%) | Paths broken (%) | Path anchor missed (%) | Broken among detected paths (%) |", "|---" * 9 + "|"]
        for m in models:
            rs = [r for r in per_site if r["model"] == m["label"] and r["dataset"] in dss]
            sp = [r for r in rs if r["kind"] == "separation"]
            cp = [r for r in rs if r["kind"] == "continuity"]
            if not sp and not cp:
                continue
            br = np.mean([r["bridge"] for r in sp]) if sp else np.nan
            det = np.sum([r["bridge"] + r["separate"] for r in sp])
            brd = np.sum([r["bridge"] for r in sp]) / det if det else np.nan
            ms = np.mean([r["miss"] for r in sp]) if sp else np.nan
            ct = np.mean([r["continuous"] for r in cp]) if cp else np.nan
            bk = np.mean([r["broken"] for r in cp]) if cp else np.nan
            cm = np.mean([r["miss"] for r in cp]) if cp else np.nan
            bkd = bk / (bk + ct) if cp and (bk + ct) > 0 else np.nan
            nv = max([r["variants"] for r in rs])
            summary.append(dict(block=title, model=m["label"], seeds=nv, sep_pairs=len(sp), false_bridge_pct=100 * br,
                                bridge_given_detected_pct=100 * brd, pair_miss_pct=100 * ms, cont_sites=len(cp),
                                continuous_pct=100 * ct, broken_pct=100 * bk, path_miss_pct=100 * cm,
                                broken_given_detected_pct=100 * bkd))
            f = lambda x: "–" if not np.isfinite(x) else f"{100 * x:.1f}"
            lines.append(f"| {m['label']} | {nv} | {f(br)} | {f(brd)} | {f(ms)} | {f(ct)} | {f(bk)} | {f(cm)} | {f(bkd)} |")
    write_csv(a.out / f"summary_bridges{suffix}.csv", summary)

    # ---------------- paired comparisons
    by = {}
    for r in per_site:
        by[(r["prefix"], r["site"])] = r
    present = {m["prefix"]: m["label"] for m in models}
    paired = []
    plines = ["\n**Paired differences (A − B), percentage points, 95% cluster bootstrap over image groups.** "
              "\\* = interval excludes 0. Discordant = pairs where only A bridges / only B bridges (majority of seeds).\n",
              "| Block | A | B | Pairs | Δ false bridges | Δ bridges among detected | Discordant A-only / B-only "
              "| Δ broken paths |", "|---" * 8 + "|"]
    for title, dss in blocks:
        for pa, pb in PAIRS:
            if pa not in present or pb not in present:
                continue
            sp = [s for s in sites if s["kind"] == "separation" and s["dataset"] in dss
                  and (pa, s["site"]) in by and (pb, s["site"]) in by]
            cp = [s for s in sites if s["kind"] == "continuity" and s["dataset"] in dss
                  and (pa, s["site"]) in by and (pb, s["site"]) in by]
            if len(sp) < 2:
                continue
            A = [by[(pa, s["site"])] for s in sp]
            B = [by[(pb, s["site"])] for s in sp]
            g = [s["group"] for s in sp]
            d1 = bootstrap([r["bridge"] for r in A], [r["bridge"] for r in B], g)
            d2 = bootstrap([r["bridge"] for r in A], [r["bridge"] for r in B], g,
                           [r["bridge"] + r["separate"] for r in A], [r["bridge"] + r["separate"] for r in B])
            only_a = sum(x["bridge"] > 0.5 and y["bridge"] <= 0.5 for x, y in zip(A, B))
            only_b = sum(y["bridge"] > 0.5 and x["bridge"] <= 0.5 for x, y in zip(A, B))
            d3 = (bootstrap([by[(pa, s["site"])]["broken"] for s in cp], [by[(pb, s["site"])]["broken"] for s in cp],
                            [s["group"] for s in cp]) if len(cp) >= 2 else (np.nan,) * 3)
            row = dict(block=title, a=present[pa], b=present[pb], pairs=len(sp),
                       bridge_diff=d1[0], bridge_lo=d1[1], bridge_hi=d1[2],
                       bridge_det_diff=d2[0], bridge_det_lo=d2[1], bridge_det_hi=d2[2],
                       only_a=only_a, only_b=only_b, broken_diff=d3[0], broken_lo=d3[1], broken_hi=d3[2])
            paired.append(row)
            fmt = lambda d: "–" if not np.isfinite(d[0]) else (f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"
                                                               + ("\\*" if d[1] > 0 or d[2] < 0 else ""))
            plines.append(f"| {title.split(' (')[0]} | {present[pa]} | {present[pb]} | {len(sp)} | {fmt(d1)} | {fmt(d2)} "
                          f"| {only_a} / {only_b} | {fmt(d3)} |")
    write_csv(a.out / f"paired_bridges{suffix}.csv", paired)

    head = (f"False bridges on human-checked separate crack pairs, transfer sets. Sites frozen "
            f"{F['frozen_at_utc']} (sha {F['sha256'][:12]}) from reference masks, labelled before any prediction "
            "was viewed. Models frozen; thresholds = frozen DeepCrack-validation thresholds (no tuning). "
            "Seed models: mean over seeds. Continuity sites are automatic (two points ~80 px apart on one "
            "annotated crack). The labels are a measurement only and were not used for any choice.\n")
    if F.get("history"):
        head += ("Freeze history: " + "; ".join(f"{h.get('action', 'refreeze')} at {h['at']}"
                 + (f" (earlier freeze {h['previous_frozen_at']}, {h['previous_counts']['separate']} separate pairs, labels kept)"
                    if h.get("previous_counts") else "") for h in F["history"]) + ".\n")
    head += "\n**Rule:** " + rule_text + "\n"
    cov = ["\n**Coverage** (sites scored per model; every model should have all of them)\n", "| Model | Sites |", "|---|---|"] + cover
    (a.out / f"table_bridges{suffix}.md").write_text(head + "\n".join(cov) + "\n" + "\n".join(lines) + "\n"
                                                    + "\n".join(plines) + "\n", encoding="utf-8")
    print(f"\n===== {rule_text.split(' (')[0]} =====\n" + "\n".join(lines) + "\n" + "\n".join(plines))
    return summary, blocks


def write_csv(path, rows):
    import csv
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def figure(out, summary, block):
    """Bridges vs broken paths, one dot per model (the trade-off: path repair vs false joins)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in summary if r["block"] == block and np.isfinite(r["false_bridge_pct"]) and np.isfinite(r["broken_pct"])]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.scatter([r["broken_pct"] for r in rows], [r["false_bridge_pct"] for r in rows], s=60, color="#257de0",
               edgecolor="white", linewidth=2, zorder=3)
    for r in rows:
        ax.annotate(r["model"], (r["broken_pct"], r["false_bridge_pct"]), xytext=(6, 4), textcoords="offset points",
                    fontsize=8, color="#191919")
    ax.set_xlabel("Broken paths on continuity sites (%)  ← better", color="#666666")
    ax.set_ylabel("False bridges on separate pairs (%)  ← better", color="#666666")
    ax.set_title(block, fontsize=9, loc="left", color="#191919")
    ax.grid(alpha=0.25, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_bridges_tradeoff.{ext}", dpi=150)
    plt.close(fig)


def gallery(out, sites, models, masks, by_key, per_sheet=6):
    """Each separate site: reference crop + each model's thresholded mask (red ring = joined)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage
    from common import EIGHT
    for f in out.glob("gallery_bridges_*.png"):
        f.unlink()
    labels = [m["label"] for m in models]
    for start in range(0, len(sites), per_sheet):
        chunk = sites[start:start + per_sheet]
        fig, axes = plt.subplots(len(chunk), len(labels), figsize=(2.3 * len(labels), 2.4 * len(chunk)))
        axes = np.atleast_2d(axes)
        for row, s in zip(axes, chunk):
            for ax, lab in zip(row, labels):
                mk = masks.get((lab, s["site"]))
                ax.axis("off")
                if mk is None:
                    ax.set_title(f"{lab}\n(no map)", fontsize=7)
                    continue
                o = site_outcome(np.pad(mk, ((s["y0"], 0), (s["x0"], 0))), s)
                ax.imshow(mk, cmap="gray", interpolation="nearest")
                for px, py, c in ((s["ax"], s["ay"], "cyan"), (s["bx"], s["by"], "orange")):
                    ax.add_patch(plt.Circle((px - s["x0"], py - s["y0"]), s["radius"] + 1, fill=False, color=c, lw=1.2))
                ax.set_title(f"#{s['site']} {lab}\n{o.replace('_', ' ')}", fontsize=7,
                             color="#ec4647" if o == "false_bridge" else "#191919")
        fig.tight_layout()
        fig.savefig(out / f"gallery_bridges_{start // per_sheet + 1:02d}.png", dpi=100)
        plt.close(fig)


if __name__ == "__main__":
    main()

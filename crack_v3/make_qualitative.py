"""Qualitative side-by-side figures for the paper: photo | ground truth | v2 baseline | v3 primary.

Run it from the crack_v3 folder AFTER evaluate_v3_test.py (and evaluate_fresh.py for the fresh rows):

    python make_qualitative.py --data D --manifest M
    python make_qualitative.py --data D --manifest M --fresh crkwh100
    python make_qualitative.py --data D --manifest M --images 11125-3.jpg 11215-15.jpg IMG_6536-1.jpg

It only reads files that already exist: results_v3/frozen_v3.json (thresholds, run names, v2 folder),
the saved probability maps (v2: <v2>/runs/baseline_s<seed>/probs_test.npz, v3: runs_v3/r34_s<seed>/
probs_test_tta.npz) and <v2>/sites/test_sites_frozen.json. No model is loaded and nothing is re-chosen:
the thresholds are the frozen, FP-matched ones.

What is drawn on each prediction panel (photo dimmed to grey underneath):
    white   predicted crack pixel that is on the reference (fresh sets: within 2 px of it)
    red     false positive
    blue    reference crack pixel the model missed
    yellow box   DeepCrack: a marked continuity path that the model BREAKS (anchors as small circles)
                 fresh sets: a reference crack that the model splits into 2+ pieces (fragmented)
    magenta box  DeepCrack: a human-checked separation pair that the model BRIDGES
    orange outline  a predicted piece that joins two reference cracks more than 4 px apart
                    (the gap-tolerant false merge counted in the tables)

Images are picked automatically by fixed rules (one seed, default 42), unless --images is given:
    DeepCrack: "repair"  = most marked paths broken by v2 and continuous with v3
               "merge"   = largest increase in gap-tolerant merges (v3 minus v2)  -> the honest failure
               "loss"    = largest per-image Dice drop (v3 minus v2)
    fresh:     "gain"    = largest tolerance-F1 gain, "typical" = median gain,
               "fragment"= largest increase in fragmented reference cracks

Outputs (results_v3/qualitative/):
    fig_qualitative_deepcrack.png/.pdf   (or fig_qualitative_<fresh>.png/.pdf), 3 rows x 4 columns
    single/<image>.png                    one row per picked image, for slides
    picks_<dataset>.csv                   which image, why, and its numbers (use them in the caption)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from common import EIGHT, image_id, load_manifest, read_pair, site_outcome

WHITE, RED, BLUE = (1.0, 1.0, 1.0), (0.93, 0.27, 0.28), (0.25, 0.65, 1.0)
YELLOW, MAGENTA, ORANGE = "#ffd400", "#ff3df5", "#ff8c1a"


# ----------------------------------------------------------------------------- data
def load_npz(path):
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run predict_v3.py first (see README).")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def method(frozen, name):
    for m in frozen["methods"]:
        if m["name"] == name:
            return m
    raise SystemExit(f"'{name}' is not in frozen_v3.json")


def run_for_seed(m, seed):
    for r in m["runs"]:
        if r.endswith(f"_s{seed}"):
            return r
    raise SystemExit(f"{m['name']} has no run for seed {seed}: {m['runs']}")


def maps_path(frozen, m, seed, tag, runs_v3):
    run = run_for_seed(m, seed)
    folder = Path(frozen["v2_folder"]) / "runs" / run if m["family"] == "v2" else runs_v3 / run
    return folder / f"probs_{tag}{m.get('view', '')}.npz"


def to_mask(q, m):
    from common import closing
    return closing(q.astype(np.float32) / 255.0 >= m["threshold"] - 1e-9, m.get("kernel", 0))


# ----------------------------------------------------------------------------- analysis
def merged_components(pred, ref, tol=2):
    """Predicted components joining two reference crack groups (same rule as common.component_metrics)."""
    rl, nr = ndimage.label(ref, EIGHT)
    pl, npd = ndimage.label(pred, EIGHT)
    if nr == 0 or npd == 0:
        return np.zeros_like(pred)
    grouped, _ = ndimage.label(ndimage.binary_dilation(ref, EIGHT, iterations=tol), EIGHT)
    g = np.where(rl > 0, grouped, 0)
    both = (g > 0) & (pl > 0)
    pairs = np.unique(g[both].astype(np.int64) * (npd + 1) + pl[both])
    per_pred = np.bincount(pairs % (npd + 1), minlength=npd + 1)
    bad = np.flatnonzero(per_pred >= 2)
    return np.isin(pl, bad[bad > 0])


def fragmented_boxes(pred, ref):
    """Bounding boxes of reference components touched by 2+ predicted components."""
    rl, nr = ndimage.label(ref, EIGHT)
    pl, npd = ndimage.label(pred, EIGHT)
    boxes = []
    for lab, sl in enumerate(ndimage.find_objects(rl), start=1):
        touched = np.unique(pl[sl][(rl[sl] == lab) & (pl[sl] > 0)])
        if len(touched) >= 2:
            boxes.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    return boxes


def dice(pred, ref):
    tp = np.count_nonzero(pred & ref)
    s = np.count_nonzero(pred) + np.count_nonzero(ref)
    return 2 * tp / s if s else 1.0


def tol_f1(pred, ref, tol=2):
    if not pred.any() or not ref.any():
        return 0.0
    p = float((ndimage.distance_transform_edt(~ref)[pred] <= tol).mean())
    r = float((ndimage.distance_transform_edt(~pred)[ref] <= tol).mean())
    return 2 * p * r / (p + r) if p + r else 0.0


def n_merges(pred, ref):
    pl, _ = ndimage.label(merged_components(pred, ref), EIGHT)
    return int(pl.max())


# ----------------------------------------------------------------------------- drawing
def panel(rgb, pred, ref, tolerant):
    grey = rgb.mean(2, keepdims=True).repeat(3, 2) / 255.0 * 0.45
    out = grey.copy()
    near_ref = ndimage.distance_transform_edt(~ref) <= 2 if tolerant else ref
    near_pred = ndimage.distance_transform_edt(~pred) <= 2 if tolerant else pred
    out[ref & ~near_pred] = BLUE
    out[pred & ~near_ref] = RED
    out[pred & near_ref] = WHITE
    return out


def gt_panel(rgb, ref):
    out = rgb.astype(np.float32) / 255.0 * 0.35
    out[ref] = (1.0, 1.0, 1.0)
    return out


def draw(ax, img, title=None):
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, pad=3)


def annotate(ax, pred, ref, sites, fresh):
    from matplotlib.patches import Circle, Rectangle
    merged = merged_components(pred, ref)
    if merged.any():
        ax.contour(merged, levels=[0.5], colors=[ORANGE], linewidths=1.1)
    if fresh:
        for x0, y0, x1, y1 in fragmented_boxes(pred, ref):
            ax.add_patch(Rectangle((x0 - 2, y0 - 2), x1 - x0 + 4, y1 - y0 + 4, fill=False, ec=YELLOW, lw=0.9))
        return
    for s in sites:
        o = site_outcome(pred, s)
        if (s["kind"], o) not in (("continuity", "broken"), ("separation", "false_bridge")):
            continue
        c = YELLOW if s["kind"] == "continuity" else MAGENTA
        ax.add_patch(Rectangle((s["x0"], s["y0"]), s["x1"] - s["x0"], s["y1"] - s["y0"], fill=False, ec=c, lw=1.2))
        for x, y in ((s["ax"], s["ay"]), (s["bx"], s["by"])):
            ax.add_patch(Circle((x, y), s["radius"] + 1, fill=False, ec=c, lw=0.9))


def figure(rows, out_base, names, fresh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    h, w = rows[0]["rgb"].shape[:2]
    fig_w = 7.16  # IEEE full text width (inches)
    fig, axs = plt.subplots(len(rows), 4, figsize=(fig_w, fig_w / 4 * h / w * len(rows) + 0.75), squeeze=False)
    heads = ["Photograph", "Ground truth", names[0], names[1]]
    for i, r in enumerate(rows):
        draw(axs[i, 0], r["rgb"] / 255.0, heads[0] if i == 0 else None)
        draw(axs[i, 1], gt_panel(r["rgb"], r["ref"]), heads[1] if i == 0 else None)
        for j, (pred, label) in enumerate(((r["v2"], heads[2]), (r["v3"], heads[3]))):
            ax = axs[i, 2 + j]
            draw(ax, panel(r["rgb"], pred, r["ref"], fresh), label if i == 0 else None)
            annotate(ax, pred, r["ref"], r["sites"], fresh)
        axs[i, 0].set_ylabel(f"({chr(97 + i)})", rotation=0, fontsize=8, labelpad=10, va="center")
    handles = [Patch(fc="white", ec="#999999", label="correct"), Patch(fc=RED, label="false positive"),
               Patch(fc=BLUE, label="missed"),
               Line2D([], [], color=ORANGE, lw=1.4, label="false merge (piece joins 2 cracks)")]
    if fresh:
        handles.append(Patch(fc="none", ec=YELLOW, label="crack split into pieces"))
    else:
        handles += [Patch(fc="none", ec=YELLOW, label="marked path broken"),
                    Patch(fc="none", ec=MAGENTA, label="checked pair bridged")]
    fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.95, bottom=0.6 / fig.get_figheight(), wspace=0.02, hspace=0.04)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--fresh", help="fresh dataset name in the external index (e.g. crkwh100) instead of DeepCrack")
    p.add_argument("--external", type=Path, default=Path("ext/index.json"))
    p.add_argument("--runs", type=Path, default=Path("runs_v3"))
    p.add_argument("--frozen", type=Path, default=Path("results_v3/frozen_v3.json"))
    p.add_argument("--sites", type=Path, help="default: <v2 folder>/sites/test_sites_frozen.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline", default="v2 Baseline")
    p.add_argument("--method", help="v3 method to show (default: the frozen primary)")
    p.add_argument("--images", nargs="*", help="show exactly these image names, in this order")
    p.add_argument("--out", type=Path, default=Path("results_v3/qualitative"))
    a = p.parse_args()

    frozen = json.loads(a.frozen.read_text())
    m2, m3 = method(frozen, a.baseline), method(frozen, a.method or frozen["primary"])
    fresh = bool(a.fresh)
    tag = f"fresh_{a.fresh}" if fresh else "test"
    p2, p3 = load_npz(maps_path(frozen, m2, a.seed, tag, a.runs)), load_npz(maps_path(frozen, m3, a.seed, tag, a.runs))

    if fresh:
        idx = json.loads(a.external.read_text())
        recs = [r for r in idx["records"] if r["dataset"] == a.fresh and r["split"] == "test" and not r.get("excluded")]
        items = [(f"{a.fresh}__{Path(r['image']).name}", idx["root"], r) for r in recs]
        sites = {}
    else:
        items = [(image_id(r), a.data, r) for r in load_manifest(a.manifest)["test"]]
        sp = a.sites or Path(frozen["v2_folder"]) / "sites" / "test_sites_frozen.json"
        sites = {}
        for s in json.loads(sp.read_text())["sites"]:
            sites.setdefault(s["image"], []).append(s)

    print(f"Scoring {len(items)} images (seed {a.seed}) ...", flush=True)
    stats = []
    for key, root, rec in items:
        _, ref = read_pair(root, rec)
        v2, v3 = to_mask(p2[key], m2), to_mask(p3[key], m3)
        st = dict(image=key, root=root, rec=rec, dice_v2=dice(v2, ref), dice_v3=dice(v3, ref),
                  merges_v2=n_merges(v2, ref), merges_v3=n_merges(v3, ref))
        if fresh:
            st.update(tolf1_v2=tol_f1(v2, ref), tolf1_v3=tol_f1(v3, ref),
                      frag_v2=len(fragmented_boxes(v2, ref)), frag_v3=len(fragmented_boxes(v3, ref)))
        else:
            ss = sites.get(key, [])
            st["repaired"] = sum(s["kind"] == "continuity" and site_outcome(v2, s) == "broken"
                                 and site_outcome(v3, s) == "continuous" for s in ss)
            st["newly_broken"] = sum(s["kind"] == "continuity" and site_outcome(v2, s) == "continuous"
                                     and site_outcome(v3, s) == "broken" for s in ss)
        stats.append(st)

    by = {s["image"]: s for s in stats}
    picks = []
    if a.images:
        for name in a.images:
            key = f"{a.fresh}__{name}" if fresh and not name.startswith(f"{a.fresh}__") else name
            if key not in by:
                raise SystemExit(f"{name} not found")
            picks.append((key, "chosen by hand"))
    else:
        # each rule ranks all images; a rule whose best image is already shown takes its next best
        if fresh:
            rules = [("largest tolerance-F1 gain", lambda s: s["tolf1_v3"] - s["tolf1_v2"]),
                     ("median tolerance-F1 gain", None),
                     ("largest increase in split cracks", lambda s: (s["frag_v3"] - s["frag_v2"], s["merges_v3"]))]
        else:
            rules = [("most paths repaired by v3", lambda s: (s["repaired"] - s["newly_broken"], s["dice_v3"] - s["dice_v2"])),
                     ("largest increase in false merges", lambda s: (s["merges_v3"] - s["merges_v2"], -s["dice_v3"])),
                     ("largest Dice drop", lambda s: s["dice_v2"] - s["dice_v3"])]
        for why, key_fn in rules:
            if key_fn is None:
                g = sorted(stats, key=lambda s: s["tolf1_v3"] - s["tolf1_v2"])
                mid = len(g) // 2
                ranked = sorted(g, key=lambda s: abs(g.index(s) - mid))
            else:
                ranked = sorted(stats, key=key_fn, reverse=True)
            for s in ranked:
                if s["image"] not in {k for k, _ in picks}:
                    picks.append((s["image"], why))
                    break
    uniq = picks
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "single").mkdir(exist_ok=True)
    rows = []
    for key, why in uniq:
        s = by[key]
        rgb, ref = read_pair(s["root"], s["rec"])
        rows.append(dict(rgb=rgb.astype(np.float32), ref=ref, v2=to_mask(p2[key], m2), v3=to_mask(p3[key], m3),
                         sites=sites.get(key, []), why=why))
    names = ("Baseline U-Net", "ResNet-34 U-Net" + ("" if m3.get("view") else " (1 view)"))
    stem = f"fig_qualitative_{a.fresh}" if fresh else "fig_qualitative_deepcrack"
    figure(rows, a.out / stem, names, fresh)
    for (key, _), r in zip(uniq, rows):
        figure([r], a.out / "single" / Path(key).stem, names, fresh)

    with (a.out / ("picks_" + (a.fresh or "deepcrack") + ".csv")).open("w", newline="") as fh:
        fields = ["row", "image", "why"] + [k for k in stats[0] if k not in ("image", "root", "rec")]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i, (key, why) in enumerate(uniq):
            s = {k: v for k, v in by[key].items() if k not in ("root", "rec")}
            w.writerow(dict(row=chr(97 + i), why=why, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                          for k, v in s.items()}))
    print(f"Wrote {a.out / stem}.png/.pdf, {len(rows)} single panels and the picks csv:")
    for i, (key, why) in enumerate(uniq):
        s = by[key]
        print(f"  ({chr(97 + i)}) {key}: {why}; Dice v2 {100 * s['dice_v2']:.1f} -> v3 {100 * s['dice_v3']:.1f}, "
              f"merges {s['merges_v2']} -> {s['merges_v3']}")


if __name__ == "__main__":
    main()

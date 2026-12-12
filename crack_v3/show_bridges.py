"""See what each model detects at the labelled sites. CPU, about a minute. Run from inside crack_v3
(after score_bridges.py; it reads the same frozen sites, maps and thresholds):

    python show_bridges.py                         separate pairs (all of them)
    python show_bridges.py --kind continuity --n 24   a sample of the automatic continuity sites

One row per site, same 120 x 120 px window as your review sheets:
  photo | reference (crack A cyan, crack B orange) | one panel per model: its prediction in RED on the photo.
Each model panel says in words what happened:
  separation pair:  "found neither" / "found only A" / "found only B" /
                    "found both, kept apart (good)" / "JOINED = false bridge"
  (main CENTRE-LINE rule of score_bridges.py: a crack is found if >= 50% of its centre-line in the window
  has prediction inside the annotation, give or take 2 px; the first, stricter anchor-rule outcome is shown in brackets)
  continuity site:  "missed an end" / "found both ends, BROKEN between" / "continuous (good)"
Seed models show seed 42 (the per-site table averages all seeds).
Writes results_bridges/show/<kind>_XX.png and results_bridges/show/explained.png (a drawn legend).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from common import EIGHT, closing, site_outcome
from score_bridges import COVER, NEAR, TOL, common_args, load_models, outcome_piece, site_paths, site_window


WORDS = {("separation", "endpoint_miss"): None, ("separation", "separate"): ("found both, kept apart (good)", "#008a17"),
         ("separation", "false_bridge"): ("JOINED = false bridge", "#ec4647"),
         ("continuity", "endpoint_miss"): ("missed an end", "#666666"),
         ("continuity", "broken"): ("found both ends, BROKEN between", "#ec4647"),
         ("continuity", "continuous"): ("continuous (good)", "#008a17")}


def outcome_words(mask, s, ref_labels):
    """Main (PIECE) rule from score_bridges.py, in words; the old anchor rule in brackets."""
    o = outcome_piece(mask, s, ref_labels)
    old = site_outcome(mask, s).replace("_", " ").replace("endpoint miss", "miss")
    if s["kind"] == "separation" and o == "endpoint_miss":
        y0, y1, x0, x1 = site_window(s, mask.shape)
        w, L = mask[y0:y1, x0:x1], ref_labels[y0:y1, x0:x1]
        from common import skeleton
        d = ndimage.distance_transform_edt(~w) if w.any() else np.full(w.shape, 1e9)
        hw = ndimage.distance_transform_edt(L > 0)
        got = []
        for y, x in (("ay", "ax"), ("by", "bx")):
            piece = L == ref_labels[s[y], s[x]]
            cl = skeleton(piece) & piece
            cl = cl if cl.any() else piece
            ok = d <= hw + TOL
            yy, xx = np.ogrid[y0:y1, x0:x1]
            local = cl & ((yy - s[y]) ** 2 + (xx - s[x]) ** 2 <= NEAR ** 2)
            got.append(bool(cl.any()) and (ok[cl].mean() >= COVER or (local.any() and ok[local].mean() >= COVER)))
        words = {(True, False): "found only A", (False, True): "found only B"}.get(tuple(got), "found neither")
        return f"{words}\n[old rule: {old}]", "#666666"
    w, c = WORDS[(s["kind"], o)]
    return f"{w}\n[old rule: {old}]", c


def window(s, shape, half=60):
    cy, cx = (s["ay"] + s["by"]) // 2, (s["ax"] + s["bx"]) // 2
    y0, y1 = max(0, cy - half), min(shape[0], cy + half)
    x0, x1 = max(0, cx - half), min(shape[1], cx + half)
    return y0, y1, x0, x1


def draw(out_dir, kind, sites, models, paths, per_sheet=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = 2 + len(models)
    for start in range(0, len(sites), per_sheet):
        chunk = sites[start:start + per_sheet]
        fig, axes = plt.subplots(len(chunk), ncol, figsize=(2.25 * ncol, 2.6 * len(chunk)))
        axes = np.atleast_2d(axes)
        for row, s in zip(axes, chunk):
            p = paths.get((s["dataset"], s["key"]))
            rgb = np.array(Image.open(p[0]).convert("RGB"))
            ref = np.array(Image.open(p[1]).convert("L")) > 127
            y0, y1, x0, x1 = window(s, ref.shape)
            win = np.s_[y0:y1, x0:x1]
            lab, _ = ndimage.label(ref, EIGHT)
            la, lb = lab[s["ay"], s["ax"]], lab[s["by"], s["bx"]]
            refimg = rgb[win].copy()
            thick = lambda m: ndimage.binary_dilation(m, EIGHT)
            refimg[thick(lab[win] > 0)] = (190, 190, 190)
            refimg[thick(lab[win] == la)] = (0, 170, 220)
            if s["kind"] == "separation":
                refimg[thick(lab[win] == lb)] = (240, 140, 0)
            panels = [(rgb[win], f"#{s['site']} {s['dataset']}\n{s['image']}", "#191919"),
                      (refimg, "reference\n(A cyan" + (", B orange)" if s["kind"] == "separation" else ")"), "#191919")]
            for m in models:
                v = sorted(m["variants"])[0]
                src = m["variants"][v].get(s["dataset"])
                if src is None:
                    panels.append((None, f"{m['label']}\n(no map for this set)", "#666666"))
                    continue
                maps, thr = src if isinstance(src, tuple) else (src, m["threshold"])
                q = maps.get(s["dataset"], s["key"])
                if q is None:
                    panels.append((None, f"{m['label']}\n(no map)", "#666666"))
                    continue
                mask = closing(q.astype(np.float32) / 255 >= thr - 1e-9, m.get("kernel", 0))
                words, col = outcome_words(mask, s, lab)
                im = (0.6 * rgb[win]).astype(np.uint8)
                im[mask[win]] = (235, 40, 40)
                panels.append((im, f"{m['label']}\n{words}", col))
            for ax, (im, title, col) in zip(row, panels):
                ax.axis("off")
                ax.set_title(title, fontsize=7, color=col)
                if im is None:
                    continue
                ax.imshow(im, interpolation="nearest")
                for px, py, c in ((s["ax"], s["ay"], "cyan"), (s["bx"], s["by"], "orange")):
                    ax.add_patch(plt.Circle((px - x0, py - y0), s["radius"] + 1, fill=False, color=c, lw=1.3))
        fig.suptitle("Rule: CENTRE-LINE (Dec 12 final)  |  [old rule] = first anchor rule", fontsize=10, y=0.999)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(out_dir / f"{kind}_{start // per_sheet + 1:02d}.png", dpi=100)
        plt.close(fig)


def explained(out_dir):
    """A drawn legend: what 'found both', 'joined' and 'broken' mean."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H = W = 60
    def canvas():
        return np.full((H, W, 3), 225, np.uint8)
    def line(im, pts, col, w=1):
        for (y0, x0), (y1, x1) in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, 120):
                y, x = int(round(y0 + t * (y1 - y0))), int(round(x0 + t * (x1 - x0)))
                im[max(0, y - w):y + w + 1, max(0, x - w):x + w + 1] = col
    A, B = [(5, 22), (55, 22)], [(5, 38), (55, 38)]       # two parallel cracks
    red, cy, og = (235, 40, 40), (0, 170, 220), (240, 140, 0)
    cases = []
    im = canvas(); line(im, A, cy, 0); line(im, B, og, 0)
    cases.append((im, "reference: two separate\ncracks A and B", []))
    im = canvas(); line(im, [(5, 22), (55, 22)], red)
    cases.append((im, "found only A\n(B missed: cannot bridge,\nno evidence either way)", []))
    im = canvas(); line(im, A, red); line(im, B, red)
    cases.append((im, "found both, kept apart\n= correct (good)", []))
    im = canvas(); line(im, A, red); line(im, B, red); line(im, [(30, 22), (30, 38)], red)
    cases.append((im, "found both and JOINED\n= false bridge (bad)", []))
    C = [(5, 30), (55, 30)]
    im = canvas(); line(im, [(5, 30), (25, 30)], red); line(im, [(36, 30), (55, 30)], red)
    cases.append((im, "one crack, both ends found,\ngap in between = BROKEN (bad)", []))
    im = canvas(); line(im, C, red)
    cases.append((im, "one crack, drawn end to end\n= continuous (good)", []))
    fig, axes = plt.subplots(1, len(cases), figsize=(2.4 * len(cases), 2.9))
    for ax, (im, t, _) in zip(axes, cases):
        ax.imshow(im, interpolation="nearest"); ax.set_title(t, fontsize=8); ax.axis("off")
    for ax in axes[:4]:
        for (px, py), c in (((22, 30), "cyan"), ((38, 30), "orange")):
            ax.add_patch(plt.Circle((px, py), 4, fill=False, color=c, lw=1.3))
    for ax in axes[4:]:
        for (px, py), c in (((30, 8), "cyan"), ((30, 52), "orange")):
            ax.add_patch(plt.Circle((px, py), 4, fill=False, color=c, lw=1.3))
    fig.suptitle("Red = model prediction. Circles = the two check points. A model must touch BOTH circles to count as "
                 "'found both'.", fontsize=9, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_dir / "explained.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(ap)
    ap.add_argument("--kind", choices=("separation", "continuity"), default="separation")
    ap.add_argument("--n", type=int, default=0, help="max sites (0 = all separate pairs / 24 continuity sites)")
    ap.add_argument("--out", type=Path, default=Path("results_bridges/show"))
    a = ap.parse_args()
    F = json.loads(a.sites.read_text(encoding="utf-8"))
    sites = [s for s in F["sites"] if s["kind"] == a.kind]
    if a.kind == "continuity":
        rng = np.random.default_rng(0)
        n = a.n or 24
        sites = [sites[i] for i in sorted(rng.choice(len(sites), min(n, len(sites)), replace=False))]
    elif a.n:
        sites = sites[:a.n]
    ds = sorted({s["dataset"] for s in F["sites"]})
    models = load_models(a, [d for d in ds if not d.startswith("lsu")], [d for d in ds if d.startswith("lsu")])
    a.out.mkdir(parents=True, exist_ok=True)
    explained(a.out)
    draw(a.out, a.kind, sites, models, site_paths(F["sites"]))
    print(f"Open {a.out.resolve()}: explained.png first, then {a.kind}_01.png ...")


if __name__ == "__main__":
    main()

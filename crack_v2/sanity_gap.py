"""The professor's first-step check: do the metrics react when a known gap is cut?

    python sanity_gap.py --data D --manifest M

Uses 20 VALIDATION reference masks (no model). For each, the middle of the longest
automatic continuity path is erased with a disk of radius r (r = 2, 4, 8 px), so the
"prediction" is the reference with one known break. A metric that cannot see this
break cannot measure connectivity. Writes results/sanity_gap.csv and a figure.
"""
import argparse
from pathlib import Path

import numpy as np

from scipy import ndimage

from common import image_id, image_metrics, load_manifest, read_pair, site_outcome, skeleton
from evaluation import write_csv
from sites import continuity_sites


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--images", type=int, default=20)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, shown = [], None
    for r in load_manifest(a.manifest)["validation"]:
        if len({x["image"] for x in rows}) >= a.images:
            break
        _, ref = read_pair(a.data, r)
        sites = continuity_sites(ref, per_image=1)
        if not sites:
            continue
        s = sites[0]
        ref_skel = skeleton(ref)
        cy, cx = (s["ay"] + s["by"]) // 2, (s["ax"] + s["bx"]) // 2
        # use the true midpoint on the path: nearest reference skeleton pixel to the anchor midpoint
        pts = np.argwhere(ref_skel)
        cy, cx = pts[np.argmin((pts[:, 0] - cy) ** 2 + (pts[:, 1] - cx) ** 2)]
        yy, xx = np.ogrid[:ref.shape[0], :ref.shape[1]]
        base = image_metrics(ref, ref, ref_skel)
        half = float(ndimage.distance_transform_edt(ref)[cy, cx])
        for radius in (0, 1, 2, 4, 8):
            cut = half + radius
            pred = ref & ~((yy - cy) ** 2 + (xx - cx) ** 2 <= cut ** 2) if radius else ref
            m = image_metrics(pred, ref, ref_skel)
            rows.append(dict(image=image_id(r), gap_radius=radius, site=site_outcome(pred, s),
                             dice=m["dice"], cldice=m["cldice"], cl_recall=m["cl_recall"],
                             pred_components=m["pred_components"], fragmented=m["fragmented"],
                             betti0_error=m["betti0_error"], length=m["pred_length"],
                             length_change=m["pred_length"] - base["pred_length"]))
            if shown is None and radius == 4:
                shown = (ref, pred, s, (cy, cx))
    write_csv(a.out / "sanity_gap.csv", rows)
    print(f"{'extra g':>6} {'site broken':>12} {'Dice':>7} {'clDice':>7} {'+comps':>7} {'length chg':>11}")
    for radius in (0, 1, 2, 4, 8):
        rr = [x for x in rows if x["gap_radius"] == radius]
        print(f"{radius:6d} {sum(x['site'] == 'broken' for x in rr):6d}/{len(rr):<5d} "
              f"{np.mean([x['dice'] for x in rr]):7.4f} {np.mean([x['cldice'] for x in rr]):7.4f} "
              f"{np.mean([x['betti0_error'] for x in rr]):7.2f} {np.mean([x['length_change'] for x in rr]):11.2f}")
    if shown:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ref, pred, s, (cy, cx) = shown
        sl = np.s_[max(0, cy - 50):cy + 50, max(0, cx - 50):cx + 50]
        fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
        for a_, img, t in ((ax[0], ref[sl], "reference"), (ax[1], pred[sl], "with a cut (half-width + 4 px)"),
                           (ax[2], skeleton(pred)[sl], "skeleton of the broken mask")):
            a_.imshow(img, cmap="gray", interpolation="nearest"); a_.set_title(t, fontsize=9); a_.axis("off")
        fig.tight_layout()
        fig.savefig(a.out / "sanity_gap.png", dpi=130)


if __name__ == "__main__":
    main()

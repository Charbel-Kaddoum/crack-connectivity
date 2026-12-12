"""One large JPG per separation candidate: the photo crop on the left, crack A / crack B on the right.

    python view_sites.py --data "<DeepCrack folder>" --manifest "<audited manifest>"

Reads sites/separation_review.csv and writes sites/site_views/S001.jpg, S002.jpg, ... for
EVERY candidate (add --skip-tip-tip to leave those out). CPU only.
Add --full-images to also write sites/full_images/<image>.jpg for all 237 test images:
the whole photo next to the reference, each annotated crack in its own colour, and
every candidate circled and labelled with its site number.
Uses the photo and the reference mask only, never a model prediction.
Left: the photo, zoomed in. Right: crack A in blue, crack B in orange, other annotated cracks in grey.
The circles mark the two anchors (cyan = A, orange = B).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from common import EIGHT, image_id, load_manifest, read_pair


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--review", type=Path, default=Path("sites/separation_review.csv"))
    p.add_argument("--out", type=Path, default=Path("sites/site_views"))
    p.add_argument("--window", type=int, default=140, help="crop size in original pixels")
    p.add_argument("--zoom", type=int, default=5, help="enlargement factor")
    p.add_argument("--skip-tip-tip", action="store_true", help="leave out the tip-tip rows")
    p.add_argument("--full-images", action="store_true", help="also one JPG per whole test image")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    with a.review.open(encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if not (a.skip_tip_tip and r.get("type") == "tip-tip")]
    records = {image_id(r): r for r in load_manifest(a.manifest)["test"]}
    cache = {}
    for s in rows:
        name = s["image"]
        if name not in cache:
            rgb, ref = read_pair(a.data, records[name])
            cache = {name: (rgb, ref, ndimage.label(ref, EIGHT)[0])}  # keep one image in memory
        rgb, ref, labels = cache[name]
        ax, ay, bx, by, r = (int(float(s[k])) for k in ("ax", "ay", "bx", "by", "radius"))
        la, lb = labels[ay, ax], labels[by, bx]
        cy, cx, half = (ay + by) // 2, (ax + bx) // 2, a.window // 2
        y0, y1 = max(0, cy - half), min(ref.shape[0], cy + half)
        x0, x1 = max(0, cx - half), min(ref.shape[1], cx + half)
        lab = labels[y0:y1, x0:x1]
        masks = np.full(lab.shape + (3,), 255, np.uint8)
        masks[lab > 0] = (190, 190, 190)
        masks[lab == la] = (0, 150, 220)
        masks[lab == lb] = (240, 130, 0)
        z = a.zoom
        panels = []
        for img in (rgb[y0:y1, x0:x1], masks):
            big = Image.fromarray(img).resize((img.shape[1] * z, img.shape[0] * z), Image.NEAREST)
            d = ImageDraw.Draw(big)
            for px, py, col in ((ax, ay, (0, 255, 255)), (bx, by, (255, 140, 0))):
                cxp, cyp, rad = (px - x0 + 0.5) * z, (py - y0 + 0.5) * z, (r + 1) * z
                d.ellipse([cxp - rad, cyp - rad, cxp + rad, cyp + rad], outline=col, width=3)
            panels.append(big)
        w, h = panels[0].size
        sheet = Image.new("RGB", (2 * w + 20, h + 40), "white")
        sheet.paste(panels[0], (0, 40))
        sheet.paste(panels[1], (w + 20, 40))
        ImageDraw.Draw(sheet).text((8, 12), f"{s['site']}   {name}   {s.get('type', '')}   gap {s['gap']} px"
                                   f"   proposed: {s.get('decision', '')}   {s.get('reason', '')}", fill="black")
        sheet.save(a.out / f"{s['site']}.jpg", quality=92)
    print(f"Wrote {len(rows)} images to {a.out}")
    if a.full_images:
        full_images(a, rows, records)


def full_images(a, rows, records, zoom=2):
    out = a.out.parent / "full_images"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    palette = rng.integers(40, 230, size=(1000, 3)).astype(np.uint8)
    by_image = {}
    for s in rows:
        by_image.setdefault(s["image"], []).append(s)
    for name, rec in records.items():
        rgb, ref = read_pair(a.data, rec)
        labels, n = ndimage.label(ref, EIGHT)
        colour = np.full(ref.shape + (3,), 255, np.uint8)
        colour[labels > 0] = palette[(labels[labels > 0] - 1) % len(palette)]
        panels = []
        for img in (rgb, colour):
            big = Image.fromarray(img).resize((img.shape[1] * zoom, img.shape[0] * zoom), Image.NEAREST)
            d = ImageDraw.Draw(big)
            for s in by_image.get(name, []):
                for k, col in (("a", (0, 200, 255)), ("b", (255, 140, 0))):
                    px, py = int(float(s[k + "x"])), int(float(s[k + "y"]))
                    rad = 6 * zoom
                    d.ellipse([px * zoom - rad, py * zoom - rad, px * zoom + rad, py * zoom + rad], outline=col, width=3)
                tx = int(float(s["ax"])) * zoom + 8 * zoom
                ty = int(float(s["ay"])) * zoom - 8 * zoom
                d.rectangle([tx - 2, ty - 2, tx + 34, ty + 12], fill="white")
                d.text((tx, ty), s["site"], fill="red")
            panels.append(big)
        w, h = panels[0].size
        sheet = Image.new("RGB", (2 * w + 20, h + 30), "white")
        sheet.paste(panels[0], (0, 30))
        sheet.paste(panels[1], (w + 20, 30))
        ids = ", ".join(s["site"] for s in by_image.get(name, [])) or "no candidates"
        ImageDraw.Draw(sheet).text((8, 8), f"{name}   group {rec['group']}   {n} annotated cracks   sites: {ids}",
                                   fill="black")
        sheet.save(out / (Path(name).stem + ".jpg"), quality=90)
    print(f"Wrote {len(records)} full test images to {out}")


if __name__ == "__main__":
    main()

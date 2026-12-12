"""Prepare the SEALED test sets (Stone331, Özgenel concrete). Run from inside crack_v3. CPU, no model.

    python prepare_sealed.py stone331 --images ...\\Stone331\\image --gt ...\\Stone331\\gt ^
        --area ...\\Stone331\\mask --deepcrack "%DATA%"
    python prepare_sealed.py ozgenel --images ...\\rgb --masks ...\\BW --deepcrack "%DATA%"
    python prepare_sealed.py summary

Everything goes to ext_sealed/ (its own index.json), so run_v5/run_v6/score_v6 never see these images:
they only read ext/index.json. This script only pairs files, runs the DeepCrack leakage screen of
prepare_external.py and draws the usual preview sheet. It runs no model.

Fixed preprocessing, written down before any model is scored:
  * Stone331: used at its native size. Its stone-area mask is stored with each record; pixels outside
    it are ignored when scoring (that is how the dataset authors evaluate it).
  * Özgenel: photos are 4032 x 3024 phone images, too large for whole-image inference on 8 GB and far
    from DeepCrack's scale. Each photo is resized ONCE so its long side is 1024 px (area averaging).
    Its mask is resized the same way and kept where at least 25% of a pixel was crack (the same
    thin-line-safe rule as the v5 DG augmentation), then the leakage screen runs on the resized copies.

Keep the sealed set sealed: do not open the masks beyond the preview sheet, and do not run any model on
ext_sealed/ until frozen_final.json exists (score_sealed.py enforces this).
"""
import argparse, json, sys
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

import prepare_external as pe

OUT = Path("ext_sealed")
LONG_SIDE = 1024


def resize_ozgenel(img_dir, mask_dir):
    import cv2
    pairs, no_mask, no_img = pe.find_pairs(img_dir, mask_dir)
    print(f"ozgenel: {len(pairs)} pairs, {len(no_mask)} photos without mask, {len(no_img)} masks without photo")
    di, dm = OUT / "resized" / "ozgenel" / "image", OUT / "resized" / "ozgenel" / "mask"
    di.mkdir(parents=True, exist_ok=True); dm.mkdir(parents=True, exist_ok=True)
    skipped = 0
    for ip, mp in pairs:
        rgb = np.array(Image.open(ip).convert("RGB"))
        m = pe.binarise(np.array(Image.open(mp)))
        if rgb.shape[:2] != m.shape:
            skipped += 1; print(f"  size mismatch, skipped: {ip.name} {rgb.shape[:2]} vs {m.shape}"); continue
        h, w = m.shape
        f = LONG_SIDE / max(h, w)
        size = (int(round(w * f)), int(round(h * f)))
        if f < 1:
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            m = cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.25
        stem = pe.norm_stem(ip)
        Image.fromarray(rgb).save(di / f"{stem}.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(dm / f"{stem}.png")
    print(f"  resized to long side {LONG_SIDE}: {len(pairs) - skipped} pairs in {di.parent}")
    return di, dm


def attach_area(area_dir):
    """Store Stone331's stone-area mask next to each kept record (key 'area')."""
    idx_p = OUT / "index.json"
    idx = json.loads(idx_p.read_text())
    areas = {pe.norm_stem(p): p for p in Path(area_dir).rglob("*") if p.suffix.lower() in pe.IMG_EXT}
    adir = OUT / "area" / "stone331"; adir.mkdir(parents=True, exist_ok=True)
    found = missing = 0
    for r in idx["records"]:
        if r["dataset"] != "stone331" or r.get("excluded"):
            continue
        p = areas.get(pe.norm_stem(r["image"]))
        if p is None:
            missing += 1; continue
        am = pe.binarise(np.array(Image.open(p)))
        ref = np.array(Image.open(r["mask"])) > 127
        if am.shape != ref.shape:
            missing += 1; print(f"  area mask size differs, ignored: {p.name}"); continue
        q = adir / (Path(r["image"]).stem + ".png")
        Image.fromarray((am * 255).astype(np.uint8)).save(q)
        r["area"] = str(q.resolve()); found += 1
    idx_p.write_text(json.dumps(idx, indent=1))
    print(f"stone331 area masks attached: {found}, missing: {missing} (missing ones are scored on the whole image)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stone331"); s.add_argument("--images", type=Path, required=True)
    s.add_argument("--gt", type=Path, required=True); s.add_argument("--area", type=Path)
    s.add_argument("--deepcrack", type=Path, required=True)
    o = sub.add_parser("ozgenel"); o.add_argument("--images", type=Path, required=True)
    o.add_argument("--masks", type=Path, required=True); o.add_argument("--deepcrack", type=Path, required=True)
    sub.add_parser("summary")
    a = p.parse_args()
    if Path("frozen_final.json").exists() and a.cmd != "summary":
        raise SystemExit("frozen_final.json exists: the sealed set is frozen; do not change it now.")
    if a.cmd == "summary":
        return pe.summary(Namespace(out=OUT))
    if a.cmd == "stone331":
        pe.add(Namespace(cmd="add", out=OUT, name="stone331", split="test", images=a.images, masks=a.gt,
                         deepcrack=a.deepcrack))
        if a.area:
            attach_area(a.area)
        else:
            print("no --area given: Stone331 will be scored on whole images")
    else:
        di, dm = resize_ozgenel(a.images, a.masks)
        pe.add(Namespace(cmd="add", out=OUT, name="ozgenel", split="test", images=di, masks=dm, deepcrack=a.deepcrack))
    pe.summary(Namespace(out=OUT))
    print("Sealed. Look only at the preview sheet in ext_sealed/review/ to check that masks line up.")


if __name__ == "__main__":
    main()

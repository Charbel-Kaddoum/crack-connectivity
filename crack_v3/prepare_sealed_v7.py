"""Prepare the v7 SEALED test set(s). CPU, no model. Run from inside crack_v3 BEFORE the GPU chain.

    # 1. LSU ground-level iPhone photos (Imran & Patrascu, LSU, Zenodo 10.5281/zenodo.22697998, CC BY 4.0)
    python prepare_sealed_v7.py fetch-lsu --dest downloads_v7            (or download the 3 files by hand)
    python prepare_sealed_v7.py add --name lsu_iphone --zip downloads_v7/02_ground_iphone.zip ^
        --sums downloads_v7/SHA256SUMS.txt --deepcrack "%DATA%"
    # 2. (optional) the 179 Özgenel pairs that v6 skipped because of photo rotation
    python prepare_sealed_v7.py add --name ozgenel_rest --images "...\\rgb" --masks "...\\BW" ^
        --only-orientation-fixed --deepcrack "%DATA%"
    python prepare_sealed_v7.py summary

Everything goes to ext_sealed_v7/ with its own index.json, so no training or dev-scoring script can read it.

Preprocessing, fixed now (before any v7 model exists):
  1. Integrity: with --sums, the zip's SHA-256 must match the publisher's SHA256SUMS.txt.
  2. Pairing: every image file under the folder is a photo or a mask. A file is a mask if a folder in its
     path is named like mask(s)/label(s)/gt/annotation(s)/seg or its name ends in _mask/_label/_gt/...
     Pairs are matched on (sub-folder path without the mask/image folder names, file stem without the
     suffix), so 3ft/IMG_1.jpg and 5ft/IMG_1.jpg cannot be confused.
  3. ORIENTATION (the v6 bug): photos are opened with EXIF orientation applied (PIL.ImageOps.exif_transpose).
     If the mask matches the rotated photo, that is used; if it matches the raw pixels, the raw photo is used;
     if photo and mask only differ by a 90-degree turn and the photo has no EXIF tag, the turn (clockwise or
     anticlockwise) whose mask lies on darker pixels than its surroundings is used (cracks are dark), and
     the case is drawn on a review sheet. Anything else is excluded and listed.
  4. Mask binarisation: colour/alpha masks -> any non-zero channel; {0,1} masks -> > 0; else > 127.
     Masks with no crack pixel are excluded (tol-F1/clDice are undefined without a reference crack).
  5. Size: resized ONCE so the long side is 1024 px (area averaging; masks kept where >= 25% of a pixel
     was crack: the v6 Özgenel rule). Smaller photos are kept as they are.
  6. Leakage screen against all 537 DeepCrack photos (prepare_external.py: 8 orientations, thumbnails).
  7. Subsets: capture height (3 ft / 5 ft) is read from the folder or file name when present.
     Groups for the paired bootstrap: blocks of 10 consecutive photos within a height (neighbouring photos
     are likely the same road section; the LSU authors' own split also uses blocks).
  8. Preview sheets in ext_sealed_v7/review/. Look ONLY at those. No model touches these images until
     frozen_final_v7.json exists (score_sealed_v7.py enforces this).
"""
import argparse, hashlib, json, re, shutil, sys, urllib.request, zipfile
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import prepare_external as pe

OUT = Path("ext_sealed_v7")
LONG_SIDE = 1024
ZENODO = "https://zenodo.org/records/22697998/files/{}?download=1"
LSU_FILES = ("02_ground_iphone.zip", "SHA256SUMS.txt", "README.md")
MASK_DIR = re.compile(r"^(masks?|labels?|gts?|ground[_ ]?truths?|annotations?|annots?|segs?|segmentations?|bw|lab)$", re.I)
IMG_DIR = re.compile(r"^(images?|imgs?|rgb|photos?|jpe?gs?|raw)$", re.I)
HEIGHT = re.compile(r"(?<![0-9])([35])\s*[-_ ]?\s*(ft|feet|foot)(?![a-z])", re.I)
Image.MAX_IMAGE_PIXELS = None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(dest):
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    for name in LSU_FILES:
        f = dest / name
        if f.exists() and f.stat().st_size > 0:
            print(f"{name}: already there"); continue
        url = ZENODO.format(name)
        print(f"downloading {url}", flush=True)
        tmp = f.with_suffix(f.suffix + ".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as fh:
            total, done = int(r.headers.get("Content-Length", 0)), 0
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                fh.write(b); done += len(b)
                if total:
                    print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
        tmp.replace(f); print()
    print(f"done. If a download failed, get the files by hand from https://doi.org/10.5281/zenodo.22697998 into {dest}")


def verify_and_unzip(zip_path, sums, name):
    zip_path = Path(zip_path)
    if sums:
        want = {}
        for line in Path(sums).read_text(errors="replace").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                want[Path(parts[-1].lstrip("*")).name] = parts[0].lower()
        got = sha256(zip_path)
        if zip_path.name not in want:
            raise SystemExit(f"{zip_path.name} is not listed in {sums}")
        if want[zip_path.name] != got:
            raise SystemExit(f"SHA-256 mismatch for {zip_path.name}: the download is damaged. Download it again.")
        print(f"SHA-256 OK for {zip_path.name}")
    else:
        print("WARNING: no --sums given, integrity not checked")
    dest = OUT / "raw" / name
    if not dest.exists():
        with zipfile.ZipFile(zip_path) as z:
            for m in z.infolist():                       # refuse odd paths
                if m.filename.startswith(("/", "\\")) or ".." in Path(m.filename).parts:
                    raise SystemExit(f"unsafe path in zip: {m.filename}")
            z.extractall(dest)
    return dest


def role_and_key(p, root):
    rel = p.relative_to(root)
    dirs = list(rel.parts[:-1])
    is_mask = any(MASK_DIR.match(d) for d in dirs) or bool(pe.SUFFIXES.search(p.stem))
    keep = [d for d in dirs if not (MASK_DIR.match(d) or IMG_DIR.match(d))]
    return ("mask" if is_mask else "image"), "/".join(keep + [pe.norm_stem(p)]).lower()


def find_pairs(img_root, mask_root=None):
    files = {"image": {}, "mask": {}}
    roots = [(Path(img_root), None)] + ([(Path(mask_root), "mask")] if mask_root else [])
    if mask_root:
        roots[0] = (Path(img_root), "image")
    skipped = []
    for root, forced in roots:
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() in (".heic", ".heif", ".dng"):
                skipped.append(p.name); continue
            if p.suffix.lower() not in pe.IMG_EXT:
                continue
            role, key = role_and_key(p, root)
            if forced:
                role = forced
            files[role].setdefault(key, p)
    if skipped:
        print(f"  {len(skipped)} HEIC/DNG files skipped (no reader): e.g. {skipped[:3]}")
    keys = sorted(set(files["image"]) & set(files["mask"]))
    return ([(k, files["image"][k], files["mask"][k]) for k in keys],
            sorted(set(files["image"]) - set(files["mask"])), sorted(set(files["mask"]) - set(files["image"])))


def binarise(mask_img):
    a = np.array(mask_img.convert("RGBA"))
    rgb, alpha = a[..., :3].max(axis=2), a[..., 3]
    arr = rgb if rgb.max() > 0 or alpha.min() == 255 else alpha
    return arr > 0 if arr.max() <= 1 else arr > 127


def dark_score(grey, m):
    """Mean brightness around the mask minus mean brightness on it (cracks are darker: larger is better)."""
    from scipy import ndimage
    if not m.any():
        return -1e9
    ring = ndimage.binary_dilation(m, iterations=6) & ~ndimage.binary_dilation(m, iterations=2)
    return float(grey[ring].mean() - grey[m].mean()) if ring.any() else -1e9


def orient(ip, mp):
    """Returns (rgb, mask, how) or (None, None, reason)."""
    raw = Image.open(ip)
    raw.load()
    tag = raw.getexif().get(0x0112, 1)
    t = ImageOps.exif_transpose(raw) if tag not in (None, 1) else raw
    mk = binarise(ImageOps.exif_transpose(Image.open(mp)))
    mh, mw = mk.shape
    tw, th = t.size; rw, rh = raw.size
    if (th, tw) == (mh, mw):
        return np.array(t.convert("RGB")), mk, ("exif rotation applied" if tag not in (None, 1) else "as stored")
    if (rh, rw) == (mh, mw):
        return np.array(raw.convert("RGB")), mk, "mask matches raw pixels (EXIF ignored)"
    if (th, tw) == (mw, mh):
        g = np.array(t.convert("L"), np.float32)
        cands = [(np.rot90(g, k), k) for k in (1, 3)]
        best = max(cands, key=lambda c: dark_score(c[0], mk))
        k = best[1]
        return (np.ascontiguousarray(np.rot90(np.array(t.convert("RGB")), k)), mk,
                f"rotated {'anticlockwise' if k == 1 else 'clockwise'} 90 (no EXIF tag; darker-mask check)")
    if abs(th / tw - mh / mw) < 0.01:
        import cv2
        mk2 = cv2.resize(mk.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST).astype(bool)
        return np.array(t.convert("RGB")), mk2, f"mask rescaled from {mw}x{mh}"
    return None, None, f"size mismatch photo {tw}x{th} (raw {rw}x{rh}) vs mask {mw}x{mh}"


def add(a):
    import cv2
    if (OUT / "index.json").exists():
        idx = json.loads((OUT / "index.json").read_text())
        if any(r["dataset"] == a.name for r in idx["records"]):
            raise SystemExit(f"{a.name} is already sealed in {OUT / 'index.json'}.")
    root = verify_and_unzip(a.zip, a.sums, a.name) if a.zip else Path(a.images)
    pairs, no_mask, no_img = find_pairs(root, a.masks)
    print(f"{a.name}: {len(pairs)} photo/mask pairs, {len(no_mask)} photos without mask, {len(no_img)} masks without photo")
    if no_mask[:3] or no_img[:3]:
        print(f"  e.g. unmatched photos {no_mask[:3]}, unmatched masks {no_img[:3]}")
    if not pairs:
        raise SystemExit("No pairs found. Look at the folder layout and pass --images and --masks explicitly.")
    di, dm = OUT / "resized" / a.name / "image", OUT / "resized" / a.name / "mask"
    for d in (di, dm):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    meta, log, odd = {}, [], []
    for key, ip, mp in pairs:
        rgb, m, how = orient(ip, mp)
        raw_differs = Image.open(ip).size[::-1] != np.array(Image.open(mp).convert("L")).shape
        if a.only_orientation_fixed and not raw_differs:
            continue                                  # keep only the pairs v6 had to skip
        if rgb is None:
            log.append(dict(key=key, status="excluded", reason=how)); continue
        if not m.any():
            log.append(dict(key=key, status="excluded", reason="mask has no crack pixel")); continue
        h, w = m.shape
        f = LONG_SIDE / max(h, w)
        if f < 1:
            size = (int(round(w * f)), int(round(h * f)))
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            m = cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.25
        if not m.any():
            log.append(dict(key=key, status="excluded", reason="crack vanished when resized")); continue
        hm = HEIGHT.search(key) or HEIGHT.search(str(ip))
        height = f"{hm.group(1)}ft" if hm else "unknown"
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", key.replace("/", "__"))
        Image.fromarray(rgb).save(di / f"{stem}.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(dm / f"{stem}.png")
        meta[stem] = dict(height=height, orientation=how, source_image=str(ip), source_mask=str(mp))
        log.append(dict(key=key, status="kept", reason=how, height=height))
        if how not in ("as stored", "exif rotation applied") and len(odd) < 8:
            odd.append((f"{stem}: {how}", [rgb, pe.overlay(rgb, m)]))
    from collections import Counter
    print("  orientation:", dict(Counter(r["reason"] for r in log if r["status"] == "kept")))
    print("  excluded:", dict(Counter(r["reason"].split(" photo")[0] for r in log if r["status"] == "excluded")))
    pe.add(Namespace(cmd="add", out=OUT, name=a.name, split="test", images=di, masks=dm, deepcrack=a.deepcrack))
    # attach height, orientation and bootstrap groups (blocks of 10 consecutive photos within a height)
    idx = json.loads((OUT / "index.json").read_text())
    recs = [r for r in idx["records"] if r["dataset"] == a.name]
    by_h = {}
    for r in sorted(recs, key=lambda r: Path(r["image"]).stem):
        st = Path(r["image"]).stem
        r.update(meta.get(st, {}))
        by_h.setdefault(r.get("height", "unknown"), []).append(r)
    for hgt, rs in by_h.items():
        for i, r in enumerate(rs):
            r["group"] = f"{a.name}_{hgt}_{i // 10:03d}"
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
    (OUT / "review").mkdir(exist_ok=True)
    import csv
    with (OUT / "review" / f"{a.name}_preparation_log.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "status", "reason", "height"]); w.writeheader(); w.writerows(log)
    pe.sheet(odd, OUT / "review" / f"{a.name}_orientation_check.png", "orientation fixed: photo | mask in green")
    kept = [r for r in recs if not r.get("excluded")]
    print(f"sealed {a.name}: {len(kept)} images; heights {dict(Counter(r.get('height') for r in kept))}")
    print(f"look only at {OUT / 'review'} ({a.name}_test_preview.png, {a.name}_orientation_check.png)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-lsu"); f.add_argument("--dest", type=Path, default=Path("downloads_v7"))
    q = sub.add_parser("add")
    q.add_argument("--name", required=True)
    q.add_argument("--zip", type=Path); q.add_argument("--sums", type=Path)
    q.add_argument("--images", type=Path, help="folder (instead of --zip)")
    q.add_argument("--masks", type=Path, help="separate mask folder, if masks are not under --images/--zip")
    q.add_argument("--only-orientation-fixed", action="store_true",
                   help="keep only pairs whose stored photo and mask sizes differ (the 179 Özgenel pairs v6 skipped)")
    q.add_argument("--deepcrack", type=Path, required=True)
    sub.add_parser("summary")
    a = p.parse_args()
    if a.cmd == "fetch-lsu":
        return fetch(a.dest)
    if a.cmd == "summary":
        return pe.summary(Namespace(out=OUT))
    if Path("frozen_final_v7.json").exists():
        raise SystemExit("frozen_final_v7.json exists: the sealed set is frozen; do not change it now.")
    if not a.zip and not a.images:
        raise SystemExit("give --zip or --images")
    add(a)
    pe.summary(Namespace(out=OUT))


if __name__ == "__main__":
    main()

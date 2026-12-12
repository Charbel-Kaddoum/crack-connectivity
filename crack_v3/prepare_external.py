"""Index external crack datasets, binarise their masks, and remove anything that overlaps DeepCrack.

Run once per folder you downloaded, then check the report:

    python prepare_external.py add --out ext --name crack500 --split train ^
        --images "...\\CRACK500\\traincrop" --masks "...\\CRACK500\\traincrop" --deepcrack "%DATA%"
    python prepare_external.py add --out ext --name crkwh100 --split test ^
        --images "...\\CRKWH100\\image" --masks "...\\CRKWH100\\gt" --deepcrack "%DATA%"
    python prepare_external.py summary --out ext

What "add" does
  1. Pairs photos and masks by file stem. Photos: .jpg .jpeg .png .bmp .tif; masks may carry a
     suffix such as _mask, _label, _gt, _lab (stripped before matching). When photos and masks
     share one folder (CRACK500 style: x.jpg + x.png) the .png is taken as the mask.
  2. Binarises each mask (values {0,1} -> >0, otherwise >127) and writes it as 0/255 PNG to
     ext/masks/<name>/. Pairs whose photo and mask sizes differ are excluded and listed.
  3. Leakage guard against DeepCrack (all 537 images, train AND test): a 32x32 grey thumbnail of
     every external photo is compared with every DeepCrack photo in all 8 rotations/mirrors
     (resizing also catches squashed copies, e.g. CrackSeg9k's 400x400 versions). Cosine
     similarity >= 0.92 of the photo, or >= 0.80 of both photo and mask thumbnails, excludes the
     image. File names that look like DeepCrack names are excluded too. Flagged pairs are drawn
     in ext/review/<name>_flagged.png so you can look at them.
  4. Draws ext/review/<name>_preview.png (8 random photos with the mask in green) so you can
     check that masks line up and see the annotation style (thin centre-line vs full width).
"add-manifest" does the same for one split of an audited split JSON (your CFD manifest):
    python prepare_external.py add-manifest --out ext --name cfd --split train ^
        --manifest "...\\split_manifest_cfd_seed42_audited.json" --from-split train --deepcrack "%DATA%"
Records go to ext/index.json ({"root": ".", "records": [...]}, absolute paths).
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SUFFIXES = re.compile(r"([_-](mask|label|labels|gt|lab|seg|groundtruth|ann))$", re.I)
DEEPCRACK_NAME = re.compile(r"(^|[^0-9])(11[0-3]\d\d(-\d+)?|7Q3A\d{4}(-\d+)?|IMG_6[45]\d\d(-\d+)?)([^0-9]|$)", re.I)


def norm_stem(p):
    return SUFFIXES.sub("", Path(p).stem).lower()


def thumb(arr, size=32):
    g = np.asarray(Image.fromarray(arr).convert("L").resize((size, size), Image.BILINEAR), np.float32)
    g = g - g.mean()
    n = np.linalg.norm(g)
    return g / n if n > 0 else g


def mask_thumb(mask, size=32):
    im = Image.fromarray((mask * 255).astype(np.uint8)).resize((size, size), Image.BOX)
    g = np.asarray(im, np.float32)
    g = g - g.mean()
    n = np.linalg.norm(g)
    return g / n if n > 0 else g


def dihedral(t):
    out = []
    for k in range(4):
        r = np.rot90(t, k)
        out += [r, r[:, ::-1]]
    return out


def binarise(arr):
    if arr.ndim == 3:
        arr = arr.max(axis=2)
    return arr > 0 if arr.max() <= 1 else arr > 127


def find_pairs(img_dir, mask_dir):
    img_dir, mask_dir = Path(img_dir), Path(mask_dir)
    same = img_dir.resolve() == mask_dir.resolve()
    imgs, masks = {}, {}
    for p in sorted(img_dir.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        if same:
            # one folder: .png (or a suffixed name) is the mask, the other file the photo
            if p.suffix.lower() == ".png" or SUFFIXES.search(p.stem):
                masks.setdefault(norm_stem(p), p)
            else:
                imgs.setdefault(norm_stem(p), p)
        else:
            imgs.setdefault(norm_stem(p), p)
    if not same:
        for p in sorted(mask_dir.rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                masks.setdefault(norm_stem(p), p)
    keys = sorted(set(imgs) & set(masks))
    return [(imgs[k], masks[k]) for k in keys], sorted(set(imgs) - set(masks)), sorted(set(masks) - set(imgs))


def deepcrack_thumbs(dc_root):
    root = Path(dc_root)
    names, im_t, mk_t = [], [], []
    for sub_i, sub_m in (("train_img", "train_lab"), ("test_img", "test_lab")):
        for p in sorted((root / sub_i).glob("*.jpg")):
            m = root / sub_m / (p.stem + ".png")
            rgb = np.array(Image.open(p).convert("RGB"))
            mk = np.array(Image.open(m).convert("L")) > 127 if m.exists() else np.zeros(rgb.shape[:2], bool)
            names.append(f"{sub_i}/{p.name}")
            im_t.append(np.stack([d.ravel() for d in dihedral(thumb(rgb))]))
            mk_t.append(np.stack([d.ravel() for d in dihedral(mask_thumb(mk))]))
    return names, np.stack(im_t), np.stack(mk_t)  # N x 8 x 1024


def sheet(items, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not items:
        return
    n = len(items)
    fig, axes = plt.subplots(n, len(items[0][1]), figsize=(4 * len(items[0][1]), 3.2 * n))
    axes = np.atleast_2d(axes)
    for row, (label, imgs) in zip(axes, items):
        for ax, im in zip(row, imgs):
            ax.imshow(im)
            ax.axis("off")
        row[0].set_title(label, fontsize=8, loc="left")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def overlay(rgb, mask):
    o = rgb.copy()
    o[mask] = (0.4 * o[mask] + [0, 153, 0]).astype(np.uint8)
    return o


def add(a):
    out = a.out
    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"root": ".", "records": []}
    if any(r["dataset"] == a.name and r["split"] == a.split for r in index["records"]):
        raise SystemExit(f"{a.name}/{a.split} is already in {index_path}. Remove those records first.")
    if a.cmd == "add-manifest":
        man = json.loads(Path(a.manifest).read_text(encoding="utf-8-sig"))
        base = Path(a.base or man.get("path_base", "."))
        pairs = [(base / e["image"], base / e["mask"]) for e in man[a.from_split]]
        print(f"{a.name}: {len(pairs)} '{a.from_split}' records from {a.manifest}")
    else:
        pairs, no_mask, no_img = find_pairs(a.images, a.masks)
        print(f"{a.name}: {len(pairs)} pairs, {len(no_mask)} photos without mask, {len(no_img)} masks without photo")
    if not pairs:
        raise SystemExit("No pairs found; check --images/--masks.")
    dc_names, dc_im, dc_mk = deepcrack_thumbs(a.deepcrack) if a.deepcrack else ([], None, None)
    mdir = out / "masks" / a.name
    mdir.mkdir(parents=True, exist_ok=True)
    recs, flagged, report = [], [], []
    for ip, mp in pairs:
        rgb = np.array(Image.open(ip).convert("RGB"))
        mask = binarise(np.array(Image.open(mp)))
        rec = dict(dataset=a.name, split=a.split, image=str(ip.resolve()), group=re.sub(r"[_-]\d+$", "", ip.stem),
                   source_mask=str(mp.resolve()))
        reason = ""
        if rgb.shape[:2] != mask.shape:
            reason = f"size mismatch {rgb.shape[:2]} vs {mask.shape}"
        elif DEEPCRACK_NAME.search(ip.stem) or "deepcrack" in str(ip).lower():
            reason = "DeepCrack-like file name"
        sim_i = sim_m = 0.0
        match = ""
        if dc_im is not None and not reason:
            ti, tm = thumb(rgb).ravel(), mask_thumb(mask).ravel()
            si = (dc_im @ ti).max(axis=1)
            sm = (dc_mk @ tm).max(axis=1)
            j = int(np.argmax(np.maximum(si, np.minimum(si, sm))))
            sim_i, sim_m, match = float(si[j]), float(sm[j]), dc_names[j]
            if sim_i >= 0.92 or (sim_i >= 0.80 and sim_m >= 0.80):
                reason = f"matches DeepCrack {match} (photo {sim_i:.3f}, mask {sim_m:.3f})"
                if len(flagged) < 16:
                    dimg = np.array(Image.open(Path(a.deepcrack) / match).convert("RGB"))
                    flagged.append((f"{ip.name} vs {match}  photo {sim_i:.2f} mask {sim_m:.2f}", [rgb, dimg]))
        if not reason:
            mpath = mdir / (ip.stem + ".png")
            Image.fromarray((mask * 255).astype(np.uint8)).save(mpath)
            rec["mask"] = str(mpath.resolve())
            rec["foreground"] = float(mask.mean())
        else:
            rec["excluded"] = reason
        report.append(dict(image=ip.name, best_deepcrack_match=match, photo_sim=round(sim_i, 4),
                           mask_sim=round(sim_m, 4), excluded=reason))
        recs.append(rec)
    kept = [r for r in recs if not r.get("excluded")]
    index["records"] += recs
    out.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=1))
    review = out / "review"
    review.mkdir(parents=True, exist_ok=True)
    with (review / f"{a.name}_{a.split}_screen.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(sorted(report, key=lambda r: -r["photo_sim"]))
    rng = np.random.default_rng(0)
    pick = [kept[i] for i in rng.choice(len(kept), size=min(8, len(kept)), replace=False)] if kept else []
    items = []
    for r in pick:
        rgb = np.array(Image.open(r["image"]).convert("RGB"))
        mk = np.array(Image.open(r["mask"])) > 127
        items.append((Path(r["image"]).name, [rgb, overlay(rgb, mk)]))
    sheet(items, review / f"{a.name}_{a.split}_preview.png", f"{a.name} ({a.split}): photo | mask in green")
    sheet(flagged, review / f"{a.name}_{a.split}_flagged.png", "excluded as DeepCrack overlap: external | DeepCrack")
    from collections import Counter
    print(f"kept {len(kept)}, excluded {len(recs) - len(kept)}:",
          dict(Counter(r["excluded"].split(" (")[0].split(" ")[0] for r in recs if r.get("excluded"))))
    print(f"check {review / f'{a.name}_{a.split}_preview.png'} and {review / f'{a.name}_{a.split}_screen.csv'}")


def summary(a):
    from scipy import ndimage
    from skimage.morphology import skeletonize
    index = json.loads((a.out / "index.json").read_text())
    groups = {}
    for r in index["records"]:
        groups.setdefault((r["dataset"], r["split"]), []).append(r)
    print(f"{'dataset':14s} {'split':10s} {'kept':>5s} {'excl':>5s} {'fg %':>6s} {'median width px':>16s}")
    for (ds, sp), rs in sorted(groups.items()):
        kept = [r for r in rs if not r.get("excluded")]
        widths = []
        for r in kept[:40]:
            m = np.array(Image.open(r["mask"])) > 127
            sk = skeletonize(m)
            if sk.any():
                widths.append(2 * np.median(ndimage.distance_transform_edt(m)[sk]))
        fg = 100 * np.mean([r["foreground"] for r in kept]) if kept else 0
        print(f"{ds:14s} {sp:10s} {len(kept):5d} {len(rs) - len(kept):5d} {fg:6.2f} "
              f"{np.median(widths) if widths else 0:16.1f}")
    print("DeepCrack reference: about 3-4 % foreground, median width about 6 px (full-width annotation).")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("add")
    q.add_argument("--out", type=Path, default=Path("ext"))
    q.add_argument("--name", required=True)
    q.add_argument("--split", required=True, choices=("train", "validation", "test"))
    q.add_argument("--images", type=Path, required=True)
    q.add_argument("--masks", type=Path, required=True)
    q.add_argument("--deepcrack", type=Path, help="DeepCrack folder; strongly recommended (leakage guard)")
    q2 = sub.add_parser("add-manifest", help="add one split of an audited split JSON (e.g. your CFD manifest)")
    q2.add_argument("--out", type=Path, default=Path("ext"))
    q2.add_argument("--name", required=True)
    q2.add_argument("--split", required=True, choices=("train", "validation", "test"), help="role in v3")
    q2.add_argument("--manifest", type=Path, required=True)
    q2.add_argument("--from-split", default="train", help="which split of that manifest to take")
    q2.add_argument("--base", type=Path, help="folder the manifest paths are relative to (default: its path_base)")
    q2.add_argument("--deepcrack", type=Path)
    s = sub.add_parser("summary")
    s.add_argument("--out", type=Path, default=Path("ext"))
    a = p.parse_args()
    summary(a) if a.cmd == "summary" else add(a)


if __name__ == "__main__":
    main()

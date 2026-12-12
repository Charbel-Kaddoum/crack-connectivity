"""False-bridge test sites on the transfer sets (CRKWH100, CrackLS315, optional LSU iPhone). CPU only.

Built from the REFERENCE masks only. No prediction is read here, so labelling stays blind.

Step 1, propose (writes review sheets and a CSV to label in Excel):
    python make_bridge_sites.py propose                     (CRKWH100 + CrackLS315)
    python make_bridge_sites.py propose --lsu               (also the LSU iPhone set)
  bridges/separation_review.csv          fill the 'decision' column
  bridges/review_sheets/sheet_XXX.png    what to look at: same layout as your DeepCrack sheets (photo | crack A/B | reference)
  bridges/continuity_auto.csv            automatic continuity sites (no review needed; for the trade-off)

Step 2, review, in the CSV's order (top to bottom). For each numbered candidate type
  separate = two genuinely different cracks (a predicted join here would be a false bridge)
  same     = one crack with a gap in the annotation, or a junction (excluded)
  unsure   = cannot tell (excluded)
  (blank)  = not reviewed (excluded)
You may stop once you have enough 'separate' rows (aim for 50 or more); leave the rest blank.
The order is fixed by reference geometry and a seeded shuffle, never by any model, so stopping
early cannot favour a model. Do NOT look at any prediction for these images before freezing.

Step 3, freeze:
    python make_bridge_sites.py freeze
  bridges/bridge_sites_frozen.json  (SHA-256 + timestamp; score_bridges.py refuses to run without it)

Candidate order (from the earlier DeepCrack review: side-side pairs were mostly separate; tip-side
pairs were separate mostly when the gap was >= 10 px and the tip did not point at the other crack;
tip-tip pairs were almost always one crack with an annotation gap):
  P1 side-side   P2 tip-side, gap >= 10 px, tip not pointing at the other crack
  P3 other tip-side   P4 tip-tip, not collinear   (collinear tip-tip pairs are left out unless --include-tip-tip)
"""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from common import EIGHT, skeleton
from sites import continuity_sites, separation_candidates, _bfs

FIELDS = ["site", "dataset", "image", "type", "gap", "decision", "note", "priority", "points_at_other", "key", "group", "kind",
          "ax", "ay", "bx", "by", "radius", "x0", "x1", "y0", "y1", "photo_path", "mask_path"]
CONT_FIELDS = ["site", "dataset", "image", "key", "group", "kind", "ax", "ay", "bx", "by", "radius", "gap",
               "x0", "x1", "y0", "y1"]


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows and len(rows[0]) == 1 and ";" in next(iter(rows[0])):   # Excel in a ';' locale
        with Path(path).open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter=";"))
    return rows


# ----------------------------------------------------------------------------- data
def load_records(a):
    """[(dataset, key, image_name, group, image_path, mask_path)]. key = the key used in the saved maps."""
    out = []
    idx = json.loads(a.external.read_text(encoding="utf-8"))
    root = Path(idx.get("root", "."))
    for ds in a.sets:
        recs = [r for r in idx["records"] if r["dataset"] == ds and r["split"] == "test" and not r.get("excluded")]
        if not recs:
            raise SystemExit(f"No test records for '{ds}' in {a.external}")
        for r in recs:
            name = Path(r["image"]).name
            out.append((ds, f"{ds}__{name}", name, f"{ds}:{r.get('group', name)}", root / r["image"], root / r["mask"]))
    if a.lsu:
        sidx = json.loads(a.sealed_index.read_text(encoding="utf-8"))
        names = sorted({r["dataset"] for r in sidx["records"] if r["dataset"].startswith("lsu")})
        if not names:
            raise SystemExit(f"No lsu* dataset in {a.sealed_index}")
        for r in sidx["records"]:
            if r["dataset"] in names and not r.get("excluded"):
                name = Path(r["image"]).name
                out.append((r["dataset"], name, name, f"{r['dataset']}:{r.get('group', name)}",
                            Path(r["image"]), Path(r["mask"])))
    return out


def load_pair(img, msk):
    with Image.open(img) as im:
        rgb = np.array(im.convert("RGB"))
    with Image.open(msk) as im:
        ref = np.array(im.convert("L")) > 127
    if rgb.shape[:2] != ref.shape:
        raise ValueError(f"size mismatch {img}")
    return rgb, ref


# ----------------------------------------------------------------------------- geometry
def tip_direction(skel_comp, tip, back=8):
    """Unit vector the crack points along at this tip (from the skeleton ~back px behind it to the tip)."""
    dist, _ = _bfs(skel_comp, tuple(int(v) for v in tip))
    pts = [p for p, d in dist.items() if back - 2 <= d <= back + 2] or [p for p, d in dist.items() if d > 0]
    if not pts:
        return None
    v = np.array(tip, float) - np.mean(np.array(pts, float), axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def angle_to(direction, src, dst):
    if direction is None:
        return 180.0
    g = np.array(dst, float) - np.array(src, float)
    n = np.linalg.norm(g)
    if n == 0:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(direction @ (g / n), -1, 1))))


def candidates(ref, a):
    found = separation_candidates(ref, max_gap=a.max_gap, per_image=10 ** 6, radius=a.radius, margin=a.margin)
    if not found:
        return []
    labels, _ = ndimage.label(ref, EIGHT)
    out = []
    for s in found:
        pa, pb = (s["ay"], s["ax"]), (s["by"], s["bx"])
        points = []
        for p, q in ((pa, pb), (pb, pa)):
            comp = labels == labels[p]
            sk = skeleton(comp) & comp
            near = ndimage.convolve(sk.astype(np.uint8), EIGHT.astype(np.uint8), mode="constant") - sk
            ends = np.argwhere(sk & (near == 1))
            is_tip = len(ends) and np.abs(ends - np.array(p)).max(1).min() <= 4
            points.append(bool(is_tip) and angle_to(tip_direction(sk, p), p, q) <= a.point_angle)
        t = s["type"]
        if t == "side-side":
            pr = 1
        elif t == "tip-side":
            pr = 2 if (s["gap"] >= 10 and not any(points)) else 3
        else:
            pr = 5 if all(points) else 4      # tip-tip, both tips pointing at each other = collinear
        if pr == 5 and not a.include_tip_tip:
            continue
        s["priority"], s["points_at_other"] = pr, "yes" if any(points) else "no"
        out.append(s)
    out.sort(key=lambda s: (s["priority"], s["gap"]))
    return out[:a.per_image]


# ----------------------------------------------------------------------------- sheets
def render_sheets(cands, out_dir, per_sheet=8):
    """Same layout as the earlier DeepCrack review sheets (sheet_12 ... sheet_25):
    photo | crack A (cyan) / crack B (orange), other reference pieces grey | reference in green on the photo,
    120 x 120 px window around the pair, anchor circles in cyan / orange.
    Only change: the transfer sets annotate cracks as 1-px centre-lines, which disappear at this size,
    so reference lines are drawn 1 px thicker in panels 2 and 3 (the photo panel is untouched)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("sheet_*.png"):
        f.unlink()
    cache = {}
    for start in range(0, len(cands), per_sheet):
        chunk = cands[start:start + per_sheet]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(10.5, 3.5 * len(chunk)))
        axes = np.atleast_2d(axes)
        for row, s in zip(axes, chunk):
            if s["key"] not in cache:
                cache.clear()
                cache[s["key"]] = load_pair(s["_img"], s["_msk"])
            rgb, ref = cache[s["key"]]
            labels, _ = ndimage.label(ref, EIGHT)
            la, lb = labels[s["ay"], s["ax"]], labels[s["by"], s["bx"]]
            cy, cx = (s["ay"] + s["by"]) // 2, (s["ax"] + s["bx"]) // 2
            half = 60
            y0, y1 = max(0, cy - half), min(ref.shape[0], cy + half)
            x0, x1 = max(0, cx - half), min(ref.shape[1], cx + half)
            win = np.s_[y0:y1, x0:x1]
            lab = labels[win]
            thin = ref[win].mean() < 0.02 and ref.sum() < 3 * skeleton(ref).sum()   # centre-line style annotation
            grow = (lambda m: ndimage.binary_dilation(m, EIGHT)) if thin else (lambda m: m)
            two = np.full(lab.shape + (3,), 255, np.uint8)
            two[grow(lab > 0)] = (190, 190, 190)
            two[grow(lab == la)] = (0, 170, 220)
            two[grow(lab == lb)] = (240, 140, 0)
            overlay = rgb[win].copy()
            g = grow(ref[win])
            overlay[g] = (0.5 * overlay[g] + [0, 127, 0]).astype(np.uint8)
            name = s["image"] if s["dataset"] in s["image"] else f"{s['dataset']}/{s['image']}"
            for ax, img, title in ((row[0], rgb[win], "photo"), (row[1], two, "crack A / crack B"),
                                   (row[2], overlay, "reference")):
                ax.imshow(img, interpolation="nearest")
                for px, py, c in ((s["ax"], s["ay"], "cyan"), (s["bx"], s["by"], "orange")):
                    ax.add_patch(plt.Circle((px - x0, py - y0), s["radius"] + 1, fill=False, color=c, lw=1.5))
                ax.set_title(f"#{s['site']} {name} {s['type']} gap {s['gap']}px | {title}", fontsize=8)
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"sheet_{start // per_sheet + 1:03d}.png", dpi=100)
        plt.close(fig)


# ----------------------------------------------------------------------------- commands
def _one_image(rec, a):
    ds, key, name, group, img, msk = rec
    rgb, ref = load_pair(img, msk)
    base = dict(dataset=ds, image=name, key=key, group=group)
    found = [dict(base, _img=str(img), _msk=str(msk), photo_path=str(Path(img).resolve()), mask_path=str(Path(msk).resolve()), **s) for s in candidates(ref, a)]
    ks = [dict(base, **s) for s in continuity_sites(ref, length=a.length, radius=a.radius)]
    return found, ks


def propose(a):
    out = a.out
    if (out / "bridge_sites_frozen.json").exists():
        raise SystemExit(f"{out / 'bridge_sites_frozen.json'} exists: sites are frozen. Use a new --out to start over.")
    if (out / "separation_review.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out / 'separation_review.csv'} exists (your labels?). Add --overwrite to replace it.")
    recs = load_records(a)
    seps, cont = [], []
    from concurrent.futures import ProcessPoolExecutor
    workers = max(1, a.workers)
    with ProcessPoolExecutor(workers) as pool:
        for i, (found, ks) in enumerate(pool.map(_one_image, recs, [a] * len(recs), chunksize=4), 1):
            seps += found
            cont += ks
            if i % 50 == 0:
                print(f"  {i}/{len(recs)} images, {len(seps)} candidates so far", flush=True)
    rng = random.Random(a.seed)
    for s in seps:
        s["_r"] = rng.random()
    seps.sort(key=lambda s: (s["priority"], s["_r"]))     # fixed order: priority, then seeded shuffle
    for i, s in enumerate(seps, 1):
        s["site"] = f"B{i:04d}"
        s["decision"], s["note"] = "", ""
    for i, s in enumerate(cont, 1):
        s["site"] = f"K{i:04d}"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "separation_review.csv", seps, FIELDS)
    write_csv(out / "continuity_auto.csv", cont, CONT_FIELDS)
    render_sheets(seps, out / "review_sheets")
    (out / "PROPOSED.json").write_text(json.dumps(dict(
        proposed_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        args={k: str(v) for k, v in vars(a).items()}, candidates=len(seps), continuity=len(cont),
        rule="reference masks only; no prediction read"), indent=1), encoding="utf-8")
    print(f"\n{len(seps)} separation candidates in {len({s['key'] for s in seps})} images; {len(cont)} continuity sites.")
    print("Per dataset:", dict(Counter(s["dataset"] for s in seps)))
    print("Per priority:", dict(sorted(Counter(s["priority"] for s in seps).items())),
          "(P1 side-side, P2 tip-side gap>=10 not pointing, P3 other tip-side, P4 tip-tip)")
    print("Source folders (photo | mask):")
    for ds in sorted({r[0] for r in recs}):
        one = next(r for r in recs if r[0] == ds)
        print(f"  {ds}: {Path(one[4]).resolve().parent} | {Path(one[5]).resolve().parent}")
    print(f"Sheets: {(out / 'review_sheets').resolve()} (8 per sheet, same order as the CSV).")
    print(f"Label {out / 'separation_review.csv'} top to bottom; stop when you have ~50+ 'separate'.")


def _site(r):
    s = dict(r)
    for k in ("ax", "ay", "bx", "by", "radius", "x0", "x1", "y0", "y1"):
        s[k] = int(float(s[k]))
    s["gap"] = float(s.get("gap") or 0)
    return s


def freeze(a):
    out = a.out
    f = out / "bridge_sites_frozen.json"
    history, old = [], None
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
        history = old.get("history", [])
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if a.extend:
            history.append(dict(at=now, action="extend", previous_frozen_at=old["frozen_at_utc"],
                                previous_sha256=old["sha256"], previous_counts=old["counts"]))
        elif a.refreeze:
            if (Path(a.results) / "SCORED_BRIDGES.json").exists():
                raise SystemExit("Scoring already ran on these sites; changing labels now would be selection. Refused. "
                                 "To ADD labels further down the list, use --extend.")
            history.append(dict(at=now, action="refreeze", reason=a.refreeze, previous_sha256=old["sha256"]))
        else:
            raise SystemExit(f"{f} exists. To add labels further down the list use --extend; "
                             "--refreeze \"reason\" only fixes a mistake found BEFORE any scoring.")
    review = read_csv(out / "separation_review.csv")
    dec = [(r.get("decision") or "").strip().lower() for r in review]
    dec = [{"sep": "separate", "s": "separate", "x": "same", "u": "unsure", "?": "unsure", "unclear": "unsure",
            "not sure": "unsure", "seperate": "separate"}.get(d, d) for d in dec]
    bad = [r["site"] for r, d in zip(review, dec) if d not in ("separate", "same", "unsure", "")]
    if bad:
        raise SystemExit(f"Unknown decision in {bad[:10]}. Use separate / same / unsure, or leave blank.")
    seps = []
    for r, d in zip(review, dec):
        if d == "separate":
            s = _site(r)
            s["kind"] = "separation"
            s["note"] = r.get("note", "")
            seps.append(s)
    if not seps:
        raise SystemExit("No 'separate' rows yet.")
    if old is not None and a.extend:
        # earlier labels must be exactly as frozen: only rows that were blank may gain a label
        old_sep = {x["site"] for x in old["sites"] if x["kind"] == "separation"}
        new_sep = {x["site"] for x in seps}
        old_dec = old.get("decisions")
        if old_dec:
            changed = [k for k, d in old_dec.items() if d and dict(zip([r["site"] for r in review], dec)).get(k) != d]
        else:   # first freeze did not store every decision: check its reviewed block and its separate set
            k = old["counts"]["reviewed"] + old["counts"].get("skipped_inside_reviewed_range", 0)
            block = [r["site"] for r in review[:k]]
            changed = [x for x in old_sep if x not in new_sep]
            strict = old["counts"].get("skipped_inside_reviewed_range", 0) == 0
            changed += [x for x, d in zip(block, dec[:k]) if (d == "separate") != (x in old_sep) or (strict and not d)]
        if changed:
            raise SystemExit(f"--extend refused: these earlier rows changed or were cleared: {sorted(set(changed))[:10]}. "
                             "Only add labels to rows that were blank.")
        print(f"--extend: earlier labels unchanged ({len(old_sep)} separate kept); {len(new_sep - old_sep)} new separate.")
    last = max((i for i, d in enumerate(dec) if d), default=-1)
    gaps = [r["site"] for r, d in zip(review[:last + 1], dec[:last + 1]) if not d]
    cont = [_site(r) for r in read_csv(out / "continuity_auto.csv")]
    for s in cont:
        s["kind"] = "continuity"
    sites = seps + cont
    body = json.dumps(sites, sort_keys=True)
    counts = dict(reviewed=sum(bool(d) for d in dec), candidates=len(review), separate=len(seps),
                  same=dec.count("same"), unsure=dec.count("unsure"), skipped_inside_reviewed_range=len(gaps),
                  separate_per_dataset=dict(Counter(s["dataset"] for s in seps)),
                  continuity=len(cont), continuity_per_dataset=dict(Counter(s["dataset"] for s in cont)))
    if old is not None:
        stamp = old["frozen_at_utc"].replace(":", "").replace("-", "")[:15]
        (out / f"bridge_sites_frozen_{stamp}.json").write_text(json.dumps(old, indent=1), encoding="utf-8")
    f.write_text(json.dumps(dict(decisions={r["site"]: d for r, d in zip(review, dec)}, frozen_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 sha256=hashlib.sha256(body.encode()).hexdigest(), counts=counts, history=history,
                                 rule="reference masks only; labelled before any prediction of these images was viewed",
                                 sites=sites), indent=1), encoding="utf-8")
    print(json.dumps(counts, indent=1))
    if gaps:
        print(f"Note: {len(gaps)} blank rows above your last label (e.g. {gaps[:5]}); they are excluded.")
    if len(seps) < 50:
        print(f"Only {len(seps)} separate sites: intervals will be wide. Labelling more before scoring is fine.")
    print(f"Frozen: {f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("propose")
    q.add_argument("--external", type=Path, default=Path("ext/index.json"))
    q.add_argument("--sets", nargs="+", default=["crkwh100", "crackls315"])
    q.add_argument("--lsu", action="store_true", help="also the LSU iPhone set (ext_sealed_v7, already scored once)")
    q.add_argument("--sealed-index", type=Path, default=Path("ext_sealed_v7/index.json"))
    q.add_argument("--out", type=Path, default=Path("bridges"))
    q.add_argument("--max-gap", type=float, default=25.0)
    q.add_argument("--per-image", type=int, default=4, help="max candidates per image")
    q.add_argument("--radius", type=int, default=3)
    q.add_argument("--margin", type=int, default=20)
    q.add_argument("--length", type=int, default=80, help="continuity path length (skeleton steps)")
    q.add_argument("--point-angle", type=float, default=35.0, help="tip 'points at' the other crack below this angle")
    q.add_argument("--include-tip-tip", action="store_true", help="also list collinear tip-tip pairs (mostly 'same')")
    q.add_argument("--seed", type=int, default=2026)
    q.add_argument("--overwrite", action="store_true")
    q.add_argument("--workers", type=int, default=max(1, (__import__("os").cpu_count() or 2) - 1),
                   help="CPU processes (default: all cores but one)")
    f = sub.add_parser("freeze")
    f.add_argument("--out", type=Path, default=Path("bridges"))
    f.add_argument("--results", type=Path, default=Path("results_bridges"))
    f.add_argument("--refreeze", default="")
    f.add_argument("--extend", action="store_true", help="add labels further down the list after an earlier freeze")
    a = p.parse_args()
    propose(a) if a.cmd == "propose" else freeze(a)


if __name__ == "__main__":
    main()

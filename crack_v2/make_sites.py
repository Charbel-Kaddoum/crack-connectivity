"""Build the marked test sites from reference masks, review them, then freeze them.

Step 1, propose (needs only the masks, never a prediction):
    python make_sites.py propose --data D --manifest M --out sites
  writes sites/continuity_test.csv                    (automatic, no review needed)
         sites/separation_review.csv                  (fill in the 'decision' column)
         sites/review_sheets/sheet_XX.png             (what to look at)

Step 2, review: open each sheet. For every numbered separation candidate decide
  separate  = two genuinely different cracks (a join here would be a false bridge)
  same      = one crack with a gap in the annotation (exclude)
  unsure    = cannot tell (exclude)
and type it in the 'decision' column of separation_review.csv. Do this BEFORE you
look at any test prediction. Side-side and tip-side pairs come first and need a
decision. Tip-tip pairs (listed last) are mostly annotation gaps in one crack; you
may leave them blank and they are excluded, or review them if you have time.

Step 3, freeze:
    python make_sites.py freeze --out sites [--old-sites reference_scoring_sites.csv]
  writes sites/test_sites_frozen.json with a SHA-256 and a timestamp.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import image_id, load_manifest, read_pair
from sites import continuity_sites, separation_candidates

FIELDS = ["site", "image", "group", "kind", "type", "ax", "ay", "bx", "by", "radius", "gap", "x0", "x1", "y0", "y1"]


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def render_sheets(cands, pictures, out_dir, per_sheet=8):
    """Each candidate: photo | crack A (cyan) and crack B (orange) | all reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage
    from common import EIGHT
    out_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(cands), per_sheet):
        chunk = cands[start:start + per_sheet]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(10.5, 3.5 * len(chunk)))
        axes = np.atleast_2d(axes)
        for row, s in zip(axes, chunk):
            rgb, ref = pictures[s["image"]]
            labels, _ = ndimage.label(ref, EIGHT)
            la, lb = labels[s["ay"], s["ax"]], labels[s["by"], s["bx"]]
            cy, cx = (s["ay"] + s["by"]) // 2, (s["ax"] + s["bx"]) // 2
            half = 60  # 120 x 120 context window
            y0, y1 = max(0, cy - half), min(ref.shape[0], cy + half)
            x0, x1 = max(0, cx - half), min(ref.shape[1], cx + half)
            win = np.s_[y0:y1, x0:x1]
            lab = labels[win]
            two = np.full(lab.shape + (3,), 255, np.uint8)
            two[lab > 0] = (190, 190, 190)
            two[lab == la] = (0, 170, 220)
            two[lab == lb] = (240, 140, 0)
            overlay = rgb[win].copy()
            overlay[ref[win]] = (0.5 * overlay[ref[win]] + [0, 127, 0]).astype(np.uint8)
            for ax, img, title in ((row[0], rgb[win], "photo"), (row[1], two, "crack A / crack B"),
                                   (row[2], overlay, "reference")):
                ax.imshow(img, interpolation="nearest")
                for px, py, c in ((s["ax"], s["ay"], "cyan"), (s["bx"], s["by"], "orange")):
                    ax.add_patch(plt.Circle((px - x0, py - y0), s["radius"] + 1, fill=False, color=c, lw=1.5))
                ax.set_title(f"#{s['site']} {s['image']} {s['type']} gap {s['gap']}px | {title}", fontsize=8)
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"sheet_{start // per_sheet + 1:02d}.png", dpi=100)
        plt.close(fig)


def propose(a):
    test = load_manifest(a.manifest)["test"]
    cont, seps, pictures = [], [], {}
    for r in test:
        rgb, ref = read_pair(a.data, r)
        name = image_id(r)
        for s in continuity_sites(ref, length=a.length):
            cont.append(dict(image=name, group=r["group"], **s))
        found = separation_candidates(ref, max_gap=a.max_gap, per_image=a.per_image)
        if found:
            pictures[name] = (rgb, ref)
        for s in found:
            seps.append(dict(image=name, group=r["group"], **s))
    for i, s in enumerate(cont, 1):
        s["site"] = f"C{i:03d}"
    seps.sort(key=lambda s: (s["type"] == "tip-tip", s["image"]))
    for i, s in enumerate(seps, 1):
        s["site"] = f"S{i:03d}"
        s["decision"] = ""
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(a.out / "continuity_test.csv", cont, FIELDS)
    write_csv(a.out / "separation_review.csv", seps, FIELDS + ["decision"])
    render_sheets(seps, pictures, a.out / "review_sheets")
    print(f"{len(cont)} continuity sites in {len({s['image'] for s in cont})} images; "
          f"{len(seps)} separation candidates to review in {len(pictures)} images.")
    from collections import Counter
    print("Candidate types:", dict(Counter(s["type"] for s in seps)), "(tip-tip pairs are listed last)")
    print(f"Open {a.out / 'review_sheets'} and fill 'decision' in {a.out / 'separation_review.csv'}")


def _ints(s):
    out = dict(s)
    for k in ("ax", "ay", "bx", "by", "radius", "x0", "x1", "y0", "y1"):
        out[k] = int(float(out[k]))
    out["gap"] = float(out.get("gap") or 0)
    return out


def freeze(a):
    cont = [_ints(s) for s in read_csv(a.out / "continuity_test.csv")]
    review = read_csv(a.out / "separation_review.csv")
    decisions = [r["decision"].strip().lower() for r in review]
    # tip-tip pairs may be left blank (= not reviewed, excluded); the others need a decision
    decisions = [d or ("unreviewed" if r.get("type") == "tip-tip" else "") for r, d in zip(review, decisions)]
    allowed = ("separate", "same", "unsure", "unreviewed")
    if any(d not in allowed for d in decisions):
        bad = [r["site"] for r, d in zip(review, decisions) if d not in allowed]
        raise SystemExit(f"Every candidate needs separate/same/unsure. Missing or misspelled: {bad[:10]} ...")
    seps = [_ints(r) for r, d in zip(review, decisions) if d == "separate"]
    for s in cont:
        s["source"] = "auto_reference"
    for s in seps:
        s["source"] = "auto_reference_human_checked"
    old = []
    if a.old_sites:
        for i, r in enumerate(read_csv(a.old_sites), 1):
            if r.get("eligible", "true").lower() != "true":
                continue
            kind = "continuity" if r["kind"] == "continuity" else "separation"
            old.append(dict(site=f"N{i:02d}_" + Path(r["image"]).stem + "_" + kind[:3], image=Path(r["image"]).name,
                            group=r.get("group", ""), kind=kind, radius=int(r["anchor_radius"]), gap=0.0,
                            source="november_sites",
                            **{k: int(r[k]) for k in ("ax", "ay", "bx", "by", "x0", "x1", "y0", "y1")}))
    sites = cont + seps + old
    body = json.dumps(sites, sort_keys=True)
    frozen = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  sha256=hashlib.sha256(body.encode()).hexdigest(),
                  counts=dict(continuity=len(cont), separation=len(seps), november=len(old),
                              reviewed=len(review), rejected_same=decisions.count("same"),
                              rejected_unsure=decisions.count("unsure"),
                              unreviewed_tip_tip=decisions.count("unreviewed")),
                  rule="built from reference masks only, before any test prediction was viewed",
                  sites=sites)
    (a.out / "test_sites_frozen.json").write_text(json.dumps(frozen, indent=1))
    print(json.dumps(frozen["counts"]), "sha256", frozen["sha256"][:16])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("propose")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--manifest", type=Path, required=True)
    q.add_argument("--out", type=Path, default=Path("sites"))
    q.add_argument("--length", type=int, default=80, help="continuity path length in skeleton steps")
    q.add_argument("--max-gap", type=float, default=25.0)
    q.add_argument("--per-image", type=int, default=2, help="max separation candidates per image")
    f = sub.add_parser("freeze")
    f.add_argument("--out", type=Path, default=Path("sites"))
    f.add_argument("--old-sites", type=Path, help="optional November reference_scoring_sites.csv")
    a = p.parse_args()
    propose(a) if a.cmd == "propose" else freeze(a)


if __name__ == "__main__":
    main()

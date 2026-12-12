"""Save probability maps (uint8 0-255, same format as v2) for v3 runs.

    python predict_v3.py --data D --manifest M --split validation           (all v3 runs)
    python predict_v3.py --data D --manifest M --split test                 (after select_v3.py froze the choice)
    python predict_v3.py --data D --manifest M --fresh crkwh100 --external ext\\index.json --v2-runs ..\\crack_v2\\runs

For every run two files are written: probs_<split>.npz (one view) and probs_<split>_tta.npz
(average of 4 mirrored views: none, horizontal, vertical, both). Which one is used is
decided on validation by select_v3.py.

Test and fresh-dataset predictions are refused until results_v3/frozen_v3.json exists, and
only the runs named there are predicted. For a fresh external dataset the v2 baseline and
soft-clDice runs are predicted too (with --v2-runs), so all models are compared on images
none of them has seen.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import build_model as build_v2, image_id, load_manifest, read_pair
from data import to_tensor
from models import load_run


@torch.inference_mode()
def predict_maps(model, pictures, device, tta, v2=False):
    amp = device.type == "cuda"
    out = {}
    for key, rgb in pictures:
        x = to_tensor(rgb).to(device)
        views = [(False, False)] + ([(True, False), (False, True), (True, True)] if tta else [])
        acc = 0
        for fh, fv in views:
            xi = x.flip(-1) if fh else x
            xi = xi.flip(-2) if fv else xi
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp and not v2):
                y = model(xi)
            y = (y if v2 else y["logits"]).float().sigmoid()
            y = y.flip(-2) if fv else y
            y = y.flip(-1) if fh else y
            acc = acc + y
        prob = (acc / len(views))[0, 0].cpu().numpy()
        out[key] = np.round(prob * 255).astype(np.uint8)
    return out


def v3_runs(runs):
    return sorted(d for d in Path(runs).iterdir()
                  if (d / "best_model.pt").exists() and (d / "config.json").exists()
                  and json.loads((d / "config.json").read_text()).get("mode") == "deepcrack")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--split", choices=("validation", "test"))
    p.add_argument("--fresh", help="name of an external TEST dataset in the index (zero-shot evaluation)")
    p.add_argument("--external", type=Path, default=Path("ext/index.json"))
    p.add_argument("--v2-runs", type=Path, help="crack_v2 runs folder (needed with --fresh)")
    p.add_argument("--runs", type=Path, default=Path("runs_v3"))
    p.add_argument("--frozen", type=Path, default=Path("results_v3/frozen_v3.json"))
    p.add_argument("--only", nargs="*", help="only these run names")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if bool(a.split) == bool(a.fresh):
        raise SystemExit("Give exactly one of --split or --fresh.")
    device = torch.device(a.device)

    names = [d.name for d in v3_runs(a.runs)]
    v2_names = []
    if a.split == "test" or a.fresh:
        if not a.frozen.exists():
            raise SystemExit(f"Refusing: {a.frozen} does not exist yet (run select_v3.py on validation first).")
        frozen = json.loads(a.frozen.read_text())
        names = sorted({r for m in frozen["methods"] if m["family"] == "v3" for r in m["runs"]})
        v2_names = sorted({r for m in frozen["methods"] if m["family"] == "v2" for r in m["runs"]})
    if a.only:
        names = [n for n in names if n in a.only]

    if a.fresh:
        idx = json.loads(a.external.read_text())
        rows = [r for r in idx["records"] if r["dataset"] == a.fresh and r["split"] == "test" and not r.get("excluded")]
        if not rows:
            raise SystemExit(f"No test records for dataset '{a.fresh}' in {a.external}")
        pictures = [(f"{a.fresh}__{Path(r['image']).name}", read_pair(idx["root"], r)[0]) for r in rows]
        tag = f"fresh_{a.fresh}"
    else:
        rows = load_manifest(a.manifest)[a.split]
        pictures = [(image_id(r), read_pair(a.data, r)[0]) for r in rows]
        tag = a.split

    for name in names:
        run = a.runs / name
        todo = [t for t in (False, True) if not (run / f"probs_{tag}{'_tta' if t else ''}.npz").exists()]
        if not todo:
            print(f"{name}: {tag} maps exist, skipping")
            continue
        model, _ = load_run(run, device)
        for tta in todo:
            probs = predict_maps(model, pictures, device, tta)
            np.savez_compressed(run / f"probs_{tag}{'_tta' if tta else ''}.npz", **probs)
        print(f"{name}: {len(pictures)} {tag} maps (1 view and 4-view)")

    if a.fresh:
        if not a.v2_runs:
            raise SystemExit("--v2-runs is needed for a fresh dataset (to compare with the v2 models).")
        for name in v2_names:
            run = a.v2_runs / name
            out = run / f"probs_{tag}.npz"
            if out.exists():
                continue
            model = build_v2().to(device)
            model.load_state_dict(torch.load(run / "best_model.pt", map_location=device, weights_only=True))
            model.eval()
            np.savez_compressed(out, **predict_maps(model, pictures, device, False, v2=True))
            print(f"v2 {name}: {len(pictures)} {tag} maps")


if __name__ == "__main__":
    main()

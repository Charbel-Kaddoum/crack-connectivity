"""Save probability maps (uint8, 0-255) for a split, one .npz per trained run.

    python predict.py --data D --manifest M --split validation
    python predict.py --data D --manifest M --split test      (only after both files below exist)

Test predictions are refused until
  sites/test_sites_frozen.json   (reviewed and frozen marked sites) and
  results/frozen_config.json     (thresholds and closing chosen on validation)
exist, so nothing about the test set can influence a choice.
For the test split only the final runs (baseline and the chosen soft-clDice weight,
all seeds) are predicted.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import build_model, image_id, load_manifest, read_pair


def final_runs(runs):
    chosen = json.loads((runs / "chosen_weight.json").read_text())["chosen_weight"]
    names = [f"baseline_s{s}" for s in (42, 43, 44)] + [f"cldice_w{chosen:g}_s{s}" for s in (42, 43, 44)]
    missing = [n for n in names if not (runs / n / "best_model.pt").exists()]
    if missing:
        raise SystemExit(f"Training not finished for: {missing}")
    return names


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--split", choices=("validation", "test"), required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--sites", type=Path, default=Path("sites/test_sites_frozen.json"))
    p.add_argument("--config", type=Path, default=Path("results/frozen_config.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    if a.split == "test":
        for f in (a.sites, a.config):
            if not f.exists():
                raise SystemExit(f"Refusing to predict the test set: {f} does not exist yet.")
        names = final_runs(a.runs)
    else:
        names = sorted(d.name for d in a.runs.iterdir() if (d / "best_model.pt").exists())
    rows = load_manifest(a.manifest)[a.split]
    pictures = [(image_id(r), read_pair(a.data, r)[0]) for r in rows]
    device = torch.device(a.device)
    for name in names:
        out = a.runs / name / f"probs_{a.split}.npz"
        if out.exists():
            print(f"{out} exists, skipping")
            continue
        model = build_model().to(device)
        model.load_state_dict(torch.load(a.runs / name / "best_model.pt", map_location=device, weights_only=True))
        model.eval()
        probs = {}
        for key, rgb in pictures:  # one image at a time: portrait and landscape both work
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div(255).to(device)
            prob = model(x).sigmoid()[0, 0].float().cpu().numpy()
            probs[key] = np.round(prob * 255).astype(np.uint8)
        np.savez_compressed(out, **probs)
        print(f"{name}: {len(probs)} {a.split} probability maps -> {out}")


if __name__ == "__main__":
    main()

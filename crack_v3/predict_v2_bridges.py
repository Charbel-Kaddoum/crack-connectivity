"""Probability maps of the v2 proposal models (compact U-Net baseline and soft-clDice, 3 seeds each) for the
images that carry frozen bridge sites. GPU, a few minutes. No training. Run from inside crack_v3:

    python predict_v2_bridges.py

* Reads bridges/bridge_sites_frozen.json (run make_bridge_sites.py freeze first). It never changes the
  review CSV or the frozen sites.
* CRKWH100 / CrackLS315: the v2 maps already exist from v3 (crack_v2/runs/<run>/probs_fresh_<set>.npz);
  those are reused and nothing is predicted for them.
* Any other set (LSU iPhone): predicts only the images that have sites, the same way v2 predicted
  DeepCrack (one view, whole image, float32, sigmoid, uint8 0-255). If a side is not a multiple of 4 the
  image is reflect-padded for the two pooling steps and the map cropped back.
  Written to bridges/maps_v2/<run>__<set>.npz (nothing is written into crack_v2 or ext_sealed_v7).
* "Baseline + closing 7x7" reuses the baseline maps; score_bridges.py applies its frozen threshold and closing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", type=Path, default=Path("bridges/bridge_sites_frozen.json"))
    ap.add_argument("--v2-folder", type=Path, default=None, help="crack_v2 folder (default: from results_v3 frozen file)")
    ap.add_argument("--out", type=Path, default=Path("bridges/maps_v2"))
    ap.add_argument("--runs", nargs="+", default=None, help="v2 run names (default: baseline_s42..44, cldice_w0.5_s42..44)")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()

    import torch
    from common import build_model
    v2 = a.v2_folder or Path(json.loads(Path("results_v3/frozen_v3_before_pretrain.json").read_text())["v2_folder"])
    runs_dir = v2 / "runs"
    names = a.runs or ([f"baseline_s{s}" for s in (42, 43, 44)] + [f"cldice_w0.5_s{s}" for s in (42, 43, 44)])
    for n in names:
        if not (runs_dir / n / "best_model.pt").exists():
            raise SystemExit(f"Missing checkpoint {runs_dir / n / 'best_model.pt'}")

    F = json.loads(a.sites.read_text(encoding="utf-8"))
    need = {}
    for s in F["sites"]:
        need.setdefault(s["dataset"], {})[s["key"]] = s
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not a.allow_cpu:
        raise SystemExit("No CUDA in this Python. Run it from the notebook cell (it uses the kernel's Python).")
    a.out.mkdir(parents=True, exist_ok=True)

    todo = {}
    for ds, keys in need.items():
        for n in names:
            f = runs_dir / n / f"probs_fresh_{ds}.npz"
            if f.exists():
                with np.load(f) as z:
                    miss = [k for k in keys if k not in z.files]
                if not miss:
                    print(f"{n} on {ds}: existing v2 maps reused ({f})")
                    continue
            out = a.out / f"{n}__{ds}.npz"
            have = set()
            if out.exists():
                with np.load(out) as z:
                    have = set(z.files)
            miss = [k for k in keys if k not in have]
            if miss:
                todo.setdefault(n, {})[ds] = miss
            else:
                print(f"{n} on {ds}: maps already in {out}")
    if not todo:
        print("Nothing to predict.")
        return

    # photo path per key: the review CSV keeps photo_path for every separation site; continuity sites
    # reuse the same images or are looked up in the dataset indexes
    paths = {}
    for s in F["sites"]:
        if s.get("photo_path"):
            paths[(s["dataset"], s["key"])] = s["photo_path"]
    for idx_file in (Path("ext/index.json"), Path("ext_sealed_v7/index.json")):
        if idx_file.exists():
            idx = json.loads(idx_file.read_text(encoding="utf-8"))
            root = Path(idx.get("root", "."))
            for r in idx["records"]:
                name = Path(r["image"]).name
                for key in (name, f"{r['dataset']}__{name}"):
                    paths.setdefault((r["dataset"], key), str(root / r["image"]))

    @torch.inference_mode()
    def predict(model, img_path):
        rgb = np.array(Image.open(img_path).convert("RGB"))
        h, w = rgb.shape[:2]
        ph, pw = (-h) % 4, (-w) % 4
        if ph or pw:
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float().div(255).to(dev)
        prob = model(x).sigmoid()[0, 0].float().cpu().numpy()[:h, :w]
        return np.round(prob * 255).astype(np.uint8)

    for n, per_ds in todo.items():
        model = build_model().to(dev)
        model.load_state_dict(torch.load(runs_dir / n / "best_model.pt", map_location=dev, weights_only=True))
        model.eval()
        for ds, keys in per_ds.items():
            out = a.out / f"{n}__{ds}.npz"
            maps = {}
            if out.exists():
                with np.load(out) as z:
                    maps = {k: z[k] for k in z.files}
            for k in keys:
                if (ds, k) not in paths:
                    raise SystemExit(f"Cannot find the photo for {ds} {k}")
                maps[k] = predict(model, paths[(ds, k)])
            np.savez_compressed(out, **maps)
            print(f"{n} on {ds}: {len(keys)} maps -> {out}", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print("Done. Next: score_bridges.py")


if __name__ == "__main__":
    main()

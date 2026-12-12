"""Fill EVERY missing probability map for the bridge test, so every model is scored on every labelled site.
GPU, no training. Run from inside crack_v3 after make_bridge_sites.py freeze:

    python predict_missing_bridges.py           (v3-family single models: r34, r34_srec, r34dino, ...)
    python predict_v2_bridges.py                (v2 models; separate script, as before)

* Looks up each model's frozen runs exactly like score_bridges.py does.
* A map counts as present if score_bridges.py can already read it: runs_v3/<run>/probs_fresh_<set>_tta.npz
  (CRKWH100, CrackLS315), or the frozen v7 recipe maps in results_sealed_v7/maps (LSU: plain R34, ens_r34,
  ens_mix_adabn). Ensembles are averages of their members and are never predicted here.
* Everything missing (on LSU: R34 + Skeleton Recall and R34 + DINOv2) is predicted the same way as every
  dev map: 4-view average (none / h / v / hv flips), no AdaBN, frozen checkpoint, uint8 0-255. Only the
  images that carry sites are predicted. Output: bridges/maps_v3/<run>__<set>.npz. Nothing is written into
  runs_v3, ext_sealed_v7 or results_sealed_v7.
* LSU is the v7 sealed set, already scored once. Predicting more frozen models on it here is a measurement
  for the bridge test only; it does not change or repeat the sealed scoring.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from score_bridges import DEFAULT_MODELS, find_method


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", type=Path, default=Path("bridges/bridge_sites_frozen.json"))
    ap.add_argument("--runs", type=Path, default=Path("runs_v3"))
    ap.add_argument("--frozen", type=Path, nargs="+",
                    default=[Path("results_v7/frozen_v7.json"), Path("results_v6/frozen_v6.json"),
                             Path("results_v5/frozen_v5.json"), Path("results_v4/frozen_v4.json")])
    ap.add_argument("--final-v7", type=Path, default=Path("frozen_final_v7.json"))
    ap.add_argument("--out", type=Path, default=Path("bridges/maps_v3"))
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()

    F = json.loads(a.sites.read_text(encoding="utf-8"))
    need = {}
    for s in F["sites"]:
        need.setdefault(s["dataset"], set()).add(s["key"])
    frozen_files = [f for f in a.frozen if f.exists()]
    final = json.loads(a.final_v7.read_text(encoding="utf-8")) if a.final_v7.exists() else {"models": []}
    covered_lsu = {m.get("prefix") for m in final["models"]}

    todo = {}                         # run -> {dataset: [keys]}
    for label, prefix in DEFAULT_MODELS:
        m = find_method(prefix, frozen_files)
        if m is None:
            print(f"skip {label}: no frozen threshold")
            continue
        single = all((a.runs / r / "best_model.pt").exists() for r in m["runs"])
        for ds, keys in need.items():
            lsu = ds.startswith("lsu")
            if lsu and prefix in covered_lsu:
                print(f"{label} on {ds}: frozen v7 maps exist")
                continue
            for run in m["runs"]:
                have = set()
                for f in (a.runs / run / f"probs_fresh_{ds}{m.get('view', '_tta')}.npz", a.out / f"{run}__{ds}.npz"):
                    if f.exists():
                        with np.load(f) as z:
                            have |= set(z.files)
                miss = sorted(keys - have)
                if not miss:
                    continue
                if not single:
                    raise SystemExit(f"{label} ({run}) has no map for {len(miss)} {ds} images and is an ensemble; "
                                     "its member maps must exist first. Tell Claude.")
                todo.setdefault(run, {})[ds] = miss
        print(f"{label}: {'nothing missing' if not any(r in todo for r in m['runs']) else 'maps to predict'}")
    if not todo:
        print("Every model already has a map for every site image. Nothing to predict.")
        return

    import torch
    try:
        import models_v7  # noqa: F401  (registers the DINOv2 / ConvNeXt architectures)
    except ImportError:
        pass
    from models import load_run
    from predict_v3 import predict_maps
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not a.allow_cpu:
        raise SystemExit("No CUDA in this Python. Run it from the notebook cell (it uses the kernel's Python).")

    paths = {(s["dataset"], s["key"]): s["photo_path"] for s in F["sites"] if s.get("photo_path")}
    for f in (Path("ext/index.json"), Path("ext_sealed_v7/index.json")):
        if f.exists():
            idx = json.loads(f.read_text(encoding="utf-8"))
            root = Path(idx.get("root", "."))
            for r in idx["records"]:
                name = Path(r["image"]).name
                for key in (name, f"{r['dataset']}__{name}"):
                    paths.setdefault((r["dataset"], key), str(root / r["image"]))
    a.out.mkdir(parents=True, exist_ok=True)
    for run, per_ds in todo.items():
        model, _ = load_run(a.runs / run, dev)
        for ds, keys in per_ds.items():
            pics = []
            for k in keys:
                if (ds, k) not in paths:
                    raise SystemExit(f"Cannot find the photo for {ds} {k}")
                pics.append((k, np.array(Image.open(paths[(ds, k)]).convert("RGB"))))
            out = a.out / f"{run}__{ds}.npz"
            maps = {}
            if out.exists():
                with np.load(out) as z:
                    maps = {k: z[k] for k in z.files}
            maps.update(predict_maps(model, pics, dev, True))
            np.savez_compressed(out, **maps)
            print(f"{run} on {ds}: {len(keys)} maps (4-view) -> {out}", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print("Done. Next: predict_v2_bridges.py (if not run yet), then score_bridges.py")


if __name__ == "__main__":
    main()

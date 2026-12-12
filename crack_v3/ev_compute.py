"""Computational requirements and hyperparameters (Model Development evidence).

    python ev_compute.py --data D --manifest M [--v2 V2] [--images 10]

Writes results_v3/evidence/compute/:
    runs.csv           every finished run (v2 and v3): arm, seed, minutes, GPU, best iteration/epoch, best val Dice@0.5
    compute.md         per model family: parameters, training time (mean ± sd over seeds), CPU inference time
                       per image (1 view and 4-view), checkpoint size
    hyperparams.md     the training settings of each arm, read from config.json / run.json
Inference is timed on this machine (CPU unless CUDA is available) on the first --images DeepCrack
TEST photos. Only speed is measured; no prediction is scored.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from ev_common import base_parser, md_table, Ctx
from common import build_model as build_v2, read_pair, load_manifest


def count(model):
    return sum(p.numel() for p in model.parameters())


def time_model(fn, xs, views):
    import torch
    times = []
    with torch.inference_mode():
        for i, x in enumerate(xs):
            t0 = time.perf_counter()
            for fh, fv in [(False, False), (True, False), (False, True), (True, True)][:views]:
                xi = x.flip(-1) if fh else x
                xi = xi.flip(-2) if fv else xi
                fn(xi)
            if i >= 2:  # first two are warm-up
                times.append(time.perf_counter() - t0)
    return float(np.mean(times)), float(np.std(times))


def main():
    p = base_parser(__doc__)
    p.add_argument("--images", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    ctx = Ctx(a)
    out = ctx.out / "compute"
    out.mkdir(parents=True, exist_ok=True)
    from models import CrackUNetV3, load_run
    from data import to_tensor
    from evaluation import write_csv

    # ---------------------------------------------------------------- runs
    rows = []
    for family, folder in (("v2", ctx.v2 / "runs"), ("v3", ctx.runs)):
        if not folder.exists():
            print(f"missing {folder}")
            continue
        for d in sorted(folder.iterdir()):
            f = d / "run.json"
            if not f.exists():
                continue
            info = json.loads(f.read_text())
            best = info.get("best", {})
            arm, _, seed = d.name.rpartition("_s")
            rows.append(dict(family=family, run=d.name, arm=arm or d.name, seed=seed if seed.isdigit() else "",
                             mode=info.get("mode", "deepcrack"), minutes=info.get("minutes"), gpu=info.get("gpu"),
                             best_step=best.get("iter", best.get("epoch")),
                             best_val_dice_050=best.get("val_dice"),
                             budget=info.get("iters", info.get("epochs")),
                             ckpt_mb=round((d / "best_model.pt").stat().st_size / 2**20, 1)
                             if (d / "best_model.pt").exists() else None))
    write_csv(out / "runs.csv", rows)
    print(f"{len(rows)} finished runs found")

    # ---------------------------------------------------------------- params
    v2m = build_v2()
    v3m = CrackUNetV3("resnet34", pretrained=False, aux_affinity=False)
    v3a = CrackUNetV3("resnet34", pretrained=False, aux_affinity=True)
    enc = sum(p.numel() for p in v3m.encoder_parameters())
    params = {"v2": count(v2m), "v3": count(v3m), "v3_aff": count(v3a), "v3_encoder": enc}

    # ---------------------------------------------------------------- inference speed
    test_rows = load_manifest(a.manifest)["test"][:a.images + 2]
    device = torch.device(a.device)
    xs = [to_tensor(read_pair(a.data, r)[0]).to(device) for r in test_rows]
    h, w = xs[0].shape[-2:]
    speed = {}
    torch.set_grad_enabled(False)
    v2_run = next((ctx.v2 / "runs" / r for r in ("baseline_s42",) if (ctx.v2 / "runs" / r / "best_model.pt").exists()), None)
    if v2_run:
        v2m.load_state_dict(torch.load(v2_run / "best_model.pt", map_location=device, weights_only=True))
    v2m.to(device).eval()
    v3_run = ctx.runs / "r34_s42"
    if (v3_run / "best_model.pt").exists():
        v3m, _ = load_run(v3_run, device)
    v3m.to(device).eval()
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    for name, model, key in (("v2", v2m, None), ("v3", v3m, "logits")):
        def fn(x, model=model, key=key):
            y = model(x)
            y = y[key] if key else y
            y.sigmoid()
            sync()
        for views in (1, 4):
            speed[(name, views)] = time_model(fn, xs, views)
            print(f"{name} {views}-view: {speed[(name, views)][0] * 1000:.0f} ms / image on {device}", flush=True)

    # ---------------------------------------------------------------- tables
    def arm_stats(fam, pred):
        rr = [r for r in rows if r["family"] == fam and pred(r) and r["minutes"] is not None]
        if not rr:
            return "n/a", "n/a", "n/a"
        mins = np.array([r["minutes"] for r in rr], float)
        gpus = sorted({str(r["gpu"]) for r in rr})
        return (f"{mins.mean():.1f} ± {mins.std(ddof=1):.1f} (n={len(mins)})" if len(mins) > 1 else f"{mins[0]:.1f}",
                ", ".join(gpus), f"{mins.sum():.0f}")

    dev = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({torch.get_num_threads()} threads)"
    table = []
    for label, fam, pred, pk, sk in (
            ("Baseline U-Net", "v2", lambda r: r["arm"] == "baseline", "v2", "v2"),
            ("Baseline U-Net + soft-clDice", "v2", lambda r: r["arm"].startswith("cldice"), "v2", "v2"),
            ("ResNet-34 U-Net", "v3", lambda r: r["arm"] == "r34", "v3", "v3"),
            ("ResNet-34 U-Net + Skeleton Recall", "v3", lambda r: r["arm"] == "r34_srec", "v3", "v3"),
            ("ResNet-34 U-Net + Skeleton Recall + affinity head", "v3", lambda r: r["arm"] == "r34_srec_aff", "v3_aff", "v3"),
            ("External pretraining stage (CRACK500+CFD)", "v3", lambda r: r["mode"] == "pretrain", "v3", "v3"),
            ("ResNet-34 U-Net + external pretraining", "v3", lambda r: r["arm"].startswith("ext_"), "v3", "v3")):
        mean_min, gpus, total = arm_stats(fam, pred)
        s1, s4 = speed[(sk, 1)], speed[(sk, 4)]
        table.append([label, f"{params[pk] / 1e6:.3f} M", mean_min, total, gpus,
                      f"{s1[0] * 1000:.0f}", f"{s4[0] * 1000:.0f}"])
    note = (f"\nParameters counted from the model code (v3 encoder alone: {params['v3_encoder'] / 1e6:.2f} M, ImageNet "
            f"initialised; the affinity head is used in training only, so inference cost equals r34). Training minutes from "
            f"each run.json (wall clock including validation). Inference: mean ms per {w}x{h} image on {dev}, "
            f"after 2 warm-up images, {len(xs) - 2} images, model forward + sigmoid only. "
            f"v2 trains on whole images for its epoch budget; v3 trains for a fixed number of 352-px crop updates.\n")
    md = md_table(["Model", "Params", "Train min / run", "Total min", "GPU", "CPU ms/img (1 view)",
                   "ms/img (4-view)"], table) + note
    (out / "compute.md").write_text(md, encoding="utf-8")
    print(md)

    # ---------------------------------------------------------------- hyperparameters
    hp_rows, seen = [], set()
    for d in sorted(ctx.runs.iterdir()) if ctx.runs.exists() else []:
        f = d / "config.json"
        if not f.exists():
            continue
        c = json.loads(f.read_text())
        arm = d.name.rsplit("_s", 1)[0] if c.get("mode") == "deepcrack" else d.name
        if arm in seen:
            continue
        seen.add(arm)
        hp_rows.append([arm, c.get("mode"), c.get("encoder"), c.get("iters"), c.get("batch"), c.get("crop"),
                        c.get("lr"), c.get("enc_lr_mult"), c.get("wd"), c.get("warmup"), c.get("srec_weight"),
                        c.get("aff_weight"), "yes" if c.get("init") else "no", c.get("external_datasets") or ""])
    v2_hp = []
    for d in sorted((ctx.v2 / "runs").iterdir()) if (ctx.v2 / "runs").exists() else []:
        f = d / "run.json"
        if f.exists():
            c = json.loads(f.read_text())
            arm = d.name.rsplit("_s", 1)[0]
            if arm not in seen:
                seen.add(arm)
                v2_hp.append([arm, c.get("epochs"), c.get("batch"), c.get("lr"), c.get("lr_min"), c.get("cl_weight"),
                              c.get("skel_iters")])
    hp = ("## v3 (AdamW, linear warm-up then cosine, random 352-px crops, dihedral + photometric augmentation, "
          "checkpoint = best validation Dice at 0.5)\n\n"
          + md_table(["Arm", "Mode", "Encoder", "Updates", "Batch", "Crop", "Decoder LR", "Encoder LR x", "Weight decay",
                      "Warm-up", "SkelRecall w", "Affinity w", "Init from pretrain", "External sets"], hp_rows)
          + "\n\n## v2 (Adam, cosine, whole images, flips; checkpoint = best validation Dice at 0.5)\n\n"
          + md_table(["Arm", "Epochs", "Batch", "LR", "LR min", "soft-clDice w", "Skeleton iters"], v2_hp)
          + "\n\nOperating points (all chosen on DeepCrack validation, FP rate matched to the v2 baseline's "
            f"{ctx.frozen['reference_fp_rate'] * 100:.3f} %):\n\n"
          + md_table(["Method", "Threshold", "Closing kernel", "Views"],
                     [[m["name"], m["threshold"], m.get("kernel", 0), 4 if m.get("view") else 1]
                      for m in ctx.frozen["methods"]]) + "\n")
    (out / "hyperparams.md").write_text(hp, encoding="utf-8")
    print(hp)
    json.dump(dict(params=params, device=dev, image_hw=[int(h), int(w)],
                   speed_ms={f"{k[0]}_{k[1]}view": [v[0] * 1000, v[1] * 1000] for k, v in speed.items()}),
              open(out / "compute.json", "w"), indent=2)


if __name__ == "__main__":
    main()

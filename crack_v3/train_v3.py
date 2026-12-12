"""Train one v3 model.

DeepCrack (the normal case):
    python train_v3.py --data D --manifest M --out runs_v3/r34_s42 --seed 42
    python train_v3.py --data D --manifest M --out runs_v3/r34_srec_s42 --srec 1.0 --seed 42
Pretraining on external crack data (prepare_external.py index), then fine-tuning:
    python train_v3.py --data D --manifest M --external ext/index.json --out runs_v3/pretrain_ext \
        --iters 6000 --seed 42 --srec 1.0
    python train_v3.py --data D --manifest M --init runs_v3/pretrain_ext/last_model.pt \
        --out runs_v3/ext_r34_srec_s42 --srec 1.0 --seed 42

Rules identical for every arm: AdamW, linear warm-up then cosine decay, batch 8 random
352 px crops, mixed precision on CUDA, validation on the 50 full DeepCrack validation
photos every --val-every updates, checkpoint with the best validation Dice at 0.5 kept
(same rule as v2), plus the last one. The DeepCrack TEST split is never opened here.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from common import image_metrics
from data import load_deepcrack, load_index, make_batch, to_tensor
from losses import objective
from models import build


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def validate(model, samples, device, amp):
    model.eval()
    dices, cldices = [], []
    for s in samples:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            prob = model(to_tensor(s.rgb).to(device))["logits"].float().sigmoid()[0, 0]
        m = image_metrics((prob >= 0.5).cpu().numpy(), s.mask)
        dices.append(m["dice"])
        cldices.append(m["cldice"])
    model.train()
    return float(np.mean(dices)), float(np.mean(cldices))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="DeepCrack folder (train_img, train_lab, ...)")
    p.add_argument("--manifest", type=Path, required=True, help="audited DeepCrack split JSON")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--external", type=Path, help="train on this external index instead of DeepCrack (pretraining)")
    p.add_argument("--external-datasets", nargs="*", help="only these dataset names from the index")
    p.add_argument("--max-per-dataset", type=int, default=0)
    p.add_argument("--init", type=Path, help="start from these weights (e.g. a pretraining run's last_model.pt)")
    p.add_argument("--encoder", default="resnet34", choices=("resnet18", "resnet34", "resnet50"))
    p.add_argument("--no-imagenet", action="store_true", help="random encoder init (ablation / offline test)")
    p.add_argument("--srec", type=float, default=0.0, help="Skeleton Recall weight")
    p.add_argument("--aff", type=float, default=0.0, help="auxiliary affinity weight")
    p.add_argument("--cl", type=float, default=0.0, help="soft-clDice weight (v2 comparison)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--crop", type=int, default=352)
    p.add_argument("--lr", type=float, default=4e-4, help="decoder learning rate")
    p.add_argument("--enc-lr-mult", type=float, default=0.25, help="encoder lr = lr * this")
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--limit", type=int, default=0, help="debug: first N train/val images")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    if (a.out / "run.json").exists():
        print(f"{a.out} already finished, skipping.")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    device = torch.device(a.device)
    amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    cfg = dict(encoder=a.encoder, srec_weight=a.srec, aff_weight=a.aff, cl_weight=a.cl,
               mode="pretrain" if a.external else "deepcrack",
               init=str(a.init) if a.init else None, seed=a.seed, iters=a.iters, batch=a.batch,
               crop=a.crop, lr=a.lr, enc_lr_mult=a.enc_lr_mult, wd=a.wd, warmup=a.warmup,
               imagenet=not a.no_imagenet, external=str(a.external) if a.external else None,
               external_datasets=a.external_datasets)
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))

    t0 = time.time()
    if a.external:
        train = load_index(a.external, "train", a.max_per_dataset, a.external_datasets)
        from collections import Counter
        print("external training images:", dict(Counter(s.source for s in train)), flush=True)
    else:
        train = load_deepcrack(a.data, a.manifest, "train", a.limit)
    val = load_deepcrack(a.data, a.manifest, "validation", a.limit)
    print(f"{len(train)} training / {len(val)} validation images loaded in {time.time() - t0:.0f}s", flush=True)

    model = build(cfg, pretrained=not a.no_imagenet and not a.init)
    if a.init:
        state = torch.load(a.init, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"initialised from {a.init} (missing {len(missing)}, unexpected {len(unexpected)})")
    model.to(device).train()
    opt = torch.optim.AdamW([{"params": list(model.encoder_parameters()), "lr": a.lr * a.enc_lr_mult},
                             {"params": model.decoder_parameters(), "lr": a.lr}], weight_decay=a.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng(a.seed)
    need_labels = a.aff > 0

    def lr_factor(it):
        if it < a.warmup:
            return (it + 1) / a.warmup
        q = (it - a.warmup) / max(1, a.iters - a.warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * q))

    best = {"val_dice": -1.0}
    order, pos = rng.permutation(len(train)), 0
    run_loss, t_last = [], time.time()
    with (a.out / "history.csv").open("w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["iter", "lr", "train_loss", "val_dice_050", "val_cldice_050", "seconds"])
        for it in range(a.iters):
            if pos + a.batch > len(order):
                order, pos = rng.permutation(len(train)), 0
            idx = order[pos:pos + a.batch]
            pos += a.batch
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_factor(it)
            batch = make_batch(train, idx, a.crop, rng, need_labels, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(batch["image"])
            loss, parts = objective(out, batch, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            run_loss.append(float(loss.detach()))
            if (it + 1) % a.val_every == 0 or it + 1 == a.iters:
                vd, vc = validate(model, val, device, amp)
                tl = float(np.mean(run_loss))
                run_loss = []
                flag = ""
                if vd > best["val_dice"]:
                    best = {"iter": it + 1, "val_dice": vd, "val_cldice": vc}
                    torch.save(model.state_dict(), a.out / "best_model.pt")
                    flag = "  <- best"
                secs = time.time() - t_last
                t_last = time.time()
                log.writerow([it + 1, f"{opt.param_groups[1]['lr']:.3g}", f"{tl:.4f}", f"{vd:.5f}", f"{vc:.5f}",
                              f"{secs:.1f}"])
                fh.flush()
                print(f"it {it + 1:5d}/{a.iters}  loss {tl:.4f} {parts}  val Dice {vd:.4f} clDice {vc:.4f}"
                      f"  {secs:.0f}s{flag}", flush=True)
    torch.save(model.state_dict(), a.out / "last_model.pt")
    info = dict(cfg, data=str(a.data), manifest=str(a.manifest), out=str(a.out),
                manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                best=best, minutes=round((time.time() - t0) / 60, 2), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                selection="best validation Dice at threshold 0.5 (same rule as v2); last_model.pt also saved")
    (a.out / "run.json").write_text(json.dumps(info, indent=2))
    print(f"Done in {info['minutes']} min. Best at iter {best.get('iter')}: val Dice {best['val_dice']:.4f}")


if __name__ == "__main__":
    main()

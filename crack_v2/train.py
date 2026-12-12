"""Train one compact U-Net on the audited DeepCrack split.

Example (one run):
    python train.py --data "C:/.../DeepCrack" --manifest split_manifest_seed42_audited.json \
        --out runs/baseline_s42 --cl-weight 0 --seed 42

Changes from the November runs, identical for every arm:
  * 80 epochs instead of 30, Adam 1e-3 with cosine decay to 1e-5
  * images cached in RAM once (about 150 MB), no worker processes (Windows safe)
  * validation every epoch: Dice and clDice at threshold 0.5; the checkpoint with the
    best validation Dice is kept (same rule for all arms), plus the last epoch
The architecture, the input scaling, the flips and the losses are unchanged.
The test split is never opened here.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from common import build_model, image_metrics, load_manifest, objective, read_pair


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_split(root, rows):
    images, masks = [], []
    for r in rows:
        rgb, ref = read_pair(root, r)
        images.append(rgb)
        masks.append(ref)
    return images, masks


def to_batch(images, masks, idx, rng, augment, device):
    xs, ys = [], []
    for i in idx:
        x, y = images[i], masks[i]
        if augment:
            if rng.random() < 0.5:  # horizontal flip, same for image and mask
                x, y = x[:, ::-1], y[:, ::-1]
            if rng.random() < 0.5:  # vertical flip
                x, y = x[::-1], y[::-1]
        xs.append(np.ascontiguousarray(x))
        ys.append(np.ascontiguousarray(y))
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float().div_(255)
    y = torch.from_numpy(np.stack(ys)).unsqueeze(1).float()
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.inference_mode()
def validate(model, images, masks, device, cl_weight, iters):
    model.eval()
    losses, dices, cldices = [], [], []
    for i in range(len(images)):
        x, y = to_batch(images, masks, [i], None, False, device)
        logits = model(x)
        losses.append(objective(logits, y, cl_weight, iters).item())
        pred = (logits.sigmoid()[0, 0] >= 0.5).cpu().numpy()
        m = image_metrics(pred, masks[i])
        dices.append(m["dice"])
        cldices.append(m["cldice"])
    return float(np.mean(losses)), float(np.mean(dices)), float(np.mean(cldices))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="DeepCrack folder holding train_img, train_lab, ...")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cl-weight", type=float, default=0.0, help="0 = baseline; >0 adds soft-clDice")
    p.add_argument("--skel-iters", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--limit", type=int, default=0, help="debug only: use the first N train/val images")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    if (a.out / "run.json").exists():
        print(f"{a.out} already finished, skipping.")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    split = load_manifest(a.manifest)
    tr_rows, va_rows = split["train"], split["validation"]
    if a.limit:
        tr_rows, va_rows = tr_rows[:a.limit], va_rows[:a.limit]
    print(f"Loading {len(tr_rows)} train / {len(va_rows)} validation images into RAM ...", flush=True)
    tr_img, tr_msk = load_split(a.data, tr_rows)
    va_img, va_msk = load_split(a.data, va_rows)

    device = torch.device(a.device)
    model = build_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr_min)
    order_rng = np.random.default_rng(a.seed)
    flip_rng = random.Random(a.seed + 1)

    best = {"val_dice": -1.0}
    hist_path = a.out / "history.csv"
    start = time.time()
    with hist_path.open("w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "lr", "train_loss", "val_loss", "val_dice_050", "val_cldice_050", "seconds"])
        for epoch in range(1, a.epochs + 1):
            model.train()
            t0 = time.time()
            order = order_rng.permutation(len(tr_img))
            losses = []
            for s in range(0, len(order), a.batch):
                x, y = to_batch(tr_img, tr_msk, order[s:s + a.batch], flip_rng, True, device)
                opt.zero_grad(set_to_none=True)
                loss = objective(model(x), y, a.cl_weight, a.skel_iters)
                loss.backward()
                opt.step()
                losses.append(loss.item() * len(x))
            lr = opt.param_groups[0]["lr"]
            sched.step()
            vl, vd, vc = validate(model, va_img, va_msk, device, a.cl_weight, a.skel_iters)
            tl = sum(losses) / len(tr_img)
            log.writerow([epoch, f"{lr:.6g}", f"{tl:.5f}", f"{vl:.5f}", f"{vd:.5f}", f"{vc:.5f}", f"{time.time() - t0:.1f}"])
            fh.flush()
            flag = ""
            if vd > best["val_dice"]:
                best = {"epoch": epoch, "val_dice": vd, "val_cldice": vc}
                torch.save(model.state_dict(), a.out / "best_model.pt")
                flag = "  <- best"
            print(f"ep {epoch:3d}/{a.epochs}  loss {tl:.4f}  val Dice {vd:.4f}  clDice {vc:.4f}  "
                  f"{time.time() - t0:.1f}s{flag}", flush=True)
    torch.save(model.state_dict(), a.out / "last_model.pt")
    info = dict(vars(a), data=str(a.data), manifest=str(a.manifest), out=str(a.out),
                manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                best=best, minutes=round((time.time() - start) / 60, 2),
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                selection="best validation Dice at threshold 0.5, same for every arm")
    (a.out / "run.json").write_text(json.dumps(info, indent=2))
    print(f"Done in {info['minutes']} min. Best epoch {best['epoch']}: val Dice {best['val_dice']:.4f}")


if __name__ == "__main__":
    main()

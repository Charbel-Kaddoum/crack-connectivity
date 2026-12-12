"""Controlled GPU fine-tuning for the audited DeepCrack + CFD experiment.

RUN (this starts training after the automatic checks):
%run "C:/Users/Admin/Desktop/Applied ML/Project/Model Development/CFD_Train_Controlled_Extension.py"

Four conditions, in sequence:
  baseline_deepcrack_only / baseline_plus_cfd
  soft_cldice_deepcrack_only / soft_cldice_plus_cfd
Within each pair, both conditions start from the same original epoch-29 model.
Each receives 1,160 successful updates (20 rounds x 58), full batches of four,
Adam at 1e-4 with fresh optimizer state, and matching flip augmentation.
The mixed condition replaces 265/1,160 DeepCrack batches with CFD batches,
approximately the CFD share of the 298-image combined training pool.

Homogeneous batches preserve native resolution: DeepCrack 384x544 (HxW),
CFD 320x480. There is no resizing, random cropping, or padded loss region.
Images are cached in CPU RAM as uint8; only one model/batch trains on the GPU.
The loss is BCE + per-image soft Dice, plus 0.2 soft-clDice for its condition.
Soft skeletonization uses 10 iterations. Loss arithmetic is float32; the GPU
convolutions use automatic mixed precision and gradient scaling.

Selection: mean of the two dataset validation Dice means, threshold 0.70.
All conditions use the same rule. Round 0 is eligible, so fine-tuning does not
force replacing a better parent checkpoint. Both best and last weights stay
available. This objective can trade performance between datasets; both means
are reported separately. Neither test set is loaded, predicted, or scored.

Outputs: Dataset Extension/training/matched_extension_seed42_v1.
Rerun the same command after interruption to resume the last completed round.
The saved schedule, full optimizer/scaler state, and RNG states support resume.
Changed inputs/code/environment stop resume instead of silently mixing runs.
Completed runs are reused. Original checkpoints and dataset files are read-only.

Implementation sources:
  Original architecture: score_deepcrack_test.py, project artifact (2026-11-16).
  https://docs.pytorch.org/docs/2.9/notes/amp_examples.html
  https://docs.pytorch.org/docs/2.9/generated/torch.load.html
  https://docs.pytorch.org/docs/2.9/notes/randomness.html
  https://github.com/jocpae/clDice/blob/master/cldice_loss/pytorch/soft_skeleton.py
"""

from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict, Counter
import csv
import hashlib
import io
import json
import os
import platform
import random
import sys
import time
import zipfile

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


PROJECT_DIR = Path(r"C:\Users\Admin\Desktop\Applied ML\Project")
EXPERIMENT = "matched_extension_seed42_v1"
SEED, ROUNDS, STEPS_PER_ROUND, BATCH_SIZE = 42, 20, 58, 4
LEARNING_RATE, THRESHOLD, CL_WEIGHT, SKEL_ITERS = 1e-4, 0.70, 0.2, 10
CFD_SHA256 = "804d11dc104cdee46958e72c8dd9400cb9c0c3c255bf49ef9cd6f773d176392c"
DEEP_SHA256 = "65f57e0ef1b7a9dfcc42582031f2f9b51b057ec668b01d38a0b0420eb38f6574"
PARENT_RUNS = {
    "baseline": "baseline_20261116_113522_394469",
    "soft_cldice": "soft_cldice_20261116_114647_566803",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch(path, value):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def write_csv(path, rows):
    require(bool(rows), f"No rows for {path.name}")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def cpu_weights(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU())


class CompactUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = block(3, 16)
        self.enc2 = block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.center = block(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        center = self.center(self.pool(e2))
        d2 = self.dec2(torch.cat((self.up2(center), e2), dim=1))
        return self.out(self.dec1(torch.cat((self.up1(d2), e1), dim=1)))


def soft_erode(x):
    vertical = -F.max_pool2d(-x, (3, 1), stride=1, padding=(1, 0))
    horizontal = -F.max_pool2d(-x, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(vertical, horizontal)


def soft_skeleton(x, iterations=SKEL_ITERS):
    def opened(y):
        return F.max_pool2d(soft_erode(y), 3, stride=1, padding=1)
    skeleton = F.relu(x - opened(x))
    for _ in range(iterations):
        x = soft_erode(x)
        residual = F.relu(x - opened(x))
        skeleton = skeleton + F.relu(residual - skeleton * residual)
    return skeleton


def cldice_loss(probability, target):
    axes, eps = (1, 2, 3), 1e-6
    pred_skeleton = soft_skeleton(probability)
    with torch.no_grad():
        target_skeleton = soft_skeleton(target)
    precision = ((pred_skeleton * target).sum(axes) + eps) / (pred_skeleton.sum(axes) + eps)
    recall = ((target_skeleton * probability).sum(axes) + eps) / (target_skeleton.sum(axes) + eps)
    return (1 - 2 * precision * recall / (precision + recall + eps)).mean()


def objective(logits, target, kind):
    # Keep reductions and the topology approximation out of float16 arithmetic.
    logits, target = logits.float(), target.float()
    probability, eps = logits.sigmoid(), 1e-6
    axes = (1, 2, 3)
    dice = (2 * (probability * target).sum(axes) + eps) / (
        probability.sum(axes) + target.sum(axes) + eps)
    loss = F.binary_cross_entropy_with_logits(logits, target) + (1 - dice).mean()
    if kind == "soft_cldice":
        loss = loss + CL_WEIGHT * cldice_loss(probability, target)
    else:
        require(kind == "baseline", f"Unknown loss: {kind}")
    return loss


def check_loss():
    target = torch.zeros(1, 1, 31, 31)
    target[0, 0, 15, 3:28] = 1
    broken = target.clone()
    broken[0, 0, 15, 12:19] = 0
    perfect_loss = float(cldice_loss(target, target))
    broken_loss = float(cldice_loss(broken, target))
    require(perfect_loss < 1e-5 and abs(broken_loss - 0.16279) < 1e-4, "Loss diagnostic failed.")
    print(f"Loss diagnostic: perfect {perfect_loss:.4f} | broken {broken_loss:.4f}", flush=True)


def load_parent(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved.get("epoch") == 29, f"Unexpected parent epoch: {path}")
    require(saved.get("split_manifest") == "split_manifest_seed42_audited.json",
            f"Unexpected parent split: {path}")
    model = CompactUNet()
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return cpu_weights(model)


def verify_partition(manifest, expected):
    require({s: len(manifest[s]) for s in expected} == expected, "Split counts changed.")
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        require(not {r["image"] for r in manifest[a]} & {r["image"] for r in manifest[b]},
                "Image leakage in a manifest.")
        require(not {str(r["group"]) for r in manifest[a]} & {str(r["group"]) for r in manifest[b]},
                "Group leakage in a manifest.")


def load_samples(records, root, dataset, image_hashes):
    samples = []
    for record in records:
        image_path, mask_path = root / record["image"], root / record["mask"]
        require(image_path.is_file() and mask_path.is_file(), f"Missing pair: {image_path}")
        image_key = f"CFD/{record['id']}" if dataset == "CFD" else "DeepCrack/" + record["image"]
        require(sha256(image_path) == image_hashes[image_key], f"Image changed since audit: {image_key}")
        if dataset == "CFD":
            require(sha256(mask_path) == record["binary_mask_sha256"], f"Changed CFD mask: {mask_path}")
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            require(image.size == mask.size, f"Image/mask size mismatch: {image_path}")
            rgb = np.array(image.convert("RGB"), dtype=np.uint8)
            labels = np.array(mask.convert("L"), dtype=np.uint8)
        require(set(np.unique(labels).tolist()) <= {0, 255}, f"Nonbinary mask: {mask_path}")
        require(rgb.shape[0] % 4 == 0 and rgb.shape[1] % 4 == 0, "Native size not compatible with this U-Net.")
        samples.append({"dataset": dataset, "image": record["image"], "group": str(record["group"]),
                        "rgb": torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
                        "mask": torch.from_numpy((labels == 255).astype(np.uint8)[None]),
                        "image_sha256": sha256(image_path), "mask_sha256": sha256(mask_path)})
    return samples


def batch(samples, indices, device, flips=None):
    images, masks = [], []
    for position, index in enumerate(indices):
        x, y = samples[index]["rgb"], samples[index]["mask"]
        if flips is not None:
            horizontal, vertical = flips[position]
            dimensions = ([2] if horizontal else []) + ([1] if vertical else [])
            if dimensions:
                x, y = x.flip(dimensions), y.flip(dimensions)
        images.append(x)
        masks.append(y)
    return (torch.stack(images).to(device=device, dtype=torch.float32) / 255,
            torch.stack(masks).to(device=device, dtype=torch.float32))


def make_plan(deep_count=230, cfd_count=68):
    steps = ROUNDS * STEPS_PER_ROUND
    def stream(count, size, seed):
        rng = np.random.default_rng(seed)
        result = []
        while len(result) < size:
            result.extend(rng.permutation(count).tolist())
        return result[:size]
    deep_indices = stream(deep_count, steps * BATCH_SIZE, SEED)
    n_cfd_steps = round(steps * cfd_count / (deep_count + cfd_count))
    cfd_steps = set(np.random.default_rng(SEED + 1).choice(steps, n_cfd_steps, replace=False).tolist())
    cfd_indices = stream(cfd_count, n_cfd_steps * BATCH_SIZE, SEED + 2)
    flips = np.random.default_rng(SEED + 3).integers(0, 2, size=(steps, BATCH_SIZE, 2)).astype(bool)
    plan, cursor = [], 0
    for step in range(steps):
        dc = deep_indices[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
        mixed_domain = "CFD" if step in cfd_steps else "DeepCrack"
        mixed = cfd_indices[cursor:cursor + BATCH_SIZE] if step in cfd_steps else dc.copy()
        if step in cfd_steps:
            cursor += BATCH_SIZE
        plan.append({"step": step + 1, "round": step // STEPS_PER_ROUND + 1,
                     "control_indices": dc, "mixed_dataset": mixed_domain,
                     "mixed_indices": mixed, "flips": flips[step].tolist()})
    return plan


@torch.inference_mode()
def evaluate(model, validation, device):
    model.eval()
    rows = []
    for dataset, samples in validation.items():
        by_shape = defaultdict(list)
        for index, sample in enumerate(samples):
            by_shape[tuple(sample["rgb"].shape)].append(index)
        for indices in by_shape.values():
            for offset in range(0, len(indices), BATCH_SIZE):
                chosen = indices[offset:offset + BATCH_SIZE]
                x, y = batch(samples, chosen, device)
                # Use float32 inference, matching the original validation/test scorer.
                prediction, truth = model(x).sigmoid() >= THRESHOLD, y.bool()
                axes = (1, 2, 3)
                tp = (prediction & truth).sum(axes).double()
                npred, ntrue = prediction.sum(axes).double(), truth.sum(axes).double()
                def ratio(a, b):
                    return torch.where(b > 0, a / b.clamp_min(1), torch.zeros_like(a))
                values = torch.stack([ratio(2 * tp, npred + ntrue), ratio(tp, npred + ntrue - tp),
                                      ratio(tp, npred), ratio(tp, ntrue),
                                      npred / prediction[0].numel(), ntrue / truth[0].numel()], dim=1).cpu().tolist()
                for index, scores in zip(chosen, values):
                    sample = samples[index]
                    rows.append({"dataset": dataset, "image": sample["image"], "group": sample["group"],
                                 **dict(zip(("dice", "iou", "precision", "recall", "predicted_fraction", "target_fraction"), scores))})
    means = {dataset: float(np.mean([r["dice"] for r in rows if r["dataset"] == dataset]))
             for dataset in validation}
    return {"deepcrack_dice": means["DeepCrack"], "cfd_dice": means["CFD"],
            "balanced_dice": (means["DeepCrack"] + means["CFD"]) / 2}, rows


def update(model, optimizer, scaler, x, y, kind, device):
    model.train()
    for retry in range(10):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        loss = objective(logits, y, kind)
        require(bool(torch.isfinite(loss)), "Nonfinite loss; training stopped without advancing the schedule.")
        scaler.scale(loss).backward()
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # A reduced scale signals an overflow and skipped optimizer step.
        if scaler.get_scale() >= old_scale:
            return float(loss.detach()), retry
    raise RuntimeError("Repeated gradient overflow. Send the error; the last completed round is saved.")


def train_condition(kind, arm, parent, training, validation, plan, config, output, device):
    name = f"{kind}_{arm}"
    directory = output / name
    directory.mkdir(exist_ok=True)
    last_path = directory / "last.pt"
    model = CompactUNet().to(device)
    model.load_state_dict(parent)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if last_path.is_file():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        require(state["fingerprint"] == config["fingerprint"] and state["condition"] == name,
                "Saved training state does not match this experiment.")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        history = state["history"]
        best, best_state, start = state["best"], state["best_model_state_dict"], state["round"]
        print(f"\n{name}: resume after round {start}/{ROUNDS}", flush=True)
    else:
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(SEED)
        initial, _ = evaluate(model, validation, device)
        best = {"round": 0, **initial}
        best_state, history, start = cpu_weights(model), [], 0
        print(f"\n{name}: starting from original epoch 29", flush=True)
    for round_no in range(start + 1, ROUNDS + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        started, losses, retries = time.perf_counter(), [], 0
        for spec in plan[(round_no - 1) * STEPS_PER_ROUND:round_no * STEPS_PER_ROUND]:
            if arm == "deepcrack_only":
                dataset, indices = "DeepCrack", spec["control_indices"]
            else:
                dataset, indices = spec["mixed_dataset"], spec["mixed_indices"]
            x, y = batch(training[dataset], indices, device, spec["flips"])
            value, repeated = update(model, optimizer, scaler, x, y, kind, device)
            losses.append(value); retries += repeated
        metrics, _ = evaluate(model, validation, device)
        improved = metrics["balanced_dice"] > best["balanced_dice"]
        if improved:
            best, best_state = {"round": round_no, **metrics}, cpu_weights(model)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        history.append({"round": round_no, "updates": round_no * STEPS_PER_ROUND,
                        "train_loss": float(np.mean(losses)), **metrics, "seconds": elapsed,
                        "overflow_retries": retries, "selected_best": improved})
        state = {"condition": name, "fingerprint": config["fingerprint"], "round": round_no,
                 "model_state_dict": cpu_weights(model), "optimizer_state_dict": optimizer.state_dict(),
                 "scaler_state_dict": scaler.state_dict(), "best": best, "best_model_state_dict": best_state,
                 "history": history, "torch_rng_state": torch.get_rng_state(),
                 "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        atomic_torch(last_path, state)
        write_csv(directory / "history.csv", history)
        marker = " * best" if improved else ""
        print(f"Round {round_no:02d}/{ROUNDS} | loss {history[-1]['train_loss']:.4f} | "
              f"DC val {metrics['deepcrack_dice']:.4f} | CFD val {metrics['cfd_dice']:.4f} | "
              f"balanced {metrics['balanced_dice']:.4f} | {elapsed:.1f} s{marker}", flush=True)
        if round_no == start + 1:
            print(f"Approximate time remaining for this condition: {elapsed * (ROUNDS - round_no) / 60:.1f} min", flush=True)
    model.load_state_dict(best_state)
    metrics, rows = evaluate(model, validation, device)
    require(abs(metrics["balanced_dice"] - best["balanced_dice"]) < 1e-5,
            "Reloaded best checkpoint did not reproduce its validation score.")
    atomic_torch(directory / "best_model.pt", {
        "model_state_dict": best_state, "condition": name, "loss": kind,
        "parent_epoch": 29, "best_round": best["round"], "training_updates_completed": len(plan),
        "selected_updates": best["round"] * STEPS_PER_ROUND, "threshold": THRESHOLD,
        "validation": metrics, "fingerprint": config["fingerprint"],
        "cldice_weight": CL_WEIGHT if kind == "soft_cldice" else 0.0,
        "skeleton_iterations": SKEL_ITERS, "config": config})
    write_csv(directory / "validation_per_image.csv", rows)
    write_csv(directory / "history.csv", history)
    summary = {"condition": name, "loss": kind, "training": arm, "selected_round": best["round"],
               "updates_completed": len(plan), **metrics,
               "training_validation_seconds": sum(r["seconds"] for r in history),
               "best_checkpoint": str(directory / "best_model.pt"),
               "best_checkpoint_sha256": sha256(directory / "best_model.pt")}
    atomic_json(directory / "summary.json", summary)
    print(f"Selected round {best['round']} | balanced validation Dice {metrics['balanced_dice']:.4f}", flush=True)
    del model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main(project_dir=PROJECT_DIR):
    require(torch.cuda.is_available(), "CUDA is unavailable in this notebook. Training has not started.")
    device = torch.device("cuda:0")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    project_dir = Path(project_dir)
    work = project_dir / "Dataset Extension"
    output = work / "training" / EXPERIMENT
    cfd_path = work / "splits" / "cfd_scene_groups_seed42_v1" / "split_manifest_cfd_seed42_audited.json"
    deep_path = project_dir / "Model Development" / "split_manifest_seed42_audited.json"
    deep_root = project_dir / "Data Collection and Preprocessing" / "DeepCrack-master" / "dataset" / "DeepCrack"
    require(sha256(cfd_path) == CFD_SHA256 and sha256(deep_path) == DEEP_SHA256,
            "A frozen split differs from the reviewed files. Send the error before training.")
    cfd = json.loads(cfd_path.read_text(encoding="utf-8"))
    deep = json.loads(deep_path.read_text(encoding="utf-8"))
    verify_partition(cfd, {"train": 68, "validation": 26, "test": 23, "excluded": 1})
    verify_partition(deep, {"train": 230, "validation": 50, "test": 237, "excluded": 20})
    audit_path = cfd_path.parent / "audit_evidence" / "image_inventory.csv"
    require(sha256(audit_path) == cfd["source_audit_sha256"]["image_inventory.csv"], "Audit inventory differs.")
    image_hashes = {r["id"]: r["sha256"] for r in csv.DictReader(io.StringIO(audit_path.read_text(encoding="utf-8-sig")))}
    parents, parent_paths = {}, {}
    for kind, run in PARENT_RUNS.items():
        path = project_dir / "Model Development" / "runs" / run / "best_model.pt"
        require(path.is_file(), f"Parent checkpoint missing: {path}")
        parents[kind], parent_paths[kind] = load_parent(path), path
    print("GPU:", torch.cuda.get_device_name(device), flush=True)
    print(f"PyTorch {torch.__version__} | CUDA build {torch.version.cuda}", flush=True)
    print("Caching training and validation pairs at native resolution...", flush=True)
    training, validation = {}, {}
    for dataset, manifest, root in (("DeepCrack", deep, deep_root), ("CFD", cfd, work)):
        training[dataset] = load_samples(manifest["train"], root, dataset, image_hashes)
        validation[dataset] = load_samples(manifest["validation"], root, dataset, image_hashes)
        sizes = {tuple(s["rgb"].shape[1:]) for s in training[dataset]}
        require(len(sizes) == 1, f"Unexpected mixed training sizes in {dataset}; send this error.")
        print(f"{dataset}: train {len(training[dataset])} | validation {len(validation[dataset])} | train HxW {sorted(sizes)}", flush=True)
    check_loss()
    plan = make_plan()
    require(len(plan) == 1160 and sum(p["mixed_dataset"] == "CFD" for p in plan) == 265,
            "The fixed training schedule changed.")
    sample_hashes = {s["dataset"] + "/" + s["image"]: {"image": s["image_sha256"], "mask": s["mask_sha256"]}
                     for pools in (training, validation) for samples in pools.values() for s in samples}
    config = {
        "experiment": EXPERIMENT, "seed": SEED, "rounds": ROUNDS, "steps_per_round": STEPS_PER_ROUND,
        "successful_updates_per_condition": len(plan), "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "optimizer": "Adam; betas=(0.9,0.999), eps=1e-8, weight_decay=0; reset for each condition",
        "mixed_CFD_steps": 265, "mixed_DeepCrack_steps": 895, "control_DeepCrack_steps": 1160,
        "training_sample_exposures_per_condition": 4640, "mixed_CFD_sample_exposures": 1060,
        "selection": "highest (DeepCrack validation mean Dice + CFD validation mean Dice)/2; earliest wins ties; parent round 0 eligible",
        "threshold": THRESHOLD, "cldice_weight": CL_WEIGHT, "skeleton_iterations": SKEL_ITERS,
        "loss_aggregation": "BCE mean over all pixels plus soft Dice mean over images; add 0.2 soft-clDice mean over images for topology condition",
        "augmentation": "independent H/V flips with probability 0.5; shared image/mask transforms and matched schedules",
        "resizing": "none; homogeneous native-resolution batches", "precision": "CUDA float16 autocast convolutions; float32 loss and validation",
        "DeepCrack_manifest_sha256": DEEP_SHA256, "CFD_manifest_sha256": CFD_SHA256,
        "parent_checkpoints": {k: {"path": str(p), "sha256": sha256(p)} for k, p in parent_paths.items()},
        "sample_fingerprint": canonical_hash(sample_hashes), "schedule_fingerprint": canonical_hash(plan),
        "script_sha256": sha256(Path(__file__)), "python": platform.python_version(), "numpy": str(np.__version__),
        "torch": str(torch.__version__), "cuda_build": str(torch.version.cuda), "cudnn": torch.backends.cudnn.version(),
        "GPU": torch.cuda.get_device_name(device), "GPU_memory_GiB": torch.cuda.get_device_properties(device).total_memory / 1024**3,
        "test_images_loaded": 0, "test_predictions_made": 0,
        "limits": "Single matched seed; 23 CFD test images/21 audit groups; site independence unknown. DeepCrack test already seen. Equal update/image counts do not imply equal pixel count or runtime.",
    }
    config["fingerprint"] = canonical_hash(config)
    if (output / "config.json").is_file():
        existing = json.loads((output / "config.json").read_text())
        require(existing == config, "Saved experiment uses different code, data, checkpoints, or environment. It was not overwritten.")
    else:
        require(not output.exists() or not any(output.iterdir()), "Unexpected nonempty output folder; no files overwritten.")
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "config.json", config)
        atomic_json(output / "schedule.json", plan)
        atomic_json(output / "input_hashes.json", sample_hashes)
        (output / "source_script.py").write_bytes(Path(__file__).read_bytes())
        (output / "cfd_manifest_snapshot.json").write_bytes(cfd_path.read_bytes())
        (output / "deepcrack_manifest_snapshot.json").write_bytes(deep_path.read_bytes())
    require(canonical_hash(json.loads((output / "schedule.json").read_text())) == config["schedule_fingerprint"],
            "Saved sampling schedule changed.")
    print("Saving experiment to:", output, flush=True)
    references = []
    for kind, parent in parents.items():
        model = CompactUNet().to(device)
        model.load_state_dict(parent)
        metrics, rows = evaluate(model, validation, device)
        expected = {"baseline": 0.7912, "soft_cldice": 0.7867}[kind]
        require(abs(metrics["deepcrack_dice"] - expected) < 0.002,
                f"{kind}: original validation Dice {metrics['deepcrack_dice']:.4f} does not reproduce {expected:.4f}. No fine-tuning started.")
        references.append({"condition": kind + "_original", "loss": kind, "training": "original_checkpoint",
                           "selected_round": 0, "updates_completed": 0, **metrics,
                           "training_validation_seconds": 0.0, "best_checkpoint": str(parent_paths[kind]),
                           "best_checkpoint_sha256": sha256(parent_paths[kind])})
        write_csv(output / (kind + "_original_validation_per_image.csv"), rows)
        print(f"Original {kind}: DC val {metrics['deepcrack_dice']:.4f} | CFD val {metrics['cfd_dice']:.4f}", flush=True)
        # Confirm both native-size batches backpropagate without updating weights.
        for dataset in ("DeepCrack", "CFD"):
            model.zero_grad(set_to_none=True)
            x, y = batch(training[dataset], list(range(BATCH_SIZE)), device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
            loss = objective(logits, y, kind)
            loss.backward()
            require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                    f"Gradient check failed for {kind}/{dataset}.")
        del model
        torch.cuda.empty_cache()
    write_csv(output / "original_validation_summary.csv", references)
    print("GPU checks passed. Starting four matched fine-tuning runs; test sets remain reserved.", flush=True)
    summaries = references.copy()
    for kind in ("baseline", "soft_cldice"):
        for arm in ("deepcrack_only", "plus_cfd"):
            summaries.append(train_condition(kind, arm, parents[kind], training, validation, plan, config, output, device))
            write_csv(output / "validation_summary.csv", summaries)
    for kind, path in parent_paths.items():
        require(sha256(path) == config["parent_checkpoints"][kind]["sha256"], "An original checkpoint changed.")
    require(sha256(cfd_path) == CFD_SHA256 and sha256(deep_path) == DEEP_SHA256, "A source manifest changed.")
    atomic_json(output / "status.json", {"complete": True, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                                        "fingerprint": config["fingerprint"], "test_predictions_made": 0})
    bundle = work / f"{EXPERIMENT}_validation_results.zip"
    temporary = bundle.with_name(bundle.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".csv", ".py"}:
                z.write(path, path.relative_to(output).as_posix())
    os.replace(temporary, bundle)
    print("\nALL FOUR TRAINING RUNS COMPLETE", flush=True)
    print("Condition                             | DC val | CFD val | balanced | best round")
    for row in summaries:
        print(f"{row['condition']:37s} | {row['deepcrack_dice']:.4f} | {row['cfd_dice']:.4f} | "
              f"{row['balanced_dice']:.4f}   | {row['selected_round']}")
    print("SEND THIS ZIP:", bundle)
    print("The ZIP contains validation results and settings. Checkpoints remain in the experiment folder.")
    return output


if __name__ == "__main__":
    main()

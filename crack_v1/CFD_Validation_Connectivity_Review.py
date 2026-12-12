"""Evaluate the frozen CFD-extension checkpoints on VALIDATION images only.

Run in the same Anaconda notebook:
%run "C:/Users/Admin/Desktop/Applied ML/Project/Model Development/CFD_Validation_Connectivity_Review.py"

No training, threshold search, or test-image loading occurs. Native image sizes,
threshold 0.70, float32 inference and the original 3x3 elliptical closing are
retained. Six checkpoints plus closing on the three baseline checkpoints give
nine configurations. Saved pixel metrics must reproduce before this completes.

The report distinguishes pixel overlap, hard-skeleton clDice, missed reference
components and fragmented reference components. Incorrect added pixels are NOT
automatically false bridges. Site-based false-bridge scoring is a later step.

The eight figures deliberately illustrate gains, losses, difficult images and
method disagreements. Their selection rules are saved; they are not a random
or representative sample. All validation images contribute to the CSV means.

Definitions match the original project scorer, score_deepcrack_test.py.
Documentation:
https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.skeletonize
https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html
https://docs.pytorch.org/docs/2.9/generated/torch.load.html
"""

from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import platform
import shutil
import time
import zipfile

try:
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    import cv2
    import scipy
    from scipy import ndimage
    import skimage
    from skimage.morphology import skeletonize
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
except ModuleNotFoundError as exc:
    packages = {"cv2": "opencv-python", "skimage": "scikit-image", "PIL": "pillow"}
    missing = (exc.name or "").split(".")[0]
    package = packages.get(missing, missing)
    raise RuntimeError(
        f"Missing {missing}. In a separate notebook cell run: %pip install {package}\n"
        "Then restart the notebook kernel and run this script again."
    ) from exc


PROJECT_DIR = Path(r"C:\Users\Admin\Desktop\Applied ML\Project")
EXPERIMENT = "matched_extension_seed42_v1"
EXPECTED_FINGERPRINT = "91d82f8f9dc05449feb5084d9b0bb93cbcc9446605a37266c1de009a66840af1"
THRESHOLD, BATCH_SIZE = 0.70, 4
EIGHT = np.ones((3, 3), dtype=bool)
PARENTS = {
    "baseline_original": "baseline_20261116_113522_394469",
    "soft_cldice_original": "soft_cldice_20261116_114647_566803",
}
CONDITIONS = (
    "baseline_original", "soft_cldice_original",
    "baseline_deepcrack_only", "baseline_plus_cfd",
    "soft_cldice_deepcrack_only", "soft_cldice_plus_cfd",
)
METRICS = ("dice", "iou", "precision", "recall", "cl_precision", "cl_recall", "cldice")
PIXEL_METRICS = ("dice", "iou", "precision", "recall", "predicted_fraction", "target_fraction")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    require(bool(rows), f"No results for {path}")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.ReLU())


class CompactUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2 = block(3, 16), block(16, 32)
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


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def image_metrics(pred, ref, ref_skeleton=None, ref_labels=None, nref=None):
    pred, ref = np.asarray(pred, dtype=bool), np.asarray(ref, dtype=bool)
    require(pred.ndim == 2 and pred.shape == ref.shape, "Mask shape mismatch.")
    if ref_skeleton is None:
        ref_skeleton = skeletonize(ref)
    if ref_labels is None:
        ref_labels, nref = ndimage.label(ref, EIGHT)
    pred_skeleton = skeletonize(pred)
    tp = int(np.count_nonzero(pred & ref))
    npred, ntrue = int(pred.sum()), int(ref.sum())
    cp = ratio(np.count_nonzero(pred_skeleton & ref), pred_skeleton.sum())
    cr = ratio(np.count_nonzero(ref_skeleton & pred), ref_skeleton.sum())
    pred_labels, nparts = ndimage.label(pred, EIGHT)
    both = (ref_labels > 0) & (pred_labels > 0)
    codes = ref_labels[both].astype(np.int64) * (nparts + 1) + pred_labels[both]
    touched = np.unique(codes) // (nparts + 1)
    hits = np.bincount(touched, minlength=nref + 1)[1:]
    return {
        "dice": ratio(2 * tp, npred + ntrue), "iou": ratio(tp, npred + ntrue - tp),
        "precision": ratio(tp, npred), "recall": ratio(tp, ntrue),
        "cl_precision": cp, "cl_recall": cr, "cldice": ratio(2 * cp * cr, cp + cr),
        "predicted_fraction": ratio(npred, pred.size), "target_fraction": ratio(ntrue, ref.size),
        "reference_components": int(nref), "predicted_components": int(nparts),
        "missed_components": int((hits == 0).sum()),
        "fragmented_components": int((hits >= 2).sum()),
    }


def close_prediction(pred):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(pred.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)


def load_validation(project, experiment, config):
    work = project / "Dataset Extension"
    roots = {
        "DeepCrack": project / "Data Collection and Preprocessing" / "DeepCrack-master" / "dataset" / "DeepCrack",
        "CFD": work,
    }
    paths = {
        "DeepCrack": project / "Model Development" / "split_manifest_seed42_audited.json",
        "CFD": work / "splits" / "cfd_scene_groups_seed42_v1" / "split_manifest_cfd_seed42_audited.json",
    }
    hashes = read_json(experiment / "input_hashes.json")
    require(canonical_hash(hashes) == config["sample_fingerprint"], "Training input hashes changed.")
    samples = []
    for dataset in ("DeepCrack", "CFD"):
        require(sha256(paths[dataset]) == config[f"{dataset}_manifest_sha256"], f"{dataset} split changed.")
        manifest = read_json(paths[dataset])
        records = manifest["validation"]
        require(len(records) == (50 if dataset == "DeepCrack" else 26), "Validation count changed.")
        for other in ("train", "test"):
            require(not {r["image"] for r in records} & {r["image"] for r in manifest[other]}, "Split image overlap.")
            require(not {str(r["group"]) for r in records} & {str(r["group"]) for r in manifest[other]}, "Split group overlap.")
        # Read validation image/mask files only. Train/test records above are metadata.
        for record in records:
            image_path, mask_path = roots[dataset] / record["image"], roots[dataset] / record["mask"]
            saved_hashes = hashes[dataset + "/" + record["image"]]
            require(sha256(image_path) == saved_hashes["image"], f"Changed image: {image_path}")
            require(sha256(mask_path) == saved_hashes["mask"], f"Changed mask: {mask_path}")
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                rgb = np.array(image.convert("RGB"), dtype=np.uint8)
                labels = np.array(mask.convert("L"), dtype=np.uint8)
            require(rgb.shape[:2] == labels.shape and set(np.unique(labels)) <= {0, 255}, "Invalid image/mask pair.")
            require(all(s % 4 == 0 for s in labels.shape), "Image dimensions must be divisible by four.")
            ref = labels == 255
            ref_labels, nref = ndimage.label(ref, EIGHT)
            samples.append({"dataset": dataset, "image": record["image"], "group": str(record["group"]),
                            "rgb": rgb, "ref": ref, "ref_skeleton": skeletonize(ref),
                            "ref_labels": ref_labels, "nref": int(nref), **saved_hashes_dict(saved_hashes)})
    require(len({(s["dataset"], s["image"]) for s in samples}) == 76, "Repeated validation entry.")
    return samples


def saved_hashes_dict(hashes):
    return {"image_sha256": hashes["image"], "mask_sha256": hashes["mask"]}


def checkpoint_path(project, experiment, condition):
    if condition in PARENTS:
        return project / "Model Development" / "runs" / PARENTS[condition] / "best_model.pt"
    return experiment / condition / "best_model.pt"


def load_network(path, summary, fingerprint, device):
    require(sha256(path) == summary["best_checkpoint_sha256"], f"Checkpoint changed: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if summary["condition"] in PARENTS:
        require(saved.get("epoch") == 29, "Original checkpoint is not epoch 29.")
        require(saved.get("split_manifest") == "split_manifest_seed42_audited.json", "Parent split changed.")
    else:
        require(saved.get("fingerprint") == fingerprint, "Extension checkpoint belongs to a different experiment.")
        require(saved.get("condition") == summary["condition"], "Checkpoint condition mismatch.")
        require(saved.get("best_round") == int(summary["selected_round"]), "Selected round changed.")
        require(saved.get("threshold") == THRESHOLD, "Checkpoint threshold changed.")
    model = CompactUNet()
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, samples, device):
    by_shape = defaultdict(list)
    for i, sample in enumerate(samples):
        by_shape[(sample["dataset"], sample["rgb"].shape)].append(i)
    predictions = [None] * len(samples)
    for indices in by_shape.values():
        for offset in range(0, len(indices), BATCH_SIZE):
            chosen = indices[offset:offset + BATCH_SIZE]
            array = np.stack([samples[i]["rgb"].transpose(2, 0, 1) for i in chosen])
            x = torch.from_numpy(np.ascontiguousarray(array)).to(device=device, dtype=torch.float32) / 255
            masks = (model(x).sigmoid()[:, 0] >= THRESHOLD).cpu().numpy()
            for i, mask in zip(chosen, masks):
                predictions[i] = np.ascontiguousarray(mask)
    return predictions


def score_predictions(method, predictions, samples, original=None):
    rows = []
    for i, (sample, pred) in enumerate(zip(samples, predictions)):
        ref = sample["ref"]
        added = pred & ~original[i] if original is not None else np.zeros_like(pred)
        removed = original[i] & ~pred if original is not None else np.zeros_like(pred)
        rows.append({"index": i, "dataset": sample["dataset"], "image": sample["image"],
                     "group": sample["group"], "method": method,
                     **image_metrics(pred, ref, sample["ref_skeleton"], sample["ref_labels"], sample["nref"]),
                     "closing_added_correct_pixels": int((added & ref).sum()),
                     "closing_added_incorrect_pixels": int((added & ~ref).sum()),
                     "closing_removed_pixels": int(removed.sum())})
    return rows


def reproduction_check(rows, previous_path, training_summary):
    previous = read_csv(previous_path)
    saved = {(r["dataset"], r["image"]): r for r in previous}
    require(len(saved) == len(previous) == len(rows), "Saved validation rows are missing or duplicated.")
    require(set(saved) == {(r["dataset"], r["image"]) for r in rows}, "Validation image membership changed.")
    error = max(abs(float(r[m]) - float(saved[(r["dataset"], r["image"])][m]))
                for r in rows for m in PIXEL_METRICS)
    mean_error = max(abs(float(np.mean([r["dice"] for r in rows if r["dataset"] == ds])) -
                         float(training_summary[key])) for ds, key in
                     (("DeepCrack", "deepcrack_dice"), ("CFD", "cfd_dice")))
    return {"condition": rows[0]["method"], "images_checked": len(rows),
            "max_absolute_pixel_metric_error": error, "max_absolute_mean_dice_error": mean_error,
            "tolerance": 1e-6, "passed": error <= 1e-6 and mean_error <= 1e-6}


def summarise(rows):
    groups, datasets = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["method"], row["group"])].append(row)
        datasets[(row["dataset"], row["method"])].append(row)
    group_rows = [{"dataset": ds, "method": method, "group": group, "images": len(values),
                   **{m: float(np.mean([r[m] for r in values])) for m in METRICS}}
                  for (ds, method, group), values in groups.items()]
    summary = []
    counts = ("reference_components", "predicted_components", "missed_components", "fragmented_components",
              "closing_added_correct_pixels", "closing_added_incorrect_pixels", "closing_removed_pixels")
    for (dataset, method), values in datasets.items():
        group_values = [g for g in group_rows if g["dataset"] == dataset and g["method"] == method]
        totals = {key + "_total": sum(r[key] for r in values) for key in counts}
        summary.append({"dataset": dataset, "method": method, "images": len(values), "groups": len(group_values),
                        **{m: float(np.mean([r[m] for r in values])) for m in METRICS}, **totals,
                        "missed_reference_component_fraction": ratio(totals["missed_components_total"], totals["reference_components_total"]),
                        "fragmented_reference_component_fraction": ratio(totals["fragmented_components_total"], totals["reference_components_total"]),
                        "equal_group_mean_dice": float(np.mean([r["dice"] for r in group_values])),
                        "equal_group_mean_cldice": float(np.mean([r["cldice"] for r in group_values]))})
    return summary, group_rows


def paired_comparisons(rows):
    lookup = {(r["method"], r["dataset"], r["image"]): r for r in rows}
    comparisons = [("baseline_plus_cfd", "baseline_original"),
                   ("baseline_plus_cfd", "baseline_deepcrack_only"),
                   ("soft_cldice_plus_cfd", "soft_cldice_original"),
                   ("soft_cldice_plus_cfd", "soft_cldice_deepcrack_only"),
                   ("soft_cldice_plus_cfd", "baseline_plus_cfd"),
                   ("baseline_plus_cfd_closing3", "baseline_plus_cfd")]
    result = []
    for new, old in comparisons:
        for ds in ("DeepCrack", "CFD"):
            selected = [r for r in rows if r["method"] == new and r["dataset"] == ds]
            delta = {m: [r[m] - lookup[(old, ds, r["image"])][m] for r in selected] for m in METRICS}
            result.append({"dataset": ds, "new_method": new, "reference_method": old, "images": len(selected),
                           **{"delta_" + m: float(np.mean(v)) for m, v in delta.items()},
                           "images_dice_improved": sum(x > 1e-12 for x in delta["dice"]),
                           "images_dice_worsened": sum(x < -1e-12 for x in delta["dice"]),
                           "images_cldice_improved": sum(x > 1e-12 for x in delta["cldice"]),
                           "images_cldice_worsened": sum(x < -1e-12 for x in delta["cldice"])})
    return result


def select_examples(rows):
    lookup = {(r["method"], r["index"]): r for r in rows}
    result = []
    for dataset in ("CFD", "DeepCrack"):
        pool = [r for r in rows if r["method"] == "baseline_plus_cfd" and r["dataset"] == dataset]
        delta = lambda r: r["dice"] - lookup[("baseline_deepcrack_only", r["index"])]["dice"]
        disagreement = lambda r: abs(r["cldice"] - lookup[("soft_cldice_plus_cfd", r["index"])]["cldice"])
        if dataset == "CFD":
            median = float(np.median([delta(r) for r in pool]))
            rules = [("large Dice gain over matched control", delta, True),
                     ("near median Dice gain over matched control", lambda r: abs(delta(r) - median), False),
                     ("low mixed-baseline Dice", lambda r: r["dice"], False),
                     ("large baseline/soft-clDice connectivity disagreement", disagreement, True)]
        else:
            median = float(np.median([r["dice"] for r in pool]))
            rules = [("low Dice change versus matched control", delta, False),
                     ("high Dice change versus matched control", delta, True),
                     ("near median mixed-baseline Dice", lambda r: abs(r["dice"] - median), False),
                     ("large baseline/soft-clDice connectivity disagreement", disagreement, True)]
        used = set()
        for description, score, descending in rules:
            ranked = sorted(pool, key=lambda r: (-score(r) if descending else score(r), r["image"]))
            rank, chosen = next((i, r) for i, r in enumerate(ranked, 1) if r["group"] not in used)
            used.add(chosen["group"])
            result.append({"index": chosen["index"], "dataset": dataset, "image": chosen["image"],
                           "group": chosen["group"], "selection_rule": description,
                           "rule_value": float(score(chosen)), "rank_before_group_deduplication": rank,
                           "figure": f"{len(result) + 1:02d}_{dataset}_{Path(chosen['image']).stem}.png"})
    return result


def error_image(pred, ref):
    rgb = np.zeros((*ref.shape, 3), dtype=np.uint8)
    rgb[pred & ref] = (238, 238, 238)
    rgb[pred & ~ref] = (255, 80, 80)
    rgb[~pred & ref] = (0, 205, 255)
    return rgb


def render_examples(output, selected, samples, predictions, rows):
    lookup = {(r["method"], r["index"]): r for r in rows}
    for example in selected:
        i = example["index"]
        sample = samples[i]
        fig = Figure(figsize=(15, 8), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 3).ravel()
        axes[0].imshow(sample["rgb"])
        axes[0].set_title("Image", fontsize=12)
        axes[1].imshow(sample["ref"], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1].set_title("Reference mask", fontsize=12)
        methods = [("baseline_original", "Original baseline"),
                   ("baseline_plus_cfd", "Baseline + CFD"),
                   ("baseline_plus_cfd_closing3", "Baseline + CFD, closing 3x3"),
                   ("soft_cldice_plus_cfd", "Soft-clDice + CFD")]
        for ax, (method, title) in zip(axes[2:], methods):
            r = lookup[(method, i)]
            ax.imshow(error_image(predictions[method][i], sample["ref"]), interpolation="nearest")
            ax.set_title(f"{title}\nDice {r['dice']:.3f} | clDice {r['cldice']:.3f}", fontsize=12)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"VALIDATION: {example['dataset']}/{Path(example['image']).name}\n"
                     f"Selection: {example['selection_rule']}\n"
                     "Prediction panels: white = correct crack | red = false positive | cyan = missed crack",
                     fontsize=12)
        fig.savefig(output / "figures" / example["figure"], dpi=170)
        fig.clear()


def main(project_dir=PROJECT_DIR):
    start = time.perf_counter()
    require(torch.cuda.is_available(), "CUDA is unavailable. Use the notebook kernel from the completed training run.")
    device = torch.device("cuda:0")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    project = Path(project_dir)
    experiment = project / "Dataset Extension" / "training" / EXPERIMENT
    config, status = read_json(experiment / "config.json"), read_json(experiment / "status.json")
    require(config["fingerprint"] == EXPECTED_FINGERPRINT == status["fingerprint"], "This is not the reviewed training experiment.")
    require(status["complete"] and status["test_predictions_made"] == 0, "Training status differs from the uploaded results.")
    require(config["threshold"] == THRESHOLD and config["batch_size"] == BATCH_SIZE, "Inference settings changed.")
    summaries = read_csv(experiment / "validation_summary.csv")
    require(len(summaries) == 6 and {r["condition"] for r in summaries} == set(CONDITIONS), "Expected six validation summaries.")
    summaries = {r["condition"]: r for r in summaries}
    for name in CONDITIONS:
        if name not in PARENTS:
            require(int(summaries[name]["updates_completed"]) == 1160, f"Incomplete training: {name}")
    print("GPU:", torch.cuda.get_device_name(device), flush=True)
    print("Validation only: 50 DeepCrack + 26 CFD images. No training or test predictions.", flush=True)
    samples = load_validation(project, experiment, config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = project / "Dataset Extension" / "evaluation" / ("validation_connectivity_" + stamp)
    (output / "figures").mkdir(parents=True)
    (output / "predictions").mkdir()
    write_csv(output / "validation_image_index.csv", [
        {"index": i, "array_key": f"p{i:03d}", "dataset": s["dataset"], "image": s["image"], "group": s["group"],
         "height": s["ref"].shape[0], "width": s["ref"].shape[1],
         "image_sha256": s["image_sha256"], "mask_sha256": s["mask_sha256"]}
        for i, s in enumerate(samples)])
    rows, checks, predictions = [], [], {}
    for name in CONDITIONS:
        model = load_network(checkpoint_path(project, experiment, name), summaries[name], config["fingerprint"], device)
        pred = predict(model, samples, device)
        del model
        torch.cuda.empty_cache()
        scored = score_predictions(name, pred, samples)
        old_csv = experiment / (name + "_validation_per_image.csv") if name in PARENTS else experiment / name / "validation_per_image.csv"
        check = reproduction_check(scored, old_csv, summaries[name])
        checks.append(check)
        write_csv(output / "reproduction_checks.csv", checks)
        require(check["passed"], f"Validation scores did not reproduce for {name}. Send {output / 'reproduction_checks.csv'} before continuing.")
        rows.extend(scored)
        predictions[name] = pred
        if name.startswith("baseline_"):
            closed = [close_prediction(p) for p in pred]
            predictions[name + "_closing3"] = closed
            rows.extend(score_predictions(name + "_closing3", closed, samples, original=pred))
        print(f"{name}: pixel scores reproduced; connectivity measured.", flush=True)
    summary, groups = summarise(rows)
    write_csv(output / "validation_per_image.csv", rows)
    write_csv(output / "validation_summary.csv", summary)
    write_csv(output / "validation_per_group.csv", groups)
    write_csv(output / "paired_comparisons.csv", paired_comparisons(rows))
    for name, masks in predictions.items():
        np.savez_compressed(output / "predictions" / (name + ".npz"), **{f"p{i:03d}": p for i, p in enumerate(masks)})
    selected = select_examples(rows)
    write_csv(output / "qualitative_selection.csv", selected)
    render_examples(output, selected, samples, predictions, rows)
    policy = {
        "scope": "validation only", "training_experiment_fingerprint": config["fingerprint"],
        "threshold": THRESHOLD, "closing": "OpenCV MORPH_CLOSE; 3x3 MORPH_ELLIPSE; default border handling",
        "inference": "float32; native size; batch size 4; no augmentation",
        "primary_averaging": "arithmetic mean of per-image metrics, separately for each dataset",
        "secondary_averaging": "equal-weight mean of within-group image means; audit groups do not establish independent sites",
        "cldice": "harmonic mean of each image's skeleton precision and recall; then arithmetic mean over images",
        "skeletonization": "skimage.morphology.skeletonize default 2D Zhang method",
        "undefined_ratios": "zero, matching the original project scorer; not all-empty = 1",
        "components": "8-connected; missed reference component overlaps no predicted component; fragmented overlaps at least two",
        "component_limit": "descriptive diagnostic; a single overlapping component does not guarantee complete local continuity",
        "false_bridges": "not scored here; red pixels and closing additions are pixel errors, not a false-bridge count",
        "figures": "eight deliberately selected validation examples, distinct groups within each dataset; see qualitative_selection.csv",
        "model_selection": "unchanged; uses saved selected checkpoints, including baseline control round 0",
        "test_images_loaded": 0, "test_predictions_made": 0, "training_updates": 0,
        "single_seed": True, "python": platform.python_version(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "GPU": torch.cuda.get_device_name(device), "numpy": np.__version__,
        "scipy": scipy.__version__, "skimage": skimage.__version__, "opencv": cv2.__version__,
        "matplotlib": matplotlib.__version__, "checkpoints": list(summaries.values()),
        "elapsed_seconds": time.perf_counter() - start, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "evaluation_policy.json", policy)
    shutil.copy2(experiment / "config.json", output / "training_config.json")
    shutil.copy2(experiment / "validation_summary.csv", output / "training_selection_summary.csv")
    shutil.copy2(Path(__file__), output / "source_script.py")
    (output / "README.txt").write_text(
        "Validation connectivity review. No training or test inference.\n"
        "validation_summary.csv: primary per-image means and component totals.\n"
        "validation_per_group.csv: descriptive group-level averages, not proof of source independence.\n"
        "paired_comparisons.csv: new method minus reference method, on the same images.\n"
        "predictions/*.npz: boolean native-size masks; pNNN keys map to validation_image_index.csv.\n"
        "figures/: targeted examples, not representative sampling; rationale in qualitative_selection.csv.\n"
        "Red prediction pixels are false positives; cyan pixels are false negatives.\n"
        "False bridges require local reference-anchored scoring and are not measured in this bundle.\n"
        "Do not choose new thresholds or checkpoints from either test set.\n", encoding="utf-8")
    archive = output.with_name(output.name + "_results.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(output).as_posix())
    print("\nVALIDATION CONNECTIVITY REVIEW COMPLETE")
    for dataset in ("DeepCrack", "CFD"):
        print(f"\n{dataset}: per-image means; threshold {THRESHOLD:.2f}")
        print("Method                                   | Dice   | clDice | CL prec | CL rec | missed | fragmented")
        for r in summary:
            if r["dataset"] == dataset:
                print(f"{r['method']:40s} | {r['dice']:.4f} | {r['cldice']:.4f} | {r['cl_precision']:.4f}  | "
                      f"{r['cl_recall']:.4f} | {r['missed_components_total']:6d} | {r['fragmented_components_total']:6d}")
    print("\nEight validation figures saved. Test predictions made: 0.")
    print("SEND THIS ZIP:", archive)
    return output


if __name__ == "__main__":
    main()

"""Final test for the COEN 6314 DeepCrack and CrackForest (CFD) experiment.

In the same notebook, run the downloaded file with %run. It finds both datasets
and the six selected checkpoints in the existing Windows project. It uses the
RTX 4060 when available. Only inference uses the GPU. Metrics and figures use
the CPU. The result is Dataset Extension/evaluation/final_test_seed42_v1_results.zip.

The threshold, 3x3 closing kernel, weights, splits and reference sites below
were fixed before running the extension models on the test images. 23 CFD
images are the new holdout. The 237 DeepCrack images are a historical benchmark.
Each image receives equal weight within its dataset. The output includes all
site outcomes, including missed endpoints, and uncertainty by audit group.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import time
import uuid

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize
import torch
from torch import nn
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Circle


PROJECT_DIR = Path(r"C:\Users\Admin\Desktop\Applied ML\Project")
EXPERIMENT = "matched_extension_seed42_v1"
THRESHOLD = 0.70
RADIUS = 3
EIGHT = np.ones((3, 3), dtype=bool)
METRICS = ("dice", "iou", "precision", "recall", "cl_precision", "cl_recall", "cldice")
PARENTS = {
    "baseline_original": "baseline_20261116_113522_394469",
    "soft_cldice_original": "soft_cldice_20261116_114647_566803",
}
TRAINING_FINGERPRINT = "91d82f8f9dc05449feb5084d9b0bb93cbcc9446605a37266c1de009a66840af1"
MANIFEST_HASHES = {
    "DeepCrack": "65f57e0ef1b7a9dfcc42582031f2f9b51b057ec668b01d38a0b0420eb38f6574",
    "CFD": "804d11dc104cdee46958e72c8dd9400cb9c0c3c255bf49ef9cd6f773d176392c",
}
MASK_PIXEL_HASHES = {'DeepCrack': 'd5f3cca01dcfaf5100d75f74c09dea82d8b75a34f6733086c7d49124156b6f97',
 'CFD': '4d4d254600f835b9580b832c1714fd430c7e517e294926a6bce990eaacd14e30'}
# condition -> (selected additional-training round, verified checkpoint file SHA-256)
SELECTED_CHECKPOINTS = {'baseline_original': (0,
                       '4dc81e83294659f5bad3890fd35afd93c86ec94fb04a9484f7eb4e4246ccc454'),
 'soft_cldice_original': (0,
                          '5ba9163d72a99e0dcaa49cffbf1d7b2968a0499ac17fe4e448c15ec0cf80f1fd'),
 'baseline_deepcrack_only': (0,
                             '394400e24805de03ac54bd4622d68c1534cd4a36b7dbdc60206beaee2bc86dfd'),
 'baseline_plus_cfd': (19,
                       'b9283b371ed09f5c9bdc648f5403a1e9b2a5e8f197d7d2fbf3edb11840166e13'),
 'soft_cldice_deepcrack_only': (18,
                                '37d9679cb7279d5d4dce229784ee85bc9dd55053271b41a5f028eb9043af0ce0'),
 'soft_cldice_plus_cfd': (19,
                          '3bb7fe1cf312597e32e196e90099a8abb32ce76930736528e99239ae7143e561')}
FIGURE_METHODS = {
    "baseline_original": "Original baseline",
    "baseline_plus_cfd": "Baseline + CFD",
    "baseline_plus_cfd_closing3": "Baseline + CFD and 3x3 closing",
    "soft_cldice_plus_cfd": "Soft-clDice + CFD",
}

# Native pixel coordinates. Crop upper bounds x1 and y1 are exclusive.
SITE_CSV = """dataset,image,group,site_id,kind,ax,ay,bx,by,x0,y0,x1,y1
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/001.jpg,CFD_001,CFD_001_C,continuity,206,166,106,184,86,146,227,205
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/004.jpg,CFD_004,CFD_004_C,continuity,204,198,304,204,184,176,325,225
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/005.jpg,CFD_005,CFD_005_C,continuity,289,211,189,215,169,189,310,242
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/007.jpg,CFD_007,CFD_007_C,continuity,191,159,291,170,171,138,312,191
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/011.jpg,CFD_011,CFD_011_C,continuity,257,158,158,177,138,138,278,201
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/015.jpg,CFD_015,CFD_015_C,continuity,137,156,237,161,117,135,258,185
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/021.jpg,CFD_021,CFD_021_C,continuity,214,152,261,206,194,132,282,242
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/022.jpg,CFD_022,CFD_022_C,continuity,145,221,245,230,125,201,266,253
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/041.jpg,CFD_041,CFD_041_C,continuity,161,147,259,171,141,126,280,192
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/058.jpg,CFD_058,CFD_058_C,continuity,64,123,164,130,44,103,185,158
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/061.jpg,CFD_061,CFD_061_C,continuity,305,158,205,152,185,132,326,189
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/074.jpg,CFD_074,CFD_074_C,continuity,177,189,270,248,157,166,291,269
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/076.jpg,CFD_076,CFD_076_C,continuity,195,178,295,199,175,158,316,220
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/082.jpg,CFD_082,CFD_082_C,continuity,283,141,184,159,164,121,304,180
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/090.jpg,CFD_090,CFD_090_C,continuity,211,127,303,115,191,95,324,171
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/097.jpg,CFD_097,CFD_097_C,continuity,312,66,220,105,200,46,333,128
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/099.jpg,CFD_099,CFD_099_C,continuity,111,147,206,180,91,127,227,201
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/100.jpg,CFD_100,CFD_100_C,continuity,290,144,192,158,172,124,311,179
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/106.jpg,CFD_106,CFD_106_C,continuity,193,99,293,119,173,79,314,140
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/112.jpg,CFD_112,CFD_112_C,continuity,293,137,196,135,176,111,314,166
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/116.jpg,CFD_116,CFD_116_C,continuity,286,164,192,195,172,141,307,216
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/099.jpg,CFD_099,CFD_099_B,false_bridge,306,182,304,155,284,135,327,203
CFD,raw/CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267/image/106.jpg,CFD_106,CFD_106_B,false_bridge,23,146,32,171,3,126,53,192
DeepCrack,test_img/11308-1.jpg,11308,DC_01,continuity,111,268,213,265,91,245,234,289
DeepCrack,test_img/11194.jpg,11194,DC_02,continuity,143,165,242,178,123,145,263,199
DeepCrack,test_img/11125-1.jpg,11125,DC_03,continuity,133,64,128,142,108,44,154,163
DeepCrack,test_img/IMG_6469-1.jpg,IMG_6469,DC_04,continuity,27,75,92,112,7,55,113,133
DeepCrack,test_img/11240-10.jpg,11240,DC_05,continuity,161,275,250,276,141,255,271,297
DeepCrack,test_img/11236-2.jpg,11236,DC_06,continuity,388,65,382,151,362,45,409,172
DeepCrack,test_img/11231-4.jpg,11231,DC_07,continuity,128,306,212,307,108,286,233,328
DeepCrack,test_img/11215-3.jpg,11215,DC_08,continuity,374,322,469,239,354,219,490,343
DeepCrack,test_img/IMG_6537-5.jpg,IMG_6537,DC_09,continuity,193,213,172,299,152,193,214,320
DeepCrack,test_img/11174.jpg,11174,DC_10,continuity,190,99,194,208,170,79,215,229
DeepCrack,test_img/IMG24-3.jpg,IMG24,DC_11,continuity,154,64,236,54,134,34,257,85
DeepCrack,test_img/IMG_6522-1.jpg,IMG_6522,DC_12,continuity,194,248,247,234,174,214,268,269
DeepCrack,test_img/11125-1.jpg,11125,DC_13,false_bridge,86,70,132,70,66,50,153,91
DeepCrack,test_img/11240-10.jpg,11240,DC_14,false_bridge,416,251,400,305,380,231,437,326"""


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


def error_image(pred, ref):
    rgb = np.zeros((*ref.shape, 3), dtype=np.uint8)
    rgb[pred & ref] = (238, 238, 238)
    rgb[pred & ~ref] = (255, 80, 80)
    rgb[~pred & ref] = (0, 205, 255)
    return rgb


def score_site(crop, site):
    x0, y0, radius = site["x0"], site["y0"], site["anchor_radius"]
    yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    labels, _ = ndimage.label(crop, EIGHT)
    def at(x, y):
        disk = (xx - (x-x0))**2 + (yy - (y-y0))**2 <= radius**2
        return set(labels[disk]) - {0}
    a, b = at(site["ax"], site["ay"]), at(site["bx"], site["by"])
    connected = bool(a & b)
    if site["kind"] == "continuity":
        if not a or not b:
            outcome = "endpoint_miss"
        else:
            outcome = "continuous" if connected else "broken"
    elif connected:
        outcome = "false_bridge"
    else:
        outcome = "both_detected_separate" if a and b else "endpoint_miss"
    return dict(anchor_a_detected=bool(a), anchor_b_detected=bool(b), outcome=outcome)


def frozen_sites():
    rows = list(csv.DictReader(io.StringIO(SITE_CSV)))
    for row in rows:
        for key in ("ax", "ay", "bx", "by", "x0", "y0", "x1", "y1"):
            row[key] = int(row[key])
        row["anchor_radius"] = RADIUS
    return rows


def load_test_images(project):
    work = project / "Dataset Extension"
    cfd_split = work / "splits" / "cfd_scene_groups_seed42_v1"
    paths = {
        "CFD": cfd_split / "split_manifest_cfd_seed42_audited.json",
        "DeepCrack": project / "Model Development" / "split_manifest_seed42_audited.json",
    }
    roots = {
        "CFD": work,
        "DeepCrack": project / "Data Collection and Preprocessing" / "DeepCrack-master" / "dataset" / "DeepCrack",
    }
    manifests = {}
    for dataset, path in paths.items():
        require(sha256(path) == MANIFEST_HASHES[dataset], f"The saved {dataset} split differs from the reviewed split: {path}")
        manifests[dataset] = read_json(path)
    inventory_path = cfd_split / "audit_evidence" / "image_inventory.csv"
    require(sha256(inventory_path) == manifests["CFD"]["source_audit_sha256"]["image_inventory.csv"], "The scene-audit inventory changed.")
    audited_image_hashes = {row["id"]: row["sha256"] for row in read_csv(inventory_path)}

    samples = []
    for dataset in ("CFD", "DeepCrack"):
        manifest = manifests[dataset]
        records = manifest["test"]
        groups = {str(row["group"]) for row in records}
        expected = (23, 21) if dataset == "CFD" else (237, 60)
        require((len(records), len(groups)) == expected, f"Unexpected test size for {dataset}.")
        names = {row["image"] for row in records}
        require(len(names) == len(records), f"Repeated test image in {dataset}.")
        for other in ("train", "validation"):
            require(names.isdisjoint(r["image"] for r in manifest[other]), f"{dataset} test/{other} image overlap.")
            require(groups.isdisjoint(str(r["group"]) for r in manifest[other]), f"{dataset} test/{other} group overlap.")

        mask_checks = []
        for record in records:
            image_path = roots[dataset] / record["image"]
            mask_path = roots[dataset] / record["mask"]
            image_hash, mask_hash = sha256(image_path), sha256(mask_path)
            audit_key = "CFD/" + record["id"] if dataset == "CFD" else "DeepCrack/" + record["image"]
            require(image_hash == audited_image_hashes[audit_key], f"Image differs from the scene audit: {image_path}")
            if dataset == "CFD":
                require(mask_hash == record["binary_mask_sha256"], f"CFD mask differs from the reviewed binary mask: {mask_path}")
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                rgb = np.array(image.convert("RGB"), dtype=np.uint8)
                labels = np.array(mask.convert("L"), dtype=np.uint8)
            require(rgb.shape[:2] == labels.shape and all(n % 4 == 0 for n in labels.shape), f"Unexpected native size: {image_path}")
            require(set(np.unique(labels)) <= {0, 255}, f"Nonbinary reference: {mask_path}")
            height, width = labels.shape
            mask_checks.append({"image": record["image"], "height": height, "width": width,
                                "mask_pixels_sha256": hashlib.sha256(labels.tobytes()).hexdigest()})
            samples.append({"dataset": dataset, "group": str(record["group"]), "image": record["image"],
                            "rgb": rgb, "ref": labels == 255, "image_sha256": image_hash, "mask_sha256": mask_hash})
        require(canonical_hash(mask_checks) == MASK_PIXEL_HASHES[dataset], f"The {dataset} test mask pixels differ from the reference set.")
        print(f"Verified {len(records)} {dataset} test images and masks in {len(groups)} groups.", flush=True)
    return samples


def validate_sites(sites, samples):
    expected = {("CFD", "continuity"): 21, ("CFD", "false_bridge"): 2,
                ("DeepCrack", "continuity"): 12, ("DeepCrack", "false_bridge"): 2}
    require(Counter((r["dataset"], r["kind"]) for r in sites) == expected, "The reference-site counts changed.")
    require(len({r["site_id"] for r in sites}) == len(sites), "Repeated site ID.")
    require(len({r["group"] for r in sites if r["dataset"] == "CFD" and r["kind"] == "continuity"}) == 21,
            "CFD continuity sites must cover the 21 test groups.")
    by_image = {(s["dataset"], s["image"]): s for s in samples}
    for site in sites:
        sample = by_image[(site["dataset"], site["image"])]
        ref = sample["ref"]
        height, width = ref.shape
        require(sample["group"] == site["group"], f"Group mismatch at {site['site_id']}.")
        require(0 <= site["x0"] < site["x1"] <= width and 0 <= site["y0"] < site["y1"] <= height,
                f"Crop outside image at {site['site_id']}.")
        for prefix in ("a", "b"):
            x, y = site[prefix + "x"], site[prefix + "y"]
            require(site["x0"] + RADIUS <= x < site["x1"] - RADIUS and site["y0"] + RADIUS <= y < site["y1"] - RADIUS,
                    f"Anchor disk outside crop at {site['site_id']}.")
            require(ref[y, x], f"Anchor off the reference crack at {site['site_id']}.")
        crop = ref[site["y0"]:site["y1"], site["x0"]:site["x1"]]
        expected_outcome = "continuous" if site["kind"] == "continuity" else "both_detected_separate"
        require(score_site(crop, site)["outcome"] == expected_outcome, f"Reference geometry disagrees at {site['site_id']}.")
        if site["kind"] == "false_bridge":
            labels, _ = ndimage.label(ref, EIGHT)
            require(labels[site["ay"], site["ax"]] != labels[site["by"], site["bx"]],
                    f"Bridge anchors share a full-image reference component at {site['site_id']}.")


def build_protocol(sites):
    return {
        "experiment": EXPERIMENT, "training_fingerprint": TRAINING_FINGERPRINT,
        "resolution": "native", "batch_size": 1, "inference": "float32 with threshold >= 0.70",
        "threshold": THRESHOLD, "closing": "one OpenCV 3x3 elliptical closing of the thresholded baseline",
        "checkpoints_selected_on_validation": SELECTED_CHECKPOINTS,
        "split_sha256": MANIFEST_HASHES, "test_mask_pixels": MASK_PIXEL_HASHES, "sites": sites,
        "metrics": "Per-image Dice, IoU, precision, recall, skeleton precision, skeleton recall and hard clDice. Zero for undefined per-image ratios.",
        "primary_averaging": "All test images have equal weight within each dataset.",
        "component_counts": "Eight-neighbor reference component missed if it touches no predicted component, fragmented if it touches at least two.",
        "CFD": "23 newly scored images, 21 audit groups",
        "DeepCrack": "237 previously scored images, 60 filename groups. Historical retention comparison.",
        "CFD_continuity_sampling": "First filename in each test group. Take the largest reference component, skeletonize it, and trace an eight-neighbor path using two breadth-first searches. Use the central 100 edges and a 20-pixel crop margin. Check both endpoints and the connecting reference path.",
        "CFD_bridge_sampling": "Review test photographs and masks before predictions. Two nearby offset traces lie on separate full-image reference components in 099 and 106. Tiny annotation breaks along an apparently continuous trace and distant traces were not included.",
        "DeepCrack_sites": "12 continuity sites and two separation sites retained from the original marked-site CSV.",
        "site_rubric": "Find eight-connected predicted components within each fixed crop. One component touching both radius-three anchor disks gives a continuous path or a false bridge according to the site's reference type. With both disks detected but disconnected, record broken or detected-separate. An absent endpoint is recorded separately.",
        "uncertainty": "Paired differences resampled by audit group, 5000 repetitions with seed 42. Exploratory intervals for a single training seed. Capture-site independence is unknown.",
        "figures": "All 23 CFD test photographs and all 37 fixed sites. Full-image error colors use white for correct foreground, red for extra predictions and cyan for misses.",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
    }


def load_selected_models(project, device):
    experiment = project / "Dataset Extension" / "training" / EXPERIMENT
    models = {}
    for name, (round_number, file_hash) in SELECTED_CHECKPOINTS.items():
        path = checkpoint_path(project, experiment, name)
        summary = {"condition": name, "selected_round": round_number, "best_checkpoint_sha256": file_hash}
        if not path.is_file():
            raise FileNotFoundError(f"Selected checkpoint missing from {path}. Use the project with your completed training runs.")
        models[name] = load_network(path, summary, TRAINING_FINGERPRINT, device)
    return models


@torch.inference_mode()
def predict_image(models, rgb, device):
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255
    masks = {}
    for name, model in models.items():
        prediction = (model(x).sigmoid()[0, 0] >= THRESHOLD).cpu().numpy()
        masks[name] = prediction
        if name.startswith("baseline_"):
            masks[name + "_closing3"] = close_prediction(prediction)
    return masks


def measure_image(index, sample, masks):
    ref = sample["ref"]
    ref_skeleton = skeletonize(ref)
    ref_labels, nref = ndimage.label(ref, EIGHT)
    rows = []
    for name, prediction in masks.items():
        correct = incorrect = removed = 0
        if name.endswith("_closing3"):
            before = masks[name.removesuffix("_closing3")]
            added = prediction & ~before
            correct = int(np.count_nonzero(added & ref))
            incorrect = int(np.count_nonzero(added & ~ref))
            removed = int(np.count_nonzero(before & ~prediction))
        rows.append({"index": index, "dataset": sample["dataset"], "image": sample["image"],
                     "group": sample["group"], "method": name,
                     **image_metrics(prediction, ref, ref_skeleton, ref_labels, nref),
                     "closing_added_correct_pixels": correct, "closing_added_incorrect_pixels": incorrect,
                     "closing_removed_pixels": removed})
    return rows


def draw_panels(path, title, panels, site=None):
    figure = Figure(figsize=(12.0, 6.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3).ravel()
    for axis, (label, array) in zip(axes, panels):
        if array.ndim == 2:
            axis.imshow(array, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        else:
            axis.imshow(array, interpolation="nearest")
        if site is not None:
            for prefix, color in (("a", "cyan"), ("b", "orange")):
                point = (site[prefix + "x"] - site["x0"], site[prefix + "y"] - site["y0"])
                axis.add_patch(Circle(point, site["anchor_radius"], fill=False, edgecolor=color, linewidth=1.2))
        axis.set_title(label, fontsize=10)
        axis.axis("off")
    figure.suptitle(title, fontsize=12)
    figure.savefig(path, dpi=135)
    figure.clear()


def measure_sites(folder, sample, masks, sites):
    rows = []
    for site in sites:
        crop = np.s_[site["y0"]:site["y1"], site["x0"]:site["x1"]]
        outcomes = {}
        for method, prediction in masks.items():
            outcome = score_site(prediction[crop], site)
            rows.append({"site_id": site["site_id"], "dataset": sample["dataset"], "image": sample["image"],
                         "group": sample["group"], "kind": site["kind"], "method": method, **outcome})
            outcomes[method] = outcome["outcome"].replace("_", " ")
        panels = [("Photograph", sample["rgb"][crop]), ("Reference mask", sample["ref"][crop])]
        for method, title in FIGURE_METHODS.items():
            panels.append((title + "\n" + outcomes[method], masks[method][crop]))
        kind = "continuity" if site["kind"] == "continuity" else "separation"
        draw_panels(folder / (site["site_id"] + ".png"),
                    f"{site['site_id']}  |  {kind} site  |  anchor A in cyan and B in orange", panels, site)
    return rows


def summarise_sites(events):
    groups = defaultdict(list)
    for event in events:
        groups[(event["dataset"], event["method"], event["kind"])].append(event)
    rows = []
    for (dataset, method, kind), values in groups.items():
        counts = Counter(r["outcome"] for r in values)
        both = sum(r["anchor_a_detected"] and r["anchor_b_detected"] for r in values)
        if kind == "false_bridge":
            require(both == counts["false_bridge"] + counts["both_detected_separate"], "Invalid bridge denominator.")
        else:
            require(both == counts["continuous"] + counts["broken"], "Invalid continuity denominator.")
        rows.append({"dataset": dataset, "method": method, "kind": kind, "sites": len(values), "both_detected": both,
                     **{key: counts[key] for key in ("continuous", "broken", "false_bridge", "both_detected_separate", "endpoint_miss")},
                     "continuous_fraction_all_sites": counts["continuous"] / len(values) if kind == "continuity" else None,
                     "bridge_fraction_given_both_detected": counts["false_bridge"] / both if kind == "false_bridge" and both else None})
    return rows


def paired_intervals(rows, comparisons):
    # Each draw keeps every image in a sampled group and pairs both methods.
    # Dividing by the actual number of sampled images preserves per-image weighting.
    metric_rows = {(r["method"], r["dataset"], r["image"]): r for r in rows}
    result = []
    for comparison in comparisons:
        dataset = comparison["dataset"]
        new, old = comparison["new_method"], comparison["reference_method"]
        group_rows = defaultdict(list)
        for row in rows:
            if row["dataset"] == dataset and row["method"] == new:
                group_rows[row["group"]].append(row)
        groups = sorted(group_rows)
        group_counts = np.array([len(group_rows[g]) for g in groups])
        draws = np.random.default_rng(42).integers(0, len(groups), size=(5000, len(groups)))
        draw_sizes = group_counts[draws].sum(axis=1)
        for metric in ("dice", "cldice"):
            group_sums = []
            for group in groups:
                differences = [r[metric] - metric_rows[(old, dataset, r["image"])][metric] for r in group_rows[group]]
                group_sums.append(sum(differences))
            estimates = np.asarray(group_sums)[draws].sum(axis=1) / draw_sizes
            low, high = np.quantile(estimates, [0.025, 0.975])
            result.append({"dataset": dataset, "new_method": new, "reference_method": old,
                           "metric": metric, "images": int(group_counts.sum()), "groups": len(groups),
                           "mean_difference": comparison["delta_" + metric],
                           "lower_95_percentile": float(low), "upper_95_percentile": float(high),
                           "resamples": 5000, "seed": 42})
    return result


def check_historical_scores(summary, site_summary):
    # Rounded values from the original five-page DeepCrack report.
    previous = {
        "baseline_original": (0.7491, 0.7827, 125, 288, (7, 3, 2)),
        "baseline_original_closing3": (0.7503, 0.7852, 125, 260, (7, 3, 2)),
        "soft_cldice_original": (0.7474, 0.7963, 152, 341, (8, 2, 2)),
    }
    results = []
    sites = {(r["method"], r["kind"]): r for r in site_summary if r["dataset"] == "DeepCrack"}
    for row in summary:
        method = row["method"]
        if row["dataset"] != "DeepCrack" or method not in previous:
            continue
        dice, cldice, missed, fragmented, counts = previous[method]
        continuity, bridge = sites[(method, "continuity")], sites[(method, "false_bridge")]
        actual_counts = tuple(continuity[k] for k in ("continuous", "broken", "endpoint_miss"))
        metrics_ok = abs(row["dice"] - dice) <= 0.00005001 and abs(row["cldice"] - cldice) <= 0.00005001
        components_ok = missed == row["missed_components_total"] and fragmented == row["fragmented_components_total"]
        sites_ok = actual_counts == counts and bridge["endpoint_miss"] == 2 and bridge["false_bridge"] == 0
        results.append({"method": method, "previous_dice_rounded": dice, "measured_dice": row["dice"],
                        "previous_cldice_rounded": cldice, "measured_cldice": row["cldice"],
                        "matches_rounded_overlap": metrics_ok, "matches_component_totals": components_ok,
                        "matches_site_counts": sites_ok, "all_match": metrics_ok and components_ok and sites_ok})
    return results


def evaluate(folder, models, samples, sites, device):
    by_image = defaultdict(list)
    for site in sites:
        by_image[(site["dataset"], site["image"])].append(site)
    for name in ("predictions", "site_figures", "cfd_test_figures"):
        (folder / name).mkdir()
    rows, events, index_rows = [], [], []
    for index, sample in enumerate(samples):
        masks = predict_image(models, sample["rgb"], device)
        current = measure_image(index, sample, masks)
        rows.extend(current)
        events.extend(measure_sites(folder / "site_figures", sample, masks,
                                    by_image[(sample["dataset"], sample["image"])]))
        prediction_file = f"predictions/image_{index:03d}.npz"
        np.savez_compressed(folder / prediction_file, **masks)
        index_rows.append({"index": index, "dataset": sample["dataset"], "image": sample["image"], "group": sample["group"],
                           "height": sample["ref"].shape[0], "width": sample["ref"].shape[1], "prediction_file": prediction_file,
                           "image_sha256": sample["image_sha256"], "mask_sha256": sample["mask_sha256"]})
        if sample["dataset"] == "CFD":
            by_method = {r["method"]: r for r in current}
            panels = [("Photograph", sample["rgb"]), ("Reference mask", sample["ref"])]
            for method, title in FIGURE_METHODS.items():
                metric = by_method[method]
                panels.append((f"{title}\nDice {metric['dice']:.3f}   clDice {metric['cldice']:.3f}",
                               error_image(masks[method], sample["ref"])))
            stem = Path(sample["image"]).stem
            draw_panels(folder / "cfd_test_figures" / (stem + ".png"),
                        f"CFD test  |  {stem}.jpg\nWhite = correct crack    Red = extra prediction    Cyan = missed crack", panels)
        if (index + 1) % 40 == 0 or index + 1 == len(samples):
            print(f"Evaluated {index + 1}/{len(samples)} images", flush=True)

    summary, per_group = summarise(rows)
    comparisons = paired_comparisons(rows)
    site_summary = summarise_sites(events)
    historical = check_historical_scores(summary, site_summary)
    require(len(rows) == 9 * len(samples) and len(events) == 9 * len(sites), "Incomplete method coverage.")
    outputs = {
        "test_image_index.csv": index_rows, "test_per_image.csv": rows,
        "test_summary.csv": summary, "test_per_group.csv": per_group,
        "paired_comparisons.csv": comparisons,
        "paired_group_intervals.csv": paired_intervals(rows, comparisons),
        "site_outcomes.csv": events, "site_summary.csv": site_summary,
        "historical_reproduction.csv": historical,
    }
    for name, values in outputs.items():
        write_csv(folder / name, values)
    return summary, site_summary, historical


def existing_result(path, protocol_id):
    if not path.is_file():
        return False
    try:
        with ZipFile(path) as bundle:
            saved = json.loads(bundle.read("run.json"))
            return (saved.get("complete") is True and saved.get("protocol_id") == protocol_id
                    and "test_summary.csv" in bundle.namelist() and bundle.testzip() is None)
    except (OSError, KeyError, ValueError, BadZipFile):
        return False


def main(project=PROJECT_DIR):
    started = time.perf_counter()
    project = Path(project)
    sites = frozen_sites()
    protocol = build_protocol(sites)
    protocol_id = canonical_hash(protocol)
    destination = project / "Dataset Extension" / "evaluation"
    require((project / "Dataset Extension" / "training" / EXPERIMENT).is_dir(),
            f"Cannot find the completed training run under {project}.")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "final_test_seed42_v1_results.zip"
    if existing_result(output, protocol_id):
        print("This evaluation already completed. Reusing the verified archive.")
        print("SEND THIS ZIP:", output)
        return output
    if output.exists():
        # Retain any unrelated or incomplete earlier archive.
        output = destination / f"final_test_seed42_v1_{protocol_id[:10]}_results.zip"
        if existing_result(output, protocol_id):
            print("SEND THIS ZIP:", output)
            return output
        if output.exists():
            output = destination / f"final_test_seed42_v1_{uuid.uuid4().hex[:10]}_results.zip"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print("Device:", torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU", flush=True)
    models = load_selected_models(project, device)
    samples = load_test_images(project)
    validate_sites(sites, samples)
    print("All 37 reference sites verified. Starting final test inference.", flush=True)
    with TemporaryDirectory(prefix="scoring_", dir=destination) as temporary:
        folder = Path(temporary) / "results"
        folder.mkdir()
        write_json(folder / "protocol.json", protocol)
        write_json(folder / "frozen_before_inference.json", {"protocol_id": protocol_id, "utc": datetime.now(timezone.utc).isoformat()})
        write_csv(folder / "reference_sites.csv", sites)
        summary, site_summary, checks = evaluate(folder, models, samples, sites, device)
        shutil.copyfile(Path(__file__), folder / "scorer.py")
        run = {"complete": True, "protocol_id": protocol_id, "finished_utc": datetime.now(timezone.utc).isoformat(),
               "images": len(samples), "sites": len(sites), "methods": 9, "training_updates": 0,
               "historical_reproduction_passed": all(r["all_match"] for r in checks),
               "elapsed_seconds": round(time.perf_counter() - started, 3),
               "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
               "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}
        write_json(folder / "run.json", run)
        pending = Path(temporary) / "results.zip"
        with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=4) as bundle:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(folder).as_posix())
        with ZipFile(pending) as bundle:
            require(bundle.testzip() is None, "The result archive failed its integrity check.")
        os.replace(pending, output)

    print("\nDataset      Method                              Dice     clDice    Missed  Fragmented")
    for dataset in ("CFD", "DeepCrack"):
        for row in summary:
            if row["dataset"] == dataset:
                print(f"{dataset:12s} {row['method']:34s} {row['dice']:.4f}   {row['cldice']:.4f}"
                      f"    {row['missed_components_total']:5d}  {row['fragmented_components_total']:5d}")
    print("\nCFD site outcomes for the three adapted methods")
    for method in ("baseline_plus_cfd", "baseline_plus_cfd_closing3", "soft_cldice_plus_cfd"):
        subset = {r["kind"]: r for r in site_summary if r["method"] == method and r["dataset"] == "CFD"}
        path, bridge = subset["continuity"], subset["false_bridge"]
        print(f"{method}: {path['continuous']}/{path['sites']} continuous, {path['broken']} broken, {path['endpoint_miss']} missed. "
              f"Separation sites: {bridge['false_bridge']} bridged, {bridge['both_detected_separate']} separate, {bridge['endpoint_miss']} missed.")
    if not run["historical_reproduction_passed"]:
        print("The historical reproduction CSV records a difference from the original DeepCrack report.")
    print("\nSEND THIS ZIP:", output)
    return output


if __name__ == "__main__":
    main()

"""CFD extension: scene-overlap audit, without training or scoring models.

Run in Jupyter with:
%run "C:/Users/Admin/Desktop/Applied ML/Project/Model Development/CFD_Scene_Overlap_Audit.py"

Uses the saved CFD and DeepCrack manifests. Writes a new review bundle per run.
All within-CFD pairs receive geometric checks. Every CFD/DeepCrack pair receives
a rotation/reflection-aware thumbnail screen; local-feature retrieval and that
screen shortlist cross-dataset pairs for geometry. Neither screen proves source
independence. All exclusions and source-group decisions require visual review.

Method references:
https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html
https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html
"""

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from itertools import combinations
import csv
import hashlib
import json
import os
import time
import zipfile

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError as exc:
    raise RuntimeError("Run %pip install opencv-python in a notebook cell, then rerun this script.") from exc

if not hasattr(cv2, "SIFT_create"):
    raise RuntimeError("This OpenCV installation lacks SIFT_create. Send the OpenCV version before continuing.")

PROJECT_DIR = Path(r"C:\Users\Admin\Desktop\Applied ML\Project")
CONFIG = {
    "version": "cfd_scene_audit_v1",
    "seed": 42,
    "sift_features": 600,
    "sift_contrast_threshold": 0.02,
    "max_image_side": 768,
    "ratio_test": 0.75,
    "ransac_pixels": 3.0,
    "ransac_iterations": 3000,
    "ransac_confidence": 0.995,
    "flann_trees": 4,
    "flann_checks": 64,
    "retrieval_neighbors": 12,
    "cfd_to_deepcrack_top_k_per_orientation": 10,
    "deepcrack_to_cfd_top_k": 5,
    "thumbnail_cfd_to_deepcrack_top_k": 5,
    "thumbnail_deepcrack_to_cfd_top_k": 3,
    "flag_rule": "inliers >= 10 OR (inliers >= 6 AND inlier_fraction >= 0.5)",
    "strong_candidate_rule": "inliers >= 20 AND inlier_fraction >= 0.5 AND both coverages >= 0.05",
    "review_figure_limit": 48,
    "opencv": cv2.__version__,
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_rgb(path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB")).copy()
    scale = min(1.0, CONFIG["max_image_side"] / max(rgb.shape[:2]))
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return rgb


def describe(gray):
    sift = cv2.SIFT_create(nfeatures=CONFIG["sift_features"],
                          contrastThreshold=CONFIG["sift_contrast_threshold"])
    keypoints, descriptors = sift.detectAndCompute(np.ascontiguousarray(gray), None)
    points = np.float32([k.pt for k in keypoints]).reshape(-1, 2)
    if descriptors is None:
        descriptors = np.empty((0, 128), np.float32)
    return points, np.ascontiguousarray(descriptors, dtype=np.float32)


def thumbnails(gray):
    result = []
    for flipped in (False, True):
        base = np.fliplr(gray) if flipped else gray
        for rotation in range(4):
            small = cv2.resize(np.rot90(base, rotation).copy(), (32, 32),
                               interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            small -= small.mean()
            result.append(small / max(float(np.linalg.norm(small)), 1e-8))
    return np.stack(result)


def get_features(record, cache_dir):
    digest = sha256(record["path"])
    if record.get("expected_sha256") and record["expected_sha256"] != digest:
        raise RuntimeError(f"Image changed since preparation: {record['id']}")
    record["sha256"] = digest
    signature = hashlib.sha256(json.dumps({
        "sift": CONFIG["sift_features"], "contrast": CONFIG["sift_contrast_threshold"],
        "max_side": CONFIG["max_image_side"], "opencv": cv2.__version__,
        "mirror": record["dataset"] == "CFD", "version": 1,
    }, sort_keys=True).encode()).hexdigest()[:12]
    cache_file = cache_dir / f"{digest}_{signature}.npz"
    if cache_file.is_file():
        with np.load(cache_file, allow_pickle=False) as saved:
            return {k: saved[k].copy() for k in saved.files}
    gray = cv2.cvtColor(read_rgb(record["path"]), cv2.COLOR_RGB2GRAY)
    points, desc = describe(gray)
    result = {"points": points, "descriptors": desc,
              "shape": np.array(gray.shape), "thumbs": thumbnails(gray)}
    if record["dataset"] == "CFD":
        result["mirror_points"], result["mirror_descriptors"] = describe(np.fliplr(gray))
    np.savez_compressed(cache_file, **result)
    return result


def geometric_match(left, right, mirrored=False):
    prefix = "mirror_" if mirrored else ""
    a, b = left[prefix + "descriptors"], right["descriptors"]
    result = {"matches": 0, "inliers": 0, "inlier_fraction": 0.0,
              "coverage_a": 0.0, "coverage_b": 0.0, "mirrored_a": mirrored,
              "points_a": [], "points_b": [], "flagged": False,
              "strong_candidate": False}
    if len(a) < 2 or len(b) < 2:
        return result
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    possible = {}
    for matches, reverse in ((matcher.knnMatch(a, b, k=2), False),
                             (matcher.knnMatch(b, a, k=2), True)):
        for neighbors in matches:
            if len(neighbors) < 2:
                continue
            m, n = neighbors
            if m.distance < CONFIG["ratio_test"] * n.distance:
                pair = (m.trainIdx, m.queryIdx) if reverse else (m.queryIdx, m.trainIdx)
                possible[pair] = min(possible.get(pair, float("inf")), float(m.distance))
    # One-to-one matches prevent repeated use of one landmark.
    used_a, used_b, selected = set(), set(), []
    for (i, j), distance in sorted(possible.items(), key=lambda item: (item[1], item[0])):
        if i not in used_a and j not in used_b:
            selected.append((i, j)); used_a.add(i); used_b.add(j)
    result["matches"] = len(selected)
    if len(selected) < 6:
        return result
    points_a = np.float32([left[prefix + "points"][i] for i, _ in selected])
    points_b = np.float32([right["points"][j] for _, j in selected])
    cv2.setRNGSeed(CONFIG["seed"])
    matrix, mask = cv2.findHomography(
        points_a, points_b, cv2.RANSAC, CONFIG["ransac_pixels"],
        maxIters=CONFIG["ransac_iterations"], confidence=CONFIG["ransac_confidence"])
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return result
    keep = mask.ravel().astype(bool)
    count = int(keep.sum())
    result["inliers"] = count
    result["inlier_fraction"] = count / len(selected)
    for suffix, points, shape in (("a", points_a[keep], left["shape"]),
                                   ("b", points_b[keep], right["shape"])):
        if len(points) >= 3:
            result["coverage_" + suffix] = float(
                cv2.contourArea(cv2.convexHull(points)) / np.prod(shape))
        result["points_" + suffix] = points.tolist()
    result["flagged"] = count >= 10 or (count >= 6 and result["inlier_fraction"] >= 0.5)
    result["strong_candidate"] = (count >= 20 and result["inlier_fraction"] >= 0.5
                                   and min(result["coverage_a"], result["coverage_b"]) >= 0.05)
    return result


def check_pair(left, right):
    alternatives = [geometric_match(left, right)]
    if "mirror_descriptors" in left:
        alternatives.append(geometric_match(left, right, mirrored=True))
    return max(alternatives, key=lambda r: (r["inliers"], r["inlier_fraction"],
                                            min(r["coverage_a"], r["coverage_b"])))


def make_bank(indices, features, include_mirrors=False):
    descriptors, owners = [], []
    for idx in indices:
        keys = ["descriptors", "mirror_descriptors"] if include_mirrors else ["descriptors"]
        for key in keys:
            desc = features[idx].get(key)
            if desc is not None and len(desc):
                descriptors.append(desc); owners.append(idx)
    if not descriptors:
        raise RuntimeError("No descriptors available for a retrieval bank.")
    cv2.setRNGSeed(CONFIG["seed"])
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=CONFIG["flann_trees"]),
                                    dict(checks=CONFIG["flann_checks"]))
    matcher.add(descriptors); matcher.train()
    return matcher, owners, min(CONFIG["retrieval_neighbors"], sum(map(len, descriptors)))


def retrieve(bank, descriptors, exclude=None):
    if not len(descriptors):
        return []
    matcher, owners, neighbors = bank
    votes = Counter()
    for matches in matcher.knnMatch(descriptors, k=neighbors):
        # Each query landmark can vote at most once for each image.
        votes.update({owners[m.imgIdx] for m in matches if owners[m.imgIdx] != exclude})
    return sorted(votes, key=lambda idx: (-votes[idx], idx))


def make_review_figures(rows, records, output_dir):
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch
    chosen = sorted(rows, key=lambda r: (r["flagged"], r["strong_candidate"],
                    r["inliers"], r["inlier_fraction"]), reverse=True)
    flagged = [r for r in chosen if r["flagged"]]
    chosen = (flagged if flagged else chosen[:8])[:CONFIG["review_figure_limit"]]
    paths = []
    for start in range(0, len(chosen), 3):
        batch = chosen[start:start + 3]
        fig, axes = plt.subplots(len(batch), 2, figsize=(12, 3.8 * len(batch)), squeeze=False)
        for number, row in enumerate(batch):
            left, right = records[row["index_a"]], records[row["index_b"]]
            image_a, image_b = read_rgb(left["path"]), read_rgb(right["path"])
            if row["mirrored_a"]:
                image_a = np.fliplr(image_a)
            axes[number, 0].imshow(image_a); axes[number, 1].imshow(image_b)
            tag = " [mirrored for matching]" if row["mirrored_a"] else ""
            axes[number, 0].set_title(f"{left['id']}{tag}\n{row['inliers']}/{row['matches']} inliers; "
                f"coverage {row['coverage_a']:.1%}, {row['coverage_b']:.1%}", fontsize=9)
            axes[number, 1].set_title(f"{right['id']}\nDeepCrack split: {right['split']}" 
                if right["dataset"] == "DeepCrack" else right["id"], fontsize=9)
            points_a, points_b = row["points_a"], row["points_b"]
            if points_a:
                sample = np.linspace(0, len(points_a) - 1, min(12, len(points_a)), dtype=int)
                for idx in sample:
                    axes[number, 1].add_artist(ConnectionPatch(
                        xyA=points_a[idx], xyB=points_b[idx], coordsA="data", coordsB="data",
                        axesA=axes[number, 0], axesB=axes[number, 1],
                        color="lime", linewidth=0.5, alpha=0.65))
            for ax in axes[number]:
                ax.axis("off")
        fig.suptitle("Scene-overlap candidates — visual review required", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = output_dir / f"overlap_review_{start // 3 + 1:02d}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig); paths.append(path)
    return paths, len(chosen), len(flagged)


def main(project_dir=PROJECT_DIR):
    started = time.perf_counter()
    project_dir = Path(project_dir)
    work = project_dir / "Dataset Extension"
    cfd_manifest_path = work / "prepared" / "cfd_labels24_v1" / "cfd_prepared_manifest.json"
    deep_manifest_path = project_dir / "Model Development" / "split_manifest_seed42_audited.json"
    deep_root = project_dir / "Data Collection and Preprocessing" / "DeepCrack-master" / "dataset" / "DeepCrack"
    for path in (cfd_manifest_path, deep_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required manifest not found: {path}")
    cfd_manifest = json.loads(cfd_manifest_path.read_text(encoding="utf-8"))
    deep_manifest = json.loads(deep_manifest_path.read_text(encoding="utf-8"))
    if cfd_manifest["policy"]["foreground_labels"] != [2, 4]:
        raise RuntimeError("Unexpected CFD label policy. Report this before proceeding.")
    records = []
    for entry in sorted(cfd_manifest["eligible"], key=lambda r: r["id"]):
        records.append({"id": f"CFD/{entry['id']}", "dataset": "CFD", "split": "unassigned",
                        "group": "", "path": work / entry["image"],
                        "expected_sha256": entry["image_sha256"]})
    n_cfd = len(records)
    seen = set()
    for split in ("train", "validation", "test", "excluded"):
        for entry in sorted(deep_manifest.get(split, []), key=lambda r: r["image"]):
            relative = entry["image"].replace("\\", "/")
            if relative in seen:
                raise RuntimeError(f"DeepCrack manifest repeats image: {relative}")
            seen.add(relative)
            records.append({"id": "DeepCrack/" + relative, "dataset": "DeepCrack", "split": split,
                            "group": str(entry.get("group", "")), "path": deep_root / relative})
    if n_cfd < 2 or len(records) == n_cfd:
        raise RuntimeError("Insufficient images in one of the manifests.")
    for record in records:
        if not record["path"].is_file():
            raise FileNotFoundError(record["path"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = work / "scene_audit" / run_id
    cache = work / "scene_feature_cache"
    output.mkdir(parents=True, exist_ok=False); cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(min(4, os.cpu_count() or 1)); cv2.setRNGSeed(CONFIG["seed"])
    print(f"OpenCV: {cv2.__version__} | CPU audit; no model training", flush=True)
    print(f"Images: CFD {n_cfd}; DeepCrack {len(records) - n_cfd}", flush=True)
    print("Output folder:", output, flush=True)
    features = []
    for number, record in enumerate(records, 1):
        features.append(get_features(record, cache))
        if number % 50 == 0 or number == len(records):
            print(f"Features: {number}/{len(records)} images", flush=True)
    empty_features = [r["id"] for r, f in zip(records, features) if len(f["descriptors"]) < 6]
    save_csv(output / "image_inventory.csv", [
        {**r, "path": str(r["path"]), "features": len(f["descriptors"])}
        for r, f in zip(records, features)],
        ["id", "dataset", "split", "group", "path", "sha256", "features"])
    print("Screening every CFD/DeepCrack thumbnail pair...", flush=True)
    left_vectors = np.stack([f["thumbs"][0] for f in features[:n_cfd]])
    all_views = np.stack([f["thumbs"] for f in features[n_cfd:]])
    similarity_views = (left_vectors @ all_views.reshape(-1, 1024).T).reshape(n_cfd, -1, 8)
    similarities, transforms = similarity_views.max(axis=2), similarity_views.argmax(axis=2)
    save_csv(output / "all_cross_dataset_thumbnail_scores.csv", (
        {"image_a": records[i]["id"], "image_b": records[n_cfd + j]["id"],
         "similarity": float(similarities[i, j]), "transform_b": int(transforms[i, j])}
        for i in range(n_cfd) for j in range(len(records) - n_cfd)),
        ["image_a", "image_b", "similarity", "transform_b"])
    candidates = {pair: {"all_within_CFD_pairs"} for pair in combinations(range(n_cfd), 2)}
    def add(i, j, reason):
        candidates.setdefault(tuple(sorted((i, j))), set()).add(reason)
    for i in range(n_cfd):
        for j in np.argsort(-similarities[i], kind="stable")[:CONFIG["thumbnail_cfd_to_deepcrack_top_k"]]:
            add(i, n_cfd + int(j), "thumbnail_CFD_to_DeepCrack")
    for j in range(len(records) - n_cfd):
        for i in np.argsort(-similarities[:, j], kind="stable")[:CONFIG["thumbnail_deepcrack_to_cfd_top_k"]]:
            add(int(i), n_cfd + j, "thumbnail_DeepCrack_to_CFD")
    print("Retrieving local-feature candidates: CFD -> DeepCrack...", flush=True)
    bank = make_bank(range(n_cfd, len(records)), features)
    for i in range(n_cfd):
        for key in ("descriptors", "mirror_descriptors"):
            for j in retrieve(bank, features[i][key])[:CONFIG["cfd_to_deepcrack_top_k_per_orientation"]]:
                add(i, j, "SIFT_CFD_to_DeepCrack")
        if (i + 1) % 25 == 0:
            print(f"Retrieved CFD queries: {i + 1}/{n_cfd}", flush=True)
    # Previously confirmed DeepCrack overlaps test both retrieval and geometry.
    index = {r["id"]: i for i, r in enumerate(records)}
    control_names = [
        ("DeepCrack/train_img/11158.jpg", "DeepCrack/test_img/11216.jpg"),
        ("DeepCrack/train_img/11187-6.jpg", "DeepCrack/test_img/11236-6.jpg"),
    ]
    controls = []
    for name_a, name_b in control_names:
        if name_a not in index or name_b not in index:
            controls.append({"image_a": name_a, "image_b": name_b, "available": False})
            continue
        i, j = index[name_a], index[name_b]
        retrieved = j in retrieve(bank, features[i]["descriptors"], exclude=i)[:10]
        geom = check_pair(features[i], features[j])
        controls.append({"image_a": name_a, "image_b": name_b, "available": True,
                         "retrieved_in_top10": retrieved,
                         **{k: v for k, v in geom.items() if not k.startswith("points_")}})
        print(f"Known overlap: {name_a} | retrieved={retrieved}, inliers={geom['inliers']}", flush=True)
    del bank
    print("Retrieving local-feature candidates: DeepCrack -> CFD...", flush=True)
    bank = make_bank(range(n_cfd), features, include_mirrors=True)
    for j in range(n_cfd, len(records)):
        for i in retrieve(bank, features[j]["descriptors"])[:CONFIG["deepcrack_to_cfd_top_k"]]:
            add(i, j, "SIFT_DeepCrack_to_CFD")
        if (j - n_cfd + 1) % 100 == 0:
            print(f"Retrieved DeepCrack queries: {j - n_cfd + 1}/{len(records) - n_cfd}", flush=True)
    del bank
    print(f"Checking {len(candidates):,} unique pairs geometrically...", flush=True)
    rows = []
    for number, ((i, j), reasons) in enumerate(sorted(candidates.items()), 1):
        geom = check_pair(features[i], features[j])
        rows.append({"index_a": i, "index_b": j, "image_a": records[i]["id"],
                     "image_b": records[j]["id"], "comparison": "within_CFD" if j < n_cfd else "CFD_vs_DeepCrack",
                     "deepcrack_split": records[j]["split"] if j >= n_cfd else "",
                     "deepcrack_group": records[j]["group"] if j >= n_cfd else "",
                     "shortlist_reasons": ";".join(sorted(reasons)), **geom})
        if number % 250 == 0 or number == len(candidates):
            print(f"Geometric checks: {number:,}/{len(candidates):,}", flush=True)
    fields = [k for k in rows[0] if not k.startswith("points_")]
    save_csv(output / "geometric_results.csv", rows, fields)
    flagged = [r for r in rows if r["flagged"]]
    save_csv(output / "flagged_pairs.csv", flagged, fields)
    save_csv(output / "review_decisions.csv", [{**r, "decision": "pending", "reason": ""} for r in flagged],
             fields + ["decision", "reason"])
    figure_paths, rendered, flag_count = make_review_figures(rows, records, output)
    control_ok = (len(controls) == 2 and all(c.get("available") and c.get("retrieved_in_top10")
                                            and c.get("strong_candidate") for c in controls))
    summary = {
        "cfd_images": n_cfd, "deepcrack_images": len(records) - n_cfd,
        "all_CFD_pairs_geometrically_checked": n_cfd * (n_cfd - 1) // 2,
        "all_cross_dataset_pairs_thumbnail_screened": n_cfd * (len(records) - n_cfd),
        "cross_dataset_pairs_geometrically_checked": sum(r["comparison"] == "CFD_vs_DeepCrack" for r in rows),
        "total_geometry_checks": len(rows), "flagged_pairs": len(flagged),
        "flagged_within_CFD": sum(r["comparison"] == "within_CFD" for r in flagged),
        "flagged_CFD_vs_DeepCrack": sum(r["comparison"] == "CFD_vs_DeepCrack" for r in flagged),
        "images_with_fewer_than_six_features": empty_features,
        "known_controls_passed": control_ok, "known_controls": controls,
        "flagged_pairs_rendered": min(rendered, flag_count),
        "flagged_pairs_not_rendered": max(0, flag_count - rendered),
        "review_sheets": len(figure_paths), "source_independence_proven": False,
        "visual_review_complete": False, "split_created": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_json(output / "summary.json", summary)
    save_json(output / "audit_config.json", {**CONFIG, "cfd_manifest_sha256": sha256(cfd_manifest_path),
              "deepcrack_manifest_sha256": sha256(deep_manifest_path),
              "thumbnail_transform_order": "identity, CCW90, CCW180, CCW270, left-right mirror then same four rotations"})
    save_json(output / "flagged_inlier_points.json", flagged)
    (output / "READ_ME.txt").write_text(
        "All flagged pairs require visual review. A strong candidate is still not an automatic exclusion.\n"
        "Small coverage can indicate a shared watermark, repeated texture, or a small scene overlap.\n"
        "Related CFD images should stay together in a split after confirmation.\n"
        "CFD images overlapping DeepCrack training/validation must not enter the new test set.\n"
        "Overlaps with any DeepCrack split, including excluded images, are recorded for review.\n"
        "Neither numerical filenames nor absence of flags proves independence of capture location.\n"
        "All within-CFD pairs receive geometry checks; cross-dataset geometry is shortlisted.\n"
        "This screening can miss severe viewpoint changes, small overlaps, and images without distinctive features.\n"
        "No model predictions, test scores, split changes, or automatic image exclusions were produced.\n",
        encoding="utf-8")
    bundle = work / f"cfd_scene_audit_results_{run_id}.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.iterdir()):
            if path.is_file():
                z.write(path, arcname=path.name)
    print("\nSCENE AUDIT READY FOR REVIEW", flush=True)
    for key in ("all_CFD_pairs_geometrically_checked", "all_cross_dataset_pairs_thumbnail_screened",
                "cross_dataset_pairs_geometrically_checked", "flagged_within_CFD", "flagged_CFD_vs_DeepCrack",
                "known_controls_passed", "flagged_pairs_not_rendered"):
        print(f"{key}: {summary[key]}", flush=True)
    if empty_features or not control_ok:
        print("Diagnostics need attention before splitting; include them in your reply.", flush=True)
    print(f"Elapsed: {summary['elapsed_seconds'] / 60:.1f} minutes", flush=True)
    print("SEND THIS ZIP:", bundle, flush=True)
    return summary, bundle


if __name__ == "__main__":
    main()

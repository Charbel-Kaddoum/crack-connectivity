"""Save the reviewed CFD scene groups and a fixed split (no training).

Run in the existing Dataset Extension notebook:
%run "C:/Users/Admin/Desktop/Applied ML/Project/Model Development/CFD_Save_Reviewed_Split.py"

Review applies ONLY to the uploaded audit 20261120T162203_743179Z.
All 51 flags were visually reviewed by the ChatGPT assistant on 2026-11-20,
using the 48 supplied panels plus hash-verified originals for the remaining
three. Warp checkerboards additionally resolved the six weaker CFD pairs.
13 within-CFD links were confirmed; 4 within-CFD flags and 34 cross-dataset
flags were not confirmed. This is not proof of source independence.

Split policy, fixed before model outputs: 60/20/20 by audit group, seed 42.
The 105 groups are ordered by SHA256('42:' + group_id); the first 21 go to
test, the next 21 to validation, and the remaining 63 to training. Unequal
group sizes yield 68/26/23 images. Neither masks nor model scores choose
membership. Images/masks are checked for integrity, not used to select splits.

This saves a new manifest, completed review CSV, group CSV, summary and ZIP.
It does not move images, alter source masks, change DeepCrack splits, or
train/evaluate models. Rerunning preserves an already saved identical split.
"""

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import csv
import hashlib
import io
import json
import zipfile

import numpy as np
from PIL import Image


PROJECT_DIR = Path(r"C:\Users\Admin\Desktop\Applied ML\Project")
AUDIT_RUN = "20261120T162203_743179Z"
SEED = 42
VERSION = "cfd_scene_groups_seed42_v1"
AUDIT_SHA256 = {
    "summary.json": "1bb686a6e5df602225d668ed1ff3cddda75c4c7563528e47432ca0853185384c",
    "audit_config.json": "6d7c0ac94ec0e311bde0b3f3241b34dfb75de838eb5418f7969d95d6679d11c8",
    "image_inventory.csv": "b3da5942ef971464359e8fa97f03d65f43c5f37214781feb1866c3fb9cca66b2",
    "flagged_pairs.csv": "1b00bcb587fe41039c9e849337911138195eabb24a509ee74fcfab503027dcdc",
    "geometric_results.csv": "6bb103b1e1ec86fc9ba4514aa718df244e38b5172d3c32b10f63ab5f6e9e59a3",
    "flagged_inlier_points.json": "4da4800810320bb4ff14dc94076fad67f04bb18fe32c0ef080884235e502cc8e",
}

# Decisions record visual evidence, not an automatic inlier-count rule.
CONFIRMED_LINKS = {
    ("001", "095"): "Same crack bends and pavement landmarks in shifted views.",
    ("004", "008"): "Same curved crack and surface landmarks viewed after rotation.",
    ("012", "013"): "Shared parallel crack section and matching local pavement detail.",
    ("016", "028"): "Same crack junction and pavement marks in rotated overlapping views.",
    ("034", "102"): "Partial overlap at right of 034 and left of 102; crack and texture align in the warp checkerboard.",
    ("038", "103"): "Same crack segment and surface marks after rotation and viewpoint change.",
    ("064", "067"): "Shared portion of the branching crack; also connected through image 115.",
    ("064", "115"): "Same branching crack and surrounding pavement landmarks.",
    ("066", "114"): "Same horizontal crack and adjoining vertical feature in overlapping views.",
    ("067", "115"): "Rotated view of the shared crack segment and pavement marks.",
    ("073", "109"): "Same stepped crack contour and surrounding surface texture.",
    ("075", "077"): "Shared branching crack under rotation and scale change; texture and crack align in the warp checkerboard.",
    ("084", "085"): "Overlapping crack network beside the same worn white road marking.",
}
UNCONFIRMED_CFD = {
    ("002", "094"): "Six matches; different crack layouts. Estimated warp collapses the source and does not align pavement detail.",
    ("005", "008"): "Six matches do not support a shared scene; the estimated warp severely stretches texture and fails to align the crack.",
    ("005", "011"): "Six matches; near-degenerate warp and incompatible local crack/surface detail.",
    ("021", "092"): "Six matches; road marking and crack junction do not align under the estimated warp.",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_audit(work):
    directory = work / "scene_audit" / AUDIT_RUN
    archive = work / f"cfd_scene_audit_results_{AUDIT_RUN}.zip"
    if all((directory / name).is_file() for name in AUDIT_SHA256):
        data = {name: (directory / name).read_bytes() for name in AUDIT_SHA256}
    elif archive.is_file():
        with zipfile.ZipFile(archive) as z:
            data = {name: z.read(name) for name in AUDIT_SHA256}
    else:
        raise FileNotFoundError(f"Reviewed audit not found at {directory} or {archive}")
    for name, expected in AUDIT_SHA256.items():
        require(digest(data[name]) == expected,
                f"Reviewed audit file differs: {name}. Send this error before proceeding.")
    return data


def complete_review(flagged):
    seen = set()
    reviewed = []
    for row in flagged:
        key = (row["image_a"], row["image_b"])
        require(key not in seen, f"Repeated audit flag: {key}")
        seen.add(key)
        if row["comparison"] == "within_CFD":
            pair = tuple(sorted((key[0].split("/")[-1], key[1].split("/")[-1])))
            if pair in CONFIRMED_LINKS:
                decision, reason = "confirmed_scene_overlap", CONFIRMED_LINKS[pair]
                action = "keep_in_same_split"
            else:
                require(pair in UNCONFIRMED_CFD, f"Unreviewed CFD pair: {pair}")
                decision, reason = "overlap_not_confirmed", UNCONFIRMED_CFD[pair]
                action = "no_exclusion_or_group_link"
        else:
            require(row["comparison"] == "CFD_vs_DeepCrack", "Unexpected comparison.")
            require(int(row["inliers"]) == 6, "Cross-dataset evidence differs from the reviewed audit.")
            decision, action = "overlap_not_confirmed", "no_exclusion_or_group_link"
            reason = ("Visual review found incompatible crack layout and/or surface landmarks. "
                      "The six geometric matches did not establish a shared scene. "
                      "This decision does not prove independent acquisition locations.")
        reviewed.append({**row, "decision": decision, "action": action, "reason": reason,
                         "reviewer": "ChatGPT assistant visual review", "review_date": "2026-11-20"})
    counts = Counter(r["decision"] for r in reviewed)
    require(len(reviewed) == 51 and counts["confirmed_scene_overlap"] == 13
            and counts["overlap_not_confirmed"] == 38, "Unexpected review totals.")
    return reviewed


def make_groups(ids):
    parent = {identifier: identifier for identifier in ids}

    def find(identifier):
        while parent[identifier] != identifier:
            parent[identifier] = parent[parent[identifier]]
            identifier = parent[identifier]
        return identifier

    for a, b in CONFIRMED_LINKS:
        require(a in parent and b in parent, "A reviewed image is missing from the eligible pool.")
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    groups = {}
    for identifier in sorted(ids):
        groups.setdefault("CFD_" + find(identifier), []).append(identifier)
    return groups


def assign_groups(groups):
    ordered = sorted(groups, key=lambda group: (digest(f"{SEED}:{group}".encode("utf-8")), group))
    require(len(ordered) == 105, "Unexpected group count; do not silently change the split.")
    return {group: ("test" if rank < 21 else "validation" if rank < 42 else "train")
            for rank, group in enumerate(ordered)}


def print_summary(summary, output, bundle):
    print("\nCFD SPLIT SAVED AND VERIFIED")
    print("Confirmed overlap links: 13 | groups containing multiple images: 11")
    print("Confirmed CFD/DeepCrack overlaps: 0 (not a proof of independence)")
    for split in ("train", "validation", "test"):
        values = summary["split_counts"][split]
        print(f"{split}: {values['images']} images | {values['groups']} audit groups")
    print("Excluded CFD IDs: ['042'] | unlabelled images omitted: 37")
    print("Cross-split group overlap: 0")
    print("Original DeepCrack: train 230 | validation 50 | test 237 | excluded 20")
    print("Available training pool: 230 DeepCrack + 68 CFD = 298 images")
    print("Manifest:", output / "split_manifest_cfd_seed42_audited.json")
    print("SEND THIS ZIP:", bundle)
    print("Ready for the training setup. No models were trained or scored.")


def main(project_dir=PROJECT_DIR):
    project_dir = Path(project_dir)
    work = project_dir / "Dataset Extension"
    prepared_path = work / "prepared" / "cfd_labels24_v1" / "cfd_prepared_manifest.json"
    deep_path = project_dir / "Model Development" / "split_manifest_seed42_audited.json"
    data = read_audit(work)
    audit = json.loads(data["summary.json"])
    audit_config = json.loads(data["audit_config.json"])
    require(audit["known_controls_passed"] and not audit["images_with_fewer_than_six_features"],
            "The audit diagnostics require attention.")
    require(audit["cfd_images"] == 117 and audit["deepcrack_images"] == 537,
            "Unexpected audit inventory.")
    for path, key in ((prepared_path, "cfd_manifest_sha256"), (deep_path, "deepcrack_manifest_sha256")):
        require(path.is_file(), f"Missing manifest: {path}")
        require(file_hash(path) == audit_config[key],
                f"Manifest changed since the reviewed audit: {path}. Send this error.")
    prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
    deep = json.loads(deep_path.read_text(encoding="utf-8"))
    require({split: len(deep[split]) for split in ("train", "validation", "test", "excluded")}
            == {"train": 230, "validation": 50, "test": 237, "excluded": 20}, "DeepCrack counts differ.")
    require(prepared["policy"]["foreground_labels"] == [2, 4]
            and prepared["policy"]["background_labels"] == [1, 3], "Mask policy differs.")
    entries = prepared["eligible"]
    ids = [str(e["id"]) for e in entries]
    require(len(ids) == len(set(ids)) == 117, "Eligible IDs are missing or repeated.")
    require({str(e["id"]) for e in prepared["excluded"]} == {"042"}, "Exclusion list differs.")
    require("042" not in ids and len(prepared["unlabelled_ids"]) == 37, "Eligibility differs.")
    inventory = {r["id"]: r for r in csv_rows(data["image_inventory.csv"])}
    require(set("CFD/" + i for i in ids) == {k for k in inventory if k.startswith("CFD/")},
            "Prepared IDs do not match the reviewed inventory.")
    print("Verifying the 117 CFD source images, source masks, and binary masks...", flush=True)
    for entry in entries:
        for key, hash_key in (("image", "image_sha256"), ("source_mask", "source_mask_sha256"),
                              ("mask", "binary_mask_sha256")):
            path = work / entry[key]
            require(path.is_file(), f"Missing {key}: {path}")
            require(file_hash(path) == entry[hash_key], f"Changed {key}: {entry['id']}")
        require(entry["image_sha256"] == inventory["CFD/" + entry["id"]]["sha256"],
                f"Image differs from scene audit: {entry['id']}")
        with Image.open(work / entry["image"]) as image, Image.open(work / entry["mask"]) as mask:
            require(image.size == mask.size == (480, 320), f"Dimensions differ: {entry['id']}")
            values = set(np.unique(np.asarray(mask)).tolist())
            require(mask.mode == "L" and values <= {0, 255} and 255 in values,
                    f"Binary mask check failed: {entry['id']}")
    reviewed = complete_review(csv_rows(data["flagged_pairs.csv"]))
    groups = make_groups(ids)
    allocation = assign_groups(groups)
    group_for_id = {identifier: group for group, members in groups.items() for identifier in members}
    split_entries = {split: [] for split in ("train", "validation", "test")}
    for entry in sorted(entries, key=lambda e: e["id"]):
        group = group_for_id[entry["id"]]
        split_entries[allocation[group]].append({**entry, "group": group})
    image_sets = {s: {e["id"] for e in es} for s, es in split_entries.items()}
    group_sets = {s: {e["group"] for e in es} for s, es in split_entries.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        require(not image_sets[a] & image_sets[b] and not group_sets[a] & group_sets[b],
                "A related group or image crosses splits.")
    require(set.union(*image_sets.values()) == set(ids), "An eligible image was lost.")
    expected_images = {"train": 68, "validation": 26, "test": 23}
    require({s: len(v) for s, v in split_entries.items()} == expected_images, "Split counts differ.")
    summary = {
        "dataset": "CFD", "version": VERSION, "seed": SEED,
        "eligible_images": 117, "audit_groups": 105,
        "groups_with_multiple_images": 11, "confirmed_overlap_links": 13,
        "reviewed_flags": 51, "confirmed_cross_dataset_overlaps": 0,
        "unconfirmed_within_CFD_flags": 4, "unconfirmed_cross_dataset_flags": 34,
        "split_counts": {s: {"images": len(image_sets[s]), "groups": len(group_sets[s])}
                         for s in split_entries},
        "excluded_ids": ["042"], "unlabelled_images_omitted": 37,
        "cross_split_group_overlap": 0, "source_independence_proven": False,
        "membership_used_masks_or_model_outputs": False,
        "raw_files_and_deepcrack_manifest_unchanged": True,
    }
    manifest = {
        "dataset": "CFD", "version": VERSION, "seed": SEED,
        "path_base": str(work), "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "grouping_rule": "Connected components of 13 visually confirmed scene-overlap links; unlinked images each have a separate audit group.",
        "grouping_limit": "Audit groups do not establish independent acquisition sites or capture sessions.",
        "allocation_rule": "60/20/20 by audit group; SHA256('42:' + group_id) ordering; first 21 test, next 21 validation, remainder training.",
        "policy": prepared["policy"], "source_audit_run": AUDIT_RUN,
        "source_audit_sha256": AUDIT_SHA256,
        "prepared_manifest_sha256": file_hash(prepared_path),
        "deepcrack_manifest_sha256": file_hash(deep_path),
        "reviewer": "ChatGPT assistant visual review, 2026-11-20",
        "scene_groups": groups, **split_entries,
        "excluded": prepared["excluded"], "unlabelled_ids": prepared["unlabelled_ids"],
        "split_status": "Frozen for the dataset-extension experiment",
        "test_use": "Keep model predictions and scores unopened until training/validation choices are fixed.",
        "evaluation_limit": "23 test images in 21 audit groups is a small evaluation sample; acquisition-site independence is unknown.",
    }
    output = work / "splits" / VERSION
    manifest_path = output / "split_manifest_cfd_seed42_audited.json"
    bundle = work / f"{VERSION}_results.zip"
    if output.exists():
        require(manifest_path.is_file() and (output / "manifest.sha256").is_file(),
                f"Incomplete output already exists: {output}. Send this error; do not generate a new random split.")
        require(file_hash(manifest_path) == (output / "manifest.sha256").read_text().strip(),
                "Saved split was edited after creation.")
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        require({k: v for k, v in existing.items() if k != "created_at_utc"}
                == {k: v for k, v in manifest.items() if k != "created_at_utc"},
                "A different saved split exists; it was not overwritten.")
        require(bundle.is_file(), f"Saved split is valid but its results ZIP is missing: {bundle}")
        print("Reusing the identical saved split; membership is unchanged.")
        print_summary(summary, output, bundle)
        return manifest_path
    require(not bundle.exists(), f"An output ZIP already exists: {bundle}; no files overwritten.")
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / "audit_evidence"
    evidence.mkdir()
    for name, content in data.items():
        (evidence / name).write_bytes(content)
    write_json(manifest_path, manifest)
    write_json(output / "split_summary.json", summary)
    write_csv(output / "scene_overlap_review_completed.csv", reviewed, list(reviewed[0]))
    group_rows = [{"group": g, "split": allocation[g], "images": len(members), "ids": ";".join(members)}
                  for g, members in sorted(groups.items())]
    write_csv(output / "scene_groups.csv", group_rows, ["group", "split", "images", "ids"])
    (output / "manifest.sha256").write_text(file_hash(manifest_path) + "\n", encoding="utf-8")
    (output / "README.txt").write_text(
        "CFD extension split, created after the scene-overlap review on 2026-11-20.\n"
        "13 confirmed CFD links form 11 multi-image groups: ten pairs and one triple.\n"
        "Together with 94 singleton groups, these yield 105 audit groups and 117 images.\n"
        "Four other CFD flags and all 34 CFD/DeepCrack flags were not confirmed visually.\n"
        "Review was performed by the ChatGPT assistant, not an independent human panel.\n"
        "The original audit rendered 48/51 flags; the other three were reviewed from hash-matched originals.\n"
        "Weaker CFD matches were also inspected with warp checkerboards.\n"
        "Only image 042 remains excluded for annotation alignment; 37 unlabelled images are not used.\n"
        "Groups are overlap components, not verified independent locations or capture sessions.\n"
        "All within-CFD pairs were geometrically checked; cross-dataset geometry was shortlisted.\n"
        "Screening can miss small overlaps, severe viewpoint changes, or images without distinctive landmarks.\n"
        "Split: 60/20/20 by group with seed 42, yielding train 68/63, validation 26/21, test 23/21 images/groups.\n"
        "No model scores or mask statistics selected membership. Do not reroll based on model results.\n"
        "CFD is available for non-commercial research only; keep the dated source-use evidence.\n"
        "The new test outputs remain reserved until training and validation choices are fixed.\n"
        "The already-seen DeepCrack test is a historical benchmark, not a fresh holdout.\n"
        "The next experiment compares matched extra training on DeepCrack alone versus DeepCrack+CFD training.\n"
        "Source images, prepared masks, original DeepCrack splits, and checkpoints were not modified.\n",
        encoding="utf-8")
    require(file_hash(prepared_path) == audit_config["cfd_manifest_sha256"]
            and file_hash(deep_path) == audit_config["deepcrack_manifest_sha256"],
            "An input manifest changed while this script ran.")
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(output).as_posix())
    print_summary(summary, output, bundle)
    return manifest_path


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Experiment H — Patient-Level Independence & Dataset Leakage Audit.

Audit-only. This script does not train models, change thresholds, modify
checkpoints, rewrite frozen split files, or alter dataset images/masks.

Run from the repository root:
    python Cell_93I_Experiment_H_Patient_Independence_Audit.py

Optional authoritative, pseudonymized mapping:
    python Cell_93I_Experiment_H_Patient_Independence_Audit.py \
        --patient-map path/to/patient_map.csv

Patient-map CSV columns:
    subset,image_id,patient_id

Use globally consistent pseudonymous patient IDs across OTU_2d and OTU_3d.
Never put names, hospital numbers, dates of birth, or other direct identifiers
in the mapping file. The audit writes aggregate overlap counts only.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    from PIL import Image, ExifTags
except Exception:
    Image = None
    ExifTags = None


DATA_ROOT_REL = Path("data/MMOTU")
FROZEN_REL = Path("outputs/blocked_protocol_v1_FROZEN")
OUTPUT_REL = Path("outputs/experiment_h_patient_independence_audit_v1")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
STRUCTURED_METADATA_EXTENSIONS = {
    ".csv", ".json", ".xlsx", ".xls", ".mat", ".xml",
    ".yaml", ".yml", ".tsv", ".dcm", ".dicom",
    ".parquet", ".db", ".sqlite"
}
METADATA_KEYWORDS = (
    "patient", "subject", "case", "clinical", "metadata",
    "accession", "study", "series", "medical", "record"
)
EMBEDDED_METADATA_KEYWORDS = (
    "patient", "subject", "case", "study", "series",
    "accession", "medical", "record", "uniqueid"
)

SUBSET_CONFIG = {
    "OTU_2d": {
        "official_train_file": "train.txt",
        "official_test_file": "val.txt",
        "partitions": {
            "blocked_seg_train": "blocked_seg_train.txt",
            "blocked_seg_val": "blocked_seg_val.txt",
            "blocked_failure_train": "blocked_failure_train.txt",
            "blocked_failure_val": "blocked_failure_val.txt",
            "blocked_policy_calibration": "blocked_policy_calibration.txt",
            "blocked_source_holdout": "blocked_source_holdout.txt",
        },
        "development_partitions": [
            "blocked_seg_train",
            "blocked_seg_val",
            "blocked_failure_train",
            "blocked_failure_val",
            "blocked_policy_calibration",
        ],
        "holdout_partition": "blocked_source_holdout",
        "expected_official_train": 1000,
        "expected_official_test": 469,
    },
    "OTU_3d": {
        "official_train_file": "train.txt",
        "official_test_file": "val.txt",
        "partitions": {
            "blocked_ceus_dev": "blocked_ceus_dev.txt",
            "blocked_ceus_holdout": "blocked_ceus_holdout.txt",
        },
        "development_partitions": ["blocked_ceus_dev"],
        "holdout_partition": "blocked_ceus_holdout",
        "expected_official_train": 70,
        "expected_official_test": 100,
    },
}

KNOWN_LIST_FILENAMES = {
    "train.txt", "val.txt", "trainval.txt",
    "train_cls.txt", "val_cls.txt",
    "place_dataset_here.txt",
}


def normalize_image_id(value):
    value = str(value).strip().replace("\\", "/")
    return Path(value).stem


def read_id_list(path):
    if not path.is_file():
        raise FileNotFoundError("Required split file is missing: {}".format(path))
    values = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        values.append(normalize_image_id(entry.split()[0]))
    if not values:
        raise ValueError("Split file is empty: {}".format(path))
    return values


def read_csv_rows(path):
    if not path.is_file():
        raise FileNotFoundError("Required CSV file is missing: {}".format(path))
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_file_index(folder, masks=False):
    if not folder.is_dir():
        raise FileNotFoundError("Missing image folder: {}".format(folder))
    index = {}
    duplicate_stems = []
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        stem = path.stem.lower()
        if masks:
            if stem.endswith("_binary_binary"):
                continue
            if not stem.endswith("_binary"):
                continue
            stem = stem[:-7]
        if stem in index:
            duplicate_stems.append(stem)
        else:
            index[stem] = path
    if duplicate_stems:
        raise ValueError(
            "Duplicate file stems in {}: {}".format(
                folder, sorted(set(duplicate_stems))[:10]
            )
        )
    return index


def normalize_subset(value):
    value = str(value).strip()
    lower = value.lower()
    if lower in {"otu_2d", "2d", "bmode", "b-mode"}:
        return "OTU_2d"
    if lower in {"otu_3d", "otu_ceus", "ceus", "ce-us"}:
        return "OTU_3d"
    return value


def inventory_metadata_files(data_root):
    rows = []
    for path in sorted(data_root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            continue
        name = path.name.lower()
        if name in KNOWN_LIST_FILENAMES:
            category = "split_or_class_list_or_placeholder"
        elif (
            path.suffix.lower() in STRUCTURED_METADATA_EXTENSIONS
            or any(keyword in name for keyword in METADATA_KEYWORDS)
        ):
            category = "metadata_candidate"
        else:
            category = "other_non_image_file"
        rows.append({
            "relative_path": str(path.relative_to(data_root)).replace("\\", "/"),
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "category": category,
        })
    return rows


def scan_embedded_metadata(data_root, skip_scan=False):
    if skip_scan:
        return {
            "status": "SKIPPED_BY_USER",
            "files_scanned": 0,
            "files_with_metadata": 0,
            "files_with_patient_related_keys": 0,
            "scan_errors": 0,
        }, []

    if Image is None:
        return {
            "status": "PILLOW_NOT_AVAILABLE",
            "files_scanned": 0,
            "files_with_metadata": 0,
            "files_with_patient_related_keys": 0,
            "scan_errors": 0,
        }, []

    scanned = 0
    with_metadata = 0
    errors = 0
    hits = []

    for subset in SUBSET_CONFIG:
        subset_dir = data_root / subset
        for folder_name in ("images", "annotations"):
            folder = subset_dir / folder_name
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                scanned += 1
                try:
                    with Image.open(path) as image:
                        metadata_keys = set(str(key) for key in image.info.keys())
                        try:
                            exif = image.getexif()
                        except Exception:
                            exif = {}
                        if exif and ExifTags is not None:
                            for tag_id in exif.keys():
                                metadata_keys.add(
                                    str(ExifTags.TAGS.get(tag_id, tag_id))
                                )
                        if metadata_keys:
                            with_metadata += 1
                        related = sorted(
                            key for key in metadata_keys
                            if any(token in key.lower() for token in EMBEDDED_METADATA_KEYWORDS)
                        )
                        if related:
                            hits.append({
                                "subset": subset,
                                "folder": folder_name,
                                "filename": path.name,
                                "metadata_key_names_only": ";".join(related),
                            })
                except Exception:
                    errors += 1

    return {
        "status": "COMPLETED",
        "files_scanned": scanned,
        "files_with_metadata": with_metadata,
        "files_with_patient_related_keys": len(hits),
        "scan_errors": errors,
    }, hits


def verify_protocol_checksums(frozen_dir):
    checksum_path = frozen_dir / "protocol_checksums.csv"
    rows = read_csv_rows(checksum_path)
    results = []
    for row in rows:
        relative = row.get("file", "").strip()
        expected = row.get("sha256", "").strip().lower()
        path = frozen_dir / relative
        if not path.is_file():
            status = "MISSING_FILE"
            actual = ""
        else:
            actual = sha256_file(path)
            status = "PASS" if actual == expected else "HASH_MISMATCH"
        results.append({
            "file": relative,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "status": status,
        })
    return results


def verify_dataset_file_hashes(data_root, manifest_rows):
    indexes = {}
    for subset in SUBSET_CONFIG:
        subset_dir = data_root / subset
        indexes[subset] = {
            "images": build_file_index(subset_dir / "images", masks=False),
            "masks": build_file_index(subset_dir / "annotations", masks=True),
        }

    results = []
    for row in manifest_rows:
        subset = normalize_subset(row.get("subset", ""))
        image_id = normalize_image_id(row.get("image_id", ""))
        if subset not in indexes:
            results.append({
                "subset": subset, "image_id": image_id,
                "file_kind": "image_and_mask", "expected_sha256": "",
                "actual_sha256": "", "status": "UNKNOWN_SUBSET",
            })
            continue

        for kind, column, index_name in (
            ("image", "image_sha256", "images"),
            ("mask", "mask_sha256", "masks"),
        ):
            path = indexes[subset][index_name].get(image_id.lower())
            expected = str(row.get(column, "")).strip().lower()
            if path is None:
                actual = ""
                status = "MISSING_FILE"
            else:
                actual = sha256_file(path)
                status = "PASS" if expected and actual == expected else (
                    "MISSING_EXPECTED_HASH" if not expected else "HASH_MISMATCH"
                )
            results.append({
                "subset": subset,
                "image_id": image_id,
                "file_kind": kind,
                "expected_sha256": expected,
                "actual_sha256": actual,
                "status": status,
            })
    return results


def make_patient_template(original_splits):
    rows = []
    for subset, split_data in original_splits.items():
        for split_name, ids in (
            ("official_train", split_data["official_train"]),
            ("official_test", split_data["official_test"]),
        ):
            for image_id in sorted(ids):
                rows.append({
                    "subset": subset,
                    "image_id": image_id,
                    "official_split": split_name,
                    "patient_id": "",
                })
    return rows


def load_patient_mapping(path):
    rows = read_csv_rows(path)
    if not rows:
        raise ValueError("Patient mapping CSV is empty: {}".format(path))
    fields = set(rows[0].keys())
    required = {"subset", "image_id", "patient_id"}
    missing = required - fields
    if missing:
        raise ValueError(
            "Patient mapping must contain columns: subset,image_id,patient_id. "
            "Missing: {}".format(sorted(missing))
        )

    mapping = {}
    duplicate_keys = []
    for row in rows:
        subset = normalize_subset(row.get("subset", ""))
        image_id = normalize_image_id(row.get("image_id", ""))
        patient_id = str(row.get("patient_id", "")).strip()
        if not patient_id or patient_id.lower() in {"nan", "none", "null"}:
            continue
        key = (subset, image_id)
        if key in mapping:
            duplicate_keys.append(key)
        else:
            mapping[key] = patient_id

    if duplicate_keys:
        raise ValueError(
            "Duplicate subset/image_id rows in patient mapping: {}".format(
                duplicate_keys[:10]
            )
        )
    return mapping


def compare_patient_groups(name, keys_a, keys_b, mapping):
    keys_a = set(keys_a)
    keys_b = set(keys_b)
    missing_a = sum(key not in mapping for key in keys_a)
    missing_b = sum(key not in mapping for key in keys_b)
    patients_a = {mapping[key] for key in keys_a if key in mapping}
    patients_b = {mapping[key] for key in keys_b if key in mapping}
    overlap = patients_a & patients_b
    if missing_a or missing_b:
        status = "UNVERIFIED_INCOMPLETE_MAPPING"
    elif overlap:
        status = "OVERLAP_DETECTED"
    else:
        status = "NO_OVERLAP_IN_SUPPLIED_MAPPING"
    return {
        "comparison": name,
        "images_a": len(keys_a),
        "images_b": len(keys_b),
        "mapped_images_a": len(keys_a) - missing_a,
        "mapped_images_b": len(keys_b) - missing_b,
        "missing_mapping_a": missing_a,
        "missing_mapping_b": missing_b,
        "unique_patients_a": len(patients_a),
        "unique_patients_b": len(patients_b),
        "shared_patient_count": len(overlap),
        "status": status,
    }


def audit_patient_overlap(original_splits, custom_sets, mapping):
    rows = []

    official_train_keys = set()
    official_test_keys = set()
    for subset, data in original_splits.items():
        official_train_keys |= {(subset, image_id) for image_id in data["official_train"]}
        official_test_keys |= {(subset, image_id) for image_id in data["official_test"]}

        rows.append(compare_patient_groups(
            "{} official train vs official test".format(subset),
            {(subset, image_id) for image_id in data["official_train"]},
            {(subset, image_id) for image_id in data["official_test"]},
            mapping,
        ))

        config = SUBSET_CONFIG[subset]
        dev_ids = set()
        for partition in config["development_partitions"]:
            dev_ids |= custom_sets[subset][partition]
        holdout_ids = custom_sets[subset][config["holdout_partition"]]
        rows.append(compare_patient_groups(
            "{} custom development vs custom holdout".format(subset),
            {(subset, image_id) for image_id in dev_ids},
            {(subset, image_id) for image_id in holdout_ids},
            mapping,
        ))

        partition_names = list(custom_sets[subset])
        for i, partition_a in enumerate(partition_names):
            for partition_b in partition_names[i + 1:]:
                rows.append(compare_patient_groups(
                    "{} {} vs {}".format(subset, partition_a, partition_b),
                    {(subset, image_id) for image_id in custom_sets[subset][partition_a]},
                    {(subset, image_id) for image_id in custom_sets[subset][partition_b]},
                    mapping,
                ))

    rows.append(compare_patient_groups(
        "Combined official train vs combined official test",
        official_train_keys,
        official_test_keys,
        mapping,
    ))

    bmode_dev = set()
    for partition in SUBSET_CONFIG["OTU_2d"]["development_partitions"]:
        bmode_dev |= custom_sets["OTU_2d"][partition]
    ceus_holdout = custom_sets["OTU_3d"]["blocked_ceus_holdout"]
    rows.append(compare_patient_groups(
        "Custom B-mode development vs custom CEUS holdout (cross-modality)",
        {("OTU_2d", image_id) for image_id in bmode_dev},
        {("OTU_3d", image_id) for image_id in ceus_holdout},
        mapping,
    ))

    all_keys = official_train_keys | official_test_keys
    missing_total = sum(key not in mapping for key in all_keys)
    unexpected_mapping_rows = len(set(mapping) - all_keys)
    overlap_found = any(row["shared_patient_count"] > 0 for row in rows)
    if unexpected_mapping_rows:
        status = "UNVERIFIED_MAPPING_CONTAINS_UNKNOWN_IMAGES"
    elif missing_total:
        status = "UNVERIFIED_INCOMPLETE_MAPPING"
    elif overlap_found:
        status = "OVERLAP_DETECTED"
    else:
        status = "NO_OVERLAP_IN_SUPPLIED_MAPPING"

    return rows, {
        "status": status,
        "mapping_rows_with_patient_id": len(mapping),
        "dataset_images": len(all_keys),
        "images_missing_mapping": missing_total,
        "unexpected_mapping_rows": unexpected_mapping_rows,
        "mapping_complete": missing_total == 0 and unexpected_mapping_rows == 0,
        "patient_ids_written_to_outputs": False,
    }


def run_audit(project_root, patient_map_path=None, skip_embedded_metadata=False, output_dir=None):
    project_root = Path(project_root).resolve()
    data_root = project_root / DATA_ROOT_REL
    frozen_dir = project_root / FROZEN_REL
    if not data_root.is_dir():
        raise FileNotFoundError("Dataset folder not found: {}".format(data_root))
    if not frozen_dir.is_dir():
        raise FileNotFoundError("Frozen protocol folder not found: {}".format(frozen_dir))

    if output_dir is None:
        output_dir = project_root / OUTPUT_REL
    else:
        output_dir = Path(output_dir)
        if not output_dir.is_absolute():
            output_dir = project_root / output_dir
    if output_dir.exists():
        raise FileExistsError(
            "Output folder already exists: {}\n"
            "Review it first; do not overwrite a previous audit. "
            "Use --output-dir for a new version if a rerun is intentional.".format(output_dir)
        )

    original_splits = {}
    custom_sets = {}
    partition_membership_rows = []
    pairwise_overlap_rows = []
    partition_integrity = []
    manifest_path = frozen_dir / "full_partition_manifest.csv"
    manifest_rows = read_csv_rows(manifest_path)

    for subset, config in SUBSET_CONFIG.items():
        subset_dir = data_root / subset
        official_train_list = read_id_list(subset_dir / config["official_train_file"])
        official_test_list = read_id_list(subset_dir / config["official_test_file"])
        official_train = set(official_train_list)
        official_test = set(official_test_list)

        original_splits[subset] = {
            "official_train": official_train,
            "official_test": official_test,
            "official_train_duplicates": len(official_train_list) - len(official_train),
            "official_test_duplicates": len(official_test_list) - len(official_test),
        }

        custom_sets[subset] = {}
        for partition, filename in config["partitions"].items():
            ids_list = read_id_list(frozen_dir / filename)
            custom_sets[subset][partition] = set(ids_list)
            partition_membership_rows.append({
                "subset": subset,
                "partition": partition,
                "images": len(ids_list),
                "duplicate_ids_in_file": len(ids_list) - len(set(ids_list)),
                "from_official_train": len(set(ids_list) & official_train),
                "from_official_test": len(set(ids_list) & official_test),
                "not_in_original_splits": len(set(ids_list) - (official_train | official_test)),
            })

        partitions = list(custom_sets[subset].items())
        for i, (name_a, ids_a) in enumerate(partitions):
            for name_b, ids_b in partitions[i + 1:]:
                pairwise_overlap_rows.append({
                    "subset": subset,
                    "partition_a": name_a,
                    "partition_b": name_b,
                    "shared_image_ids": len(ids_a & ids_b),
                })

        custom_union = set().union(*custom_sets[subset].values())
        original_union = official_train | official_test
        duplicate_across_partitions = sum(len(ids) for ids in custom_sets[subset].values()) - len(custom_union)
        expected_train = config["expected_official_train"]
        expected_test = config["expected_official_test"]
        custom_file_duplicates = 0
        for filename in config["partitions"].values():
            ids_in_file = read_id_list(frozen_dir / filename)
            custom_file_duplicates += len(ids_in_file) - len(set(ids_in_file))
        partition_integrity.append({
            "subset": subset,
            "official_train_images": len(official_train),
            "expected_official_train_images": expected_train,
            "official_train_count_matches_expected": len(official_train) == expected_train,
            "official_test_images": len(official_test),
            "expected_official_test_images": expected_test,
            "official_test_count_matches_expected": len(official_test) == expected_test,
            "official_train_duplicates": original_splits[subset]["official_train_duplicates"],
            "official_test_duplicates": original_splits[subset]["official_test_duplicates"],
            "custom_partition_union_images": len(custom_union),
            "expected_union_images": len(original_union),
            "missing_from_custom_partitions": len(original_union - custom_union),
            "unexpected_custom_ids": len(custom_union - original_union),
            "duplicate_memberships_across_partitions": duplicate_across_partitions,
            "duplicate_ids_inside_partition_files": custom_file_duplicates,
            "official_train_test_image_overlap": len(official_train & official_test),
            "custom_union_matches_original_union": custom_union == original_union,
            "custom_partitions_image_disjoint": (
                duplicate_across_partitions == 0 and custom_file_duplicates == 0
            ),
        })

        dev_ids = set()
        for name in config["development_partitions"]:
            dev_ids |= custom_sets[subset][name]
        holdout_ids = custom_sets[subset][config["holdout_partition"]]
        partition_membership_rows.append({
            "subset": subset,
            "partition": "AGGREGATED_DEVELOPMENT",
            "images": len(dev_ids),
            "duplicate_ids_in_file": 0,
            "from_official_train": len(dev_ids & official_train),
            "from_official_test": len(dev_ids & official_test),
            "not_in_original_splits": len(dev_ids - original_union),
        })
        partition_membership_rows.append({
            "subset": subset,
            "partition": "AGGREGATED_HOLDOUT",
            "images": len(holdout_ids),
            "duplicate_ids_in_file": 0,
            "from_official_train": len(holdout_ids & official_train),
            "from_official_test": len(holdout_ids & official_test),
            "not_in_original_splits": len(holdout_ids - original_union),
        })

    # Confirm that each frozen partition file matches the final_partition column.
    manifest_assignment = defaultdict(set)
    manifest_duplicates = Counter()
    for row in manifest_rows:
        key = (normalize_subset(row.get("subset", "")), normalize_image_id(row.get("image_id", "")))
        partition = row.get("final_partition", "").strip()
        manifest_assignment[(key[0], partition)].add(key[1])
        manifest_duplicates[key] += 1

    manifest_partition_mismatches = []
    for subset, partitions in custom_sets.items():
        for partition, ids in partitions.items():
            manifest_ids = manifest_assignment.get((subset, partition), set())
            manifest_partition_mismatches.append({
                "subset": subset,
                "partition": partition,
                "split_file_images": len(ids),
                "manifest_images": len(manifest_ids),
                "symmetric_difference": len(ids ^ manifest_ids),
                "status": "PASS" if ids == manifest_ids else "MISMATCH",
            })

    block_partitions = defaultdict(set)
    for row in manifest_rows:
        subset = normalize_subset(row.get("subset", ""))
        block_id = row.get("updated_block_id", "").strip()
        partition = row.get("final_partition", "").strip()
        if block_id and partition:
            block_partitions[(subset, block_id)].add(partition)

    block_rows = []
    for (subset, block_id), partitions in sorted(block_partitions.items()):
        block_rows.append({
            "subset": subset,
            "updated_block_id": block_id,
            "partition_count": len(partitions),
            "partitions": ";".join(sorted(partitions)),
            "cross_partition_block": len(partitions) > 1,
        })

    protocol_checksum_rows = verify_protocol_checksums(frozen_dir)
    dataset_hash_rows = verify_dataset_file_hashes(data_root, manifest_rows)
    metadata_rows = inventory_metadata_files(data_root)
    embedded_metadata_summary, embedded_metadata_hits = scan_embedded_metadata(
        data_root, skip_scan=skip_embedded_metadata
    )

    if patient_map_path is not None:
        patient_map_path = Path(patient_map_path)
        if not patient_map_path.is_absolute():
            patient_map_path = project_root / patient_map_path
        patient_mapping = load_patient_mapping(patient_map_path)
        patient_overlap_rows, patient_summary = audit_patient_overlap(
            original_splits, custom_sets, patient_mapping
        )
    else:
        patient_overlap_rows = []
        patient_summary = {
            "status": "UNVERIFIED_NO_PATIENT_MAPPING",
            "mapping_rows_with_patient_id": 0,
            "dataset_images": sum(
                len(data["official_train"] | data["official_test"])
                for data in original_splits.values()
            ),
            "images_missing_mapping": sum(
                len(data["official_train"] | data["official_test"])
                for data in original_splits.values()
            ),
            "mapping_complete": False,
            "patient_ids_written_to_outputs": False,
        }
        for subset, config in SUBSET_CONFIG.items():
            patient_overlap_rows.append({
                "comparison": "{} patient-level comparisons".format(subset),
                "images_a": "",
                "images_b": "",
                "mapped_images_a": 0,
                "mapped_images_b": 0,
                "missing_mapping_a": "",
                "missing_mapping_b": "",
                "unique_patients_a": "",
                "unique_patients_b": "",
                "shared_patient_count": "",
                "status": "UNVERIFIED_NO_PATIENT_MAPPING",
            })

    template_rows = make_patient_template(original_splits)

    # The upstream names val.txt, but the original MMOTU paper describes these
    # lists as the official testing partitions. Preserve that distinction.
    membership_lookup = {
        (row["subset"], row["partition"]): row
        for row in partition_membership_rows
    }
    summary = {
        "experiment": "H — Patient-Level Independence & Dataset Leakage Audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "patient_level_status": patient_summary["status"],
        "patient_level_summary": patient_summary,
        "metadata_inventory": {
            "non_image_files_in_dataset_folder": len(metadata_rows),
            "metadata_candidate_files": sum(
                row["category"] == "metadata_candidate" for row in metadata_rows
            ),
            "embedded_metadata_scan": embedded_metadata_summary,
        },
        "protocol_checksums": {
            "files_checked": len(protocol_checksum_rows),
            "failures": sum(row["status"] != "PASS" for row in protocol_checksum_rows),
        },
        "dataset_file_hashes": {
            "files_checked": len(dataset_hash_rows),
            "failures": sum(row["status"] != "PASS" for row in dataset_hash_rows),
        },
        "manifest": {
            "rows": len(manifest_rows),
            "duplicate_subset_image_rows": sum(
                count > 1 for count in manifest_duplicates.values()
            ),
            "split_file_manifest_mismatches": sum(
                row["status"] != "PASS" for row in manifest_partition_mismatches
            ),
            "updated_blocks_checked": len(block_rows),
            "cross_partition_updated_blocks": sum(
                row["cross_partition_block"] for row in block_rows
            ),
        },
        "partition_integrity": partition_integrity,
        "interpretation": {
            "original_train_test_patient_independence": (
                "Reported by the original MMOTU authors; not independently "
                "reconstructed from public patient identifiers."
            ),
            "current_custom_partition_patient_independence": (
                "Unverified without an authoritative image-to-patient mapping."
            ),
            "similarity_blocks_are_patient_groups": False,
        },
        "changes_made": {
            "models_trained": False,
            "checkpoints_modified": False,
            "thresholds_changed": False,
            "frozen_splits_modified": False,
            "dataset_images_or_masks_modified": False,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(
        output_dir / "partition_membership.csv",
        ["subset", "partition", "images", "duplicate_ids_in_file",
         "from_official_train", "from_official_test", "not_in_original_splits"],
        partition_membership_rows,
    )
    write_csv(
        output_dir / "pairwise_image_overlap.csv",
        ["subset", "partition_a", "partition_b", "shared_image_ids"],
        pairwise_overlap_rows,
    )
    write_csv(
        output_dir / "partition_integrity.csv",
        list(partition_integrity[0].keys()) if partition_integrity else [],
        partition_integrity,
    )
    write_csv(
        output_dir / "manifest_partition_verification.csv",
        ["subset", "partition", "split_file_images", "manifest_images",
         "symmetric_difference", "status"],
        manifest_partition_mismatches,
    )
    write_csv(
        output_dir / "similarity_block_partition_audit.csv",
        ["subset", "updated_block_id", "partition_count", "partitions",
         "cross_partition_block"],
        block_rows,
    )
    write_csv(
        output_dir / "protocol_checksum_verification.csv",
        ["file", "expected_sha256", "actual_sha256", "status"],
        protocol_checksum_rows,
    )
    write_csv(
        output_dir / "dataset_file_hash_verification.csv",
        ["subset", "image_id", "file_kind", "expected_sha256",
         "actual_sha256", "status"],
        dataset_hash_rows,
    )
    write_csv(
        output_dir / "metadata_inventory.csv",
        ["relative_path", "extension", "size_bytes", "category"],
        metadata_rows,
    )
    write_csv(
        output_dir / "embedded_metadata_hits.csv",
        ["subset", "folder", "filename", "metadata_key_names_only"],
        embedded_metadata_hits,
    )
    write_csv(
        output_dir / "patient_overlap_audit.csv",
        ["comparison", "images_a", "images_b", "mapped_images_a",
         "mapped_images_b", "missing_mapping_a", "missing_mapping_b",
         "unique_patients_a", "unique_patients_b", "shared_patient_count", "status"],
        patient_overlap_rows,
    )
    write_csv(
        output_dir / "patient_mapping_template.csv",
        ["subset", "image_id", "official_split", "patient_id"],
        template_rows,
    )

    summary_path = output_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Experiment H — Patient-Level Independence & Dataset Leakage Audit",
        "",
        "## Audit outcome",
        "",
        "- Patient-level status: **{}**".format(patient_summary["status"]),
        "- Models trained: No",
        "- Checkpoints modified: No",
        "- Thresholds changed: No",
        "- Frozen split files modified: No",
        "- Dataset images or masks modified: No",
        "",
        "## Original MMOTU split versus current frozen partitions",
        "",
        "The original dataset files use train.txt and val.txt. The original MMOTU paper describes these as its training and testing sets; this report therefore calls val.txt the **official test partition**, not an internal validation set.",
        "",
        "| Modality / partition | Images | From official train | From official test |",
        "|---|---:|---:|---:|",
    ]

    for subset in SUBSET_CONFIG:
        for name in (
            "AGGREGATED_DEVELOPMENT",
            "AGGREGATED_HOLDOUT",
        ):
            row = membership_lookup[(subset, name)]
            label = "B-mode" if subset == "OTU_2d" else "CEUS"
            label += " development" if name == "AGGREGATED_DEVELOPMENT" else " holdout"
            lines.append(
                "| {} | {} | {} | {} |".format(
                    label, row["images"], row["from_official_train"],
                    row["from_official_test"]
                )
            )

    lines += [
        "",
        "## Image-level and similarity-block checks",
        "",
        "- Custom image-ID partition overlaps: {}".format(
            sum(row["shared_image_ids"] for row in pairwise_overlap_rows)
        ),
        "- Custom partition/manifest mismatches: {}".format(
            summary["manifest"]["split_file_manifest_mismatches"]
        ),
        "- Updated similarity blocks crossing final partitions: {}".format(
            summary["manifest"]["cross_partition_updated_blocks"]
        ),
        "- Frozen protocol checksum failures: {}".format(
            summary["protocol_checksums"]["failures"]
        ),
        "- Dataset image/mask hash failures: {}".format(
            summary["dataset_file_hashes"]["failures"]
        ),
        "",
        "A zero image overlap or zero cross-partition similarity-block count is not proof of patient-level independence.",
        "",
        "## Patient metadata availability",
        "",
        "- Structured metadata candidates under data/MMOTU: {}".format(
            summary["metadata_inventory"]["metadata_candidate_files"]
        ),
        "- Original train/test image counts match the paper's reported counts: {}".format(
            all(
                row["official_train_count_matches_expected"]
                and row["official_test_count_matches_expected"]
                for row in partition_integrity
            )
        ),
        "- Embedded metadata scan: {}".format(embedded_metadata_summary["status"]),
        "- Files scanned for EXIF/PNG metadata keys: {}".format(
            embedded_metadata_summary["files_scanned"]
        ),
        "- Files with patient-related metadata key names: {}".format(
            embedded_metadata_summary["files_with_patient_related_keys"]
        ),
        "- OCR of text burned into image pixels: **Not performed**.",
        "",
        "The public image package does not provide an authoritative image-to-patient mapping in its split files. The optional patient mapping template is intentionally blank. Fill it only from an authorized mapping supplied by the dataset custodian; do not infer patient identity from image numbers or visual similarity.",
        "",
        "## Interpretation",
        "",
        "The original MMOTU authors report that the original training and testing partitions were separated by patient. They also explain that each patient can contribute multiple scans and that they removed private information from the released images. See the original paper: https://arxiv.org/abs/2207.06799",
        "",
        "A later TMLR study reports that patient information was removed from the public MMOTU release and that patient overlap cannot be guaranteed when creating a new internal training/validation split from the released images: https://openreview.net/pdf/a5c04ca2e6e20d95e873da4e9e89a0b277a455e5.pdf",
        "",
        "Our current custom partitions reassign images across the original train/test boundary. Consequently, the original authors' patient-independence guarantee cannot be inherited by the current custom holdout. Similarity blocks are heuristic image groups, not confirmed patient groups.",
        "",
        "## Recommended methodological correction",
        "",
        "1. Preserve the current frozen protocol and its outputs as an image-level, similarity-blocked analysis; do not relabel it as patient-independent.",
        "2. For a patient-disjoint final evaluation, construct a new protocol that keeps the original official training pool for all model development and keeps the original official test pool untouched until final evaluation.",
        "3. If strict patient-level separation is required between training and internal validation, request an authoritative pseudonymized image-to-patient mapping from the dataset custodian. Without it, label that internal split as image-level and patient independence as unverified.",
        "4. Because the current training/development partitions include images from the original official test pool, models for the corrected protocol must be trained from scratch without those official test images.",
        "",
        "## Output files",
        "",
        "- audit_summary.json",
        "- partition_membership.csv",
        "- pairwise_image_overlap.csv",
        "- partition_integrity.csv",
        "- manifest_partition_verification.csv",
        "- similarity_block_partition_audit.csv",
        "- protocol_checksum_verification.csv",
        "- dataset_file_hash_verification.csv",
        "- metadata_inventory.csv",
        "- embedded_metadata_hits.csv",
        "- patient_overlap_audit.csv",
        "- patient_mapping_template.csv",
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=" * 72)
    print("EXPERIMENT H — PATIENT-LEVEL INDEPENDENCE AUDIT")
    print("=" * 72)
    print("Patient-level status:", patient_summary["status"])
    print("Structured metadata candidates:", summary["metadata_inventory"]["metadata_candidate_files"])
    print("Protocol checksum failures:", summary["protocol_checksums"]["failures"])
    print("Dataset file hash failures:", summary["dataset_file_hashes"]["failures"])
    print("Cross-partition similarity blocks:", summary["manifest"]["cross_partition_updated_blocks"])
    print("Saved:", output_dir)
    print("Report:", output_dir / "report.md")
    return output_dir, summary


def main():
    parser = argparse.ArgumentParser(
        description="Audit patient-level independence without changing project artifacts."
    )
    parser.add_argument(
        "--project-root",
        default=str(Path(__file__).resolve().parent),
        help="Repository root (default: folder containing this script).",
    )
    parser.add_argument(
        "--patient-map",
        default=None,
        help="Optional authoritative pseudonymized CSV: subset,image_id,patient_id.",
    )
    parser.add_argument(
        "--skip-embedded-metadata",
        action="store_true",
        help="Skip EXIF/PNG metadata-key inspection.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional new output directory. Existing directories are never overwritten.",
    )
    args = parser.parse_args()

    run_audit(
        project_root=args.project_root,
        patient_map_path=args.patient_map,
        skip_embedded_metadata=args.skip_embedded_metadata,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

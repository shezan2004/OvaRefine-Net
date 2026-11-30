#!/usr/bin/env python
"""
Experiment H — Processed-Tensor Hash Reverification (read-only).

Cell 70 stores SHA-256 hashes of preprocessed tensors. Experiment H v1
compared those tensor hashes against SHA-256 hashes of raw JPEG/PNG bytes.
Those are different representations and must be checked separately.

This script:
1. Recreates image/mask tensors with the project's src.data.MMOTUDataset
   using image_size=256 and augment=False.
2. Compares the reproduced tensor hashes with Cell 70's image_hash_manifest.csv.
3. Separately compares current raw-file hashes with the raw-file hashes
   recorded in the previous Experiment H dataset_file_hash_verification.csv.
4. Writes a new output directory; it does not overwrite Experiment H v1.

No model training, inference, checkpoint changes, split changes, or dataset
writes are performed.

Run from the project root:
    python Cell_93J_Experiment_H_Processed_Tensor_Hash_Reverification.py
"""

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_id(value):
    value = str(value).strip().replace("\\", "/")
    return Path(value).stem.lower()


def normalize_subset(value):
    value = str(value).strip().lower()
    if value in {"otu_2d", "2d", "bmode", "b-mode"}:
        return "OTU_2d"
    if value in {"otu_3d", "otu_ceus", "ceus", "ce-us"}:
        return "OTU_3d"
    return str(value).strip()


def sha256_array(array):
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Reverify Cell 70 processed-tensor hashes without training."
    )
    parser.add_argument(
        "--project-root",
        default=str(Path(__file__).resolve().parent),
        help="Project root containing src/, data/, and outputs/.",
    )
    parser.add_argument(
        "--manifest",
        default="outputs/dataset_integrity_audit/image_hash_manifest.csv",
        help="Cell 70 image_hash_manifest.csv path.",
    )
    parser.add_argument(
        "--legacy-audit-csv",
        default=(
            "outputs/experiment_h_patient_independence_audit_v1/"
            "dataset_file_hash_verification.csv"
        ),
        help="Previous Experiment H CSV containing raw-file hashes.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/experiment_h_hash_reverification_v2",
        help="New output directory; existing directories are never overwritten.",
    )
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    data_root = project_root / "data" / "MMOTU"
    manifest_path = resolve_path(project_root, args.manifest)
    legacy_path = resolve_path(project_root, args.legacy_audit_csv)
    output_dir = resolve_path(project_root, args.output_dir)

    if not project_root.is_dir():
        raise FileNotFoundError(f"Project root not found: {project_root}")
    if not data_root.is_dir():
        raise FileNotFoundError(f"MMOTU dataset folder not found: {data_root}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cell 70 manifest not found: {manifest_path}")
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}\n"
            "Nothing was overwritten. Choose a new --output-dir."
        )

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # Use the project's actual data loader, not a reimplementation.
    from src.data import MMOTUDataset

    manifest = pd.read_csv(
        manifest_path,
        dtype={"image_id": str, "subset": str},
    )
    required = {"subset", "image_id", "image_sha256", "mask_sha256"}
    missing_columns = required - set(manifest.columns)
    if missing_columns:
        raise ValueError(
            f"Manifest missing required columns: {sorted(missing_columns)}"
        )

    manifest["subset_norm"] = manifest["subset"].map(normalize_subset)
    manifest["image_id_norm"] = manifest["image_id"].map(normalize_id)

    duplicate_manifest = manifest.duplicated(
        ["subset_norm", "image_id_norm"], keep=False
    )
    if duplicate_manifest.any():
        examples = manifest.loc[
            duplicate_manifest, ["subset", "image_id"]
        ].head(10).to_dict("records")
        raise ValueError(
            "Duplicate subset/image_id keys in Cell 70 manifest. "
            f"Examples: {examples}"
        )

    manifest_lookup = {
        (row["subset_norm"], row["image_id_norm"]): row
        for _, row in manifest.iterrows()
    }

    # The prior H CSV's actual_sha256 values are raw-file hashes because
    # the H script called sha256_file(path). They are NOT tensor hashes.
    legacy_lookup = {}
    legacy_available = legacy_path.is_file()
    if legacy_available:
        legacy = pd.read_csv(
            legacy_path,
            dtype={
                "subset": str,
                "image_id": str,
                "file_kind": str,
                "actual_sha256": str,
            },
        ).fillna("")
        legacy_required = {"subset", "image_id", "file_kind", "actual_sha256"}
        missing_legacy_columns = legacy_required - set(legacy.columns)
        if missing_legacy_columns:
            raise ValueError(
                "Previous Experiment H CSV missing columns: "
                f"{sorted(missing_legacy_columns)}"
            )
        for _, row in legacy.iterrows():
            key = (
                normalize_subset(row["subset"]),
                normalize_id(row["image_id"]),
                str(row["file_kind"]).strip().lower(),
            )
            if key in legacy_lookup:
                raise ValueError(f"Duplicate key in previous audit CSV: {key}")
            legacy_lookup[key] = str(row["actual_sha256"]).strip().lower()

    tensor_rows = []
    raw_rows = []
    loaded_keys = set()
    duplicate_loaded_keys = []

    # Iterate original MMOTU train.txt and val.txt only to load every image
    # through the same deterministic MMOTUDataset preprocessing. The
    # loaded_from_split_file column records the list used; it is not used
    # to reassign or alter any frozen research partition.
    for subset in ("OTU_2d", "OTU_3d"):
        for split_file in ("train.txt", "val.txt"):
            dataset = MMOTUDataset(
                data_root=data_root,
                subset=subset,
                split=split_file,
                image_size=256,
                augment=False,
            )

            for index in range(len(dataset)):
                image_tensor, mask_tensor, image_id = dataset[index]
                _, image_path, mask_path = dataset.pairs[index]

                image_key = normalize_id(image_id)
                key = (subset, image_key)

                if key in loaded_keys:
                    duplicate_loaded_keys.append(key)
                loaded_keys.add(key)

                manifest_row = manifest_lookup.get(key)

                # This reproduces Cell 70 exactly: NumPy contiguous arrays,
                # tensor bytes, SHA-256. Do not replace with raw file hashing.
                image_tensor_hash = sha256_array(
                    image_tensor.detach().cpu().numpy()
                )
                mask_tensor_hash = sha256_array(
                    mask_tensor.detach().cpu().numpy()
                )

                current_raw_image_hash = sha256_file(image_path)
                current_raw_mask_hash = sha256_file(mask_path)

                for kind, expected_column, reproduced_hash, current_raw_hash in (
                    (
                        "image",
                        "image_sha256",
                        image_tensor_hash,
                        current_raw_image_hash,
                    ),
                    (
                        "mask",
                        "mask_sha256",
                        mask_tensor_hash,
                        current_raw_mask_hash,
                    ),
                ):
                    expected_hash = ""
                    if manifest_row is not None:
                        expected_hash = str(
                            manifest_row[expected_column]
                        ).strip().lower()

                    if manifest_row is None:
                        tensor_status = "MISSING_MANIFEST_RECORD"
                    elif not expected_hash:
                        tensor_status = "MISSING_EXPECTED_TENSOR_HASH"
                    elif reproduced_hash == expected_hash:
                        tensor_status = "PASS"
                    else:
                        tensor_status = "PROCESSED_TENSOR_HASH_MISMATCH"

                    tensor_rows.append(
                        {
                            "subset": subset,
                            "image_id": str(image_id),
                            "loaded_from_split_file": split_file,
                            "file_kind": kind,
                            "expected_processed_tensor_sha256": expected_hash,
                            "reproduced_processed_tensor_sha256": reproduced_hash,
                            "status": tensor_status,
                        }
                    )

                    legacy_key = (subset, image_key, kind)
                    historical_raw_hash = legacy_lookup.get(legacy_key, "")

                    if not legacy_available or not historical_raw_hash:
                        raw_status = "NO_HISTORICAL_RAW_HASH"
                    elif current_raw_hash == historical_raw_hash:
                        raw_status = "MATCH"
                    else:
                        raw_status = "RAW_FILE_HASH_CHANGED"

                    raw_rows.append(
                        {
                            "subset": subset,
                            "image_id": str(image_id),
                            "file_kind": kind,
                            "historical_experiment_h_raw_file_sha256": historical_raw_hash,
                            "current_raw_file_sha256": current_raw_hash,
                            "status": raw_status,
                        }
                    )

    manifest_keys = set(manifest_lookup)
    missing_from_manifest = sorted(loaded_keys - manifest_keys)
    extra_in_manifest = sorted(manifest_keys - loaded_keys)

    tensor_pass = sum(row["status"] == "PASS" for row in tensor_rows)
    tensor_fail = sum(row["status"] != "PASS" for row in tensor_rows)
    raw_match = sum(row["status"] == "MATCH" for row in raw_rows)
    raw_changed = sum(row["status"] == "RAW_FILE_HASH_CHANGED" for row in raw_rows)
    raw_unavailable = sum(row["status"] == "NO_HISTORICAL_RAW_HASH" for row in raw_rows)

    summary = {
        "experiment": "Experiment H — Processed-Tensor Hash Reverification",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "dataset_root": str(data_root),
        "cell70_manifest": str(manifest_path),
        "previous_experiment_h_raw_hash_csv": str(legacy_path) if legacy_available else None,
        "manifest_rows": int(len(manifest)),
        "unique_manifest_images": int(len(manifest_keys)),
        "dataset_images_loaded": int(len(loaded_keys)),
        "duplicate_dataset_keys": int(len(duplicate_loaded_keys)),
        "manifest_coverage": {
            "dataset_images_missing_from_manifest": int(len(missing_from_manifest)),
            "manifest_images_not_found_in_dataset_splits": int(len(extra_in_manifest)),
            "exact_key_coverage": not missing_from_manifest and not extra_in_manifest,
        },
        "processed_tensor_hashes": {
            "checks": int(len(tensor_rows)),
            "passed": int(tensor_pass),
            "failed": int(tensor_fail),
        },
        "raw_file_hash_comparison": {
            "checks": int(len(raw_rows)),
            "matched_previous_experiment_h": int(raw_match),
            "changed_since_previous_experiment_h": int(raw_changed),
            "no_historical_hash_available": int(raw_unavailable),
        },
        "changes_made": {
            "models_trained": False,
            "inference_performed": False,
            "checkpoints_modified": False,
            "thresholds_changed": False,
            "frozen_split_files_modified": False,
            "dataset_images_or_masks_modified": False,
            "original_experiment_h_outputs_overwritten": False,
        },
    }

    # Create a new version only after all input checks and processing succeeded.
    output_dir.mkdir(parents=True, exist_ok=False)

    write_csv(
        output_dir / "processed_tensor_hash_verification.csv",
        tensor_rows,
        [
            "subset",
            "image_id",
            "loaded_from_split_file",
            "file_kind",
            "expected_processed_tensor_sha256",
            "reproduced_processed_tensor_sha256",
            "status",
        ],
    )
    write_csv(
        output_dir / "raw_file_hash_comparison.csv",
        raw_rows,
        [
            "subset",
            "image_id",
            "file_kind",
            "historical_experiment_h_raw_file_sha256",
            "current_raw_file_sha256",
            "status",
        ],
    )
    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Experiment H — Processed-Tensor Hash Reverification",
        "",
        "## Purpose",
        "",
        "Cell 70 stores SHA-256 hashes of preprocessed image and mask tensors. "
        "The original Experiment H file-hash check computed SHA-256 over raw "
        "JPEG/PNG bytes. These are different representations and must be "
        "verified separately.",
        "",
        "## Results",
        "",
        f"- Manifest images: {len(manifest_keys)}",
        f"- Dataset images loaded: {len(loaded_keys)}",
        f"- Processed-tensor hash checks: {len(tensor_rows)}",
        f"- Processed-tensor hash matches: {tensor_pass}",
        f"- Processed-tensor hash mismatches: {tensor_fail}",
        f"- Dataset images missing from manifest: {len(missing_from_manifest)}",
        f"- Manifest images not found in dataset splits: {len(extra_in_manifest)}",
        f"- Duplicate dataset keys: {len(duplicate_loaded_keys)}",
        "",
        "## Raw-file comparison",
        "",
        f"- Raw-file hashes matching previous Experiment H: {raw_match}",
        f"- Raw-file hashes changed since previous Experiment H: {raw_changed}",
        f"- Raw-file hashes without historical comparison: {raw_unavailable}",
        "",
        "Raw-file SHA-256 values are reported separately; they are not compared "
        "with the processed-tensor hashes in Cell 70.",
        "",
        "## Interpretation",
        "",
    ]

    if tensor_fail == 0 and len(tensor_rows) > 0:
        lines.append(
            "All reproduced processed-tensor hashes match the Cell 70 manifest. "
            "This confirms reproducibility under the current src.data preprocessing "
            "and current dataset snapshot."
        )
    else:
        lines.append(
            "One or more processed-tensor hashes did not match, or no tensor "
            "checks were produced. Investigate row-level results before making "
            "any dataset-integrity claim."
        )

    if raw_changed:
        lines.append(
            "Some current raw-file hashes differ from the values recorded in "
            "the previous Experiment H audit. Check whether dataset files or "
            "file selection changed between audit runs."
        )
    elif raw_unavailable:
        lines.append(
            "Historical raw-file comparison was unavailable for some rows; "
            "no conclusion about raw-file continuity is made for those rows."
        )
    else:
        lines.append(
            "All current raw-file hashes match the raw-file hashes recorded "
            "in the previous Experiment H audit."
        )

    lines += [
        "",
        "## Scope and safeguards",
        "",
        "- No model training or inference was performed.",
        "- No checkpoint or threshold was modified.",
        "- No frozen split file was modified.",
        "- No dataset image or mask was modified.",
        "- Original Experiment H outputs were not overwritten.",
        "- Patient-level independence remains unverified without an authoritative "
        "image-to-patient mapping.",
        "",
        "## Output files",
        "",
        "- processed_tensor_hash_verification.csv",
        "- raw_file_hash_comparison.csv",
        "- audit_summary.json",
    ]

    (output_dir / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("=" * 72)
    print("EXPERIMENT H — PROCESSED-TENSOR HASH REVERIFICATION")
    print("=" * 72)
    print("Manifest images:", len(manifest_keys))
    print("Dataset images loaded:", len(loaded_keys))
    print("Processed tensor checks:", len(tensor_rows))
    print("Processed tensor matches:", tensor_pass)
    print("Processed tensor mismatches:", tensor_fail)
    print("Dataset images missing from manifest:", len(missing_from_manifest))
    print("Manifest images not found in dataset splits:", len(extra_in_manifest))
    print("Duplicate dataset keys:", len(duplicate_loaded_keys))
    print("Raw hashes matching previous H:", raw_match)
    print("Raw hashes changed:", raw_changed)
    print("Saved new audit:", output_dir)
    print("No training, inference, or checkpoint changes.")


if __name__ == "__main__":
    main()

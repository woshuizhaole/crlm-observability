#!/usr/bin/env python3
"""Prepare the nnU-Net v2 raw dataset (Dataset501_TCIACRLM, native-resolution images) for the reference model.

Planning and training are then run with the nnU-Net v2 command-line tools (see README)."""

from __future__ import annotations

import sys
import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
METADATA = PROJECT_ROOT / "metadata"
REPORTS = PROJECT_ROOT / "reports" / "qc"
DEFAULT_DATASET_ID = 501
DEFAULT_DATASET_NAME = "TCIACRLM"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


def force_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.relpath(src, start=dst.parent), dst)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", type=int, default=DEFAULT_DATASET_ID)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    scan = pd.read_parquet(METADATA / "stage2_processed_scan_table_current.parquet").fillna("")
    tcia = scan[(scan["dataset"] == "TCIA_CRLM") & (scan["status"] == "OK")].copy()
    tcia = tcia.sort_values(["patient_id", "scan_id"]).reset_index(drop=True)
    dataset_folder = f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
    raw_root = PROJECT_ROOT / "data_processed" / "nnunet_raw" / dataset_folder
    images_tr = raw_root / "imagesTr"
    labels_tr = raw_root / "labelsTr"
    rows: list[dict[str, Any]] = []
    for idx, row in tcia.iterrows():
        case_id = f"TCIA_CRLM_{idx:04d}_{row['patient_id'].replace('-', '')}"
        image_src = PROJECT_ROOT / row["image_path"]
        label_src = PROJECT_ROOT / row["tumor_mask_path"]
        image_dst = images_tr / f"{case_id}_0000.nii.gz"
        label_dst = labels_tr / f"{case_id}.nii.gz"
        if args.overwrite or not image_dst.exists():
            force_symlink(image_src, image_dst)
        if args.overwrite or not label_dst.exists():
            force_symlink(label_src, label_dst)
        rows.append(
            {
                "dataset": "TCIA_CRLM",
                "patient_id": row["patient_id"],
                "scan_id": row["scan_id"],
                "case_id": case_id,
                "image_path": rel(image_dst),
                "label_path": rel(label_dst),
                "source_image_path": row["image_path"],
                "source_label_path": row["tumor_mask_path"],
                "fold": "",
            }
        )
    split_path = PROJECT_ROOT / "splits" / "stage3_tcia_crlm_5fold.csv"
    if split_path.exists():
        split = pd.read_csv(split_path)
        fold_map = dict(zip(split["patient_id"].astype(str), split["fold"].astype(int)))
        for row in rows:
            row["fold"] = fold_map.get(str(row["patient_id"]), "")
    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "tumor": 1},
        "numTraining": len(rows),
        "file_ending": ".nii.gz",
        "name": args.dataset_name,
        "description": "TCIA Colorectal Liver Metastases native CT/tumor masks for the nnU-Net v2 reference model.",
        "reference": "TCIA/IDC colorectal_liver_metastases processed native outputs",
        "release": "2026-06-10",
    }
    raw_root.mkdir(parents=True, exist_ok=True)
    (raw_root / "dataset.json").write_text(json.dumps(dataset_json, indent=2, ensure_ascii=False) + "\n")
    manifest = METADATA / f"stage3_nnunet_reference_manifest_{tag}.tsv"
    write_rows(manifest, rows)
    pd.DataFrame(rows).to_parquet(manifest.with_suffix(".parquet"), index=False)
    current = METADATA / "stage3_nnunet_reference_manifest_current.tsv"
    write_rows(current, rows)
    pd.DataFrame(rows).to_parquet(current.with_suffix(".parquet"), index=False)
    missing = []
    for row in rows:
        for key in ["image_path", "label_path"]:
            if not (PROJECT_ROOT / row[key]).exists():
                missing.append(row[key])
    summary = {
        "created_at": utc_now(),
        "tag": tag,
        "status": "FAILED" if missing else "PASS",
        "dataset_folder": rel(raw_root),
        "dataset_id": args.dataset_id,
        "dataset_name": args.dataset_name,
        "training_cases": len(rows),
        "dataset_json": rel(raw_root / "dataset.json"),
        "manifest_tsv": rel(manifest),
        "manifest_parquet": rel(manifest.with_suffix(".parquet")),
        "current_manifest_tsv": rel(current),
        "current_manifest_parquet": rel(current.with_suffix(".parquet")),
        "missing_path_count": len(missing),
        "missing_paths_first20": missing[:20],
        "notes": [
            "Images and labels are symlinks to the native processed TCIA_CRLM outputs.",
            "nnU-Net planning/training has not been started by this preparation script.",
        ],
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS / f"stage3_nnunet_reference_prepare_summary_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (REPORTS / "stage3_nnunet_reference_prepare_summary_current.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

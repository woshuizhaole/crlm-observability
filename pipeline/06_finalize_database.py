#!/usr/bin/env python3
"""Merge the conversion/link outputs (04, 05) into the current relational tables (metadata/stage2_*_current.*)."""

from __future__ import annotations

import sys
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
METADATA = PROJECT_ROOT / "metadata"
REPORTS = PROJECT_ROOT / "reports" / "qc"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str).fillna("")


def latest(pattern: str) -> Path:
    matches = sorted(METADATA.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not matches:
        raise FileNotFoundError(f"no metadata files match {pattern}")
    return matches[-1]


def to_bool_usable(status: str) -> bool:
    return status in {"OK", "GEOMETRY_WARNING", "IMAGE_ONLY_PHASE"}


def write_table(df: pd.DataFrame, stem: str) -> dict[str, Any]:
    tsv = METADATA / f"{stem}.tsv"
    parquet = METADATA / f"{stem}.parquet"
    df.to_csv(tsv, sep="\t", index=False)
    df.to_parquet(parquet, index=False)
    return {"tsv": rel(tsv), "parquet": rel(parquet), "rows": int(len(df))}


def align_concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [df.copy() for df in frames if not df.empty]
    if not frames:
        return pd.DataFrame()
    columns: list[str] = []
    for df in frames:
        for col in df.columns:
            if col not in columns:
                columns.append(col)
    return pd.concat([df.reindex(columns=columns) for df in frames], ignore_index=True).fillna("")


def build_patient_table(scan_df: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "dataset",
        "patient_id",
        "diagnosis_type",
        "patient_sex",
        "patient_age",
    ]
    cols = [c for c in preferred if c in scan_df.columns]
    if not cols:
        return pd.DataFrame(columns=["dataset", "patient_id"])
    patient = scan_df[cols].drop_duplicates(["dataset", "patient_id"]).sort_values(["dataset", "patient_id"])
    return patient.reset_index(drop=True)


def build_series_metadata(scan_df: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path, source in [
        (METADATA / "stage2_idc_ct_series_index.tsv", "IDC_CT_HEADER"),
        (METADATA / "stage2_idc_seg_series_index.tsv", "IDC_SEG_HEADER"),
    ]:
        if path.exists():
            df = read_tsv(path)
            df["metadata_source"] = source
            frames.append(df)
    archive_cols = [
        "dataset",
        "patient_id",
        "scan_id",
        "phase",
        "source",
        "status",
        "image_path",
        "tumor_mask_path",
        "liver_mask_path",
        "image_shape",
        "label_shape",
        "image_zooms",
        "label_zooms",
        "image_archive",
        "image_member",
        "label_archive",
        "label_member",
        "archive_path",
        "phase_nc_path",
        "phase_art_path",
        "phase_pvp_path",
        "phase_delay_path",
    ]
    cols = [c for c in archive_cols if c in scan_df.columns]
    if cols:
        archive = scan_df[cols].copy()
        archive["metadata_source"] = "PROCESSED_NATIVE_OR_ARCHIVE_HEADER"
        frames.append(archive)
    return align_concat(frames)


def qc_paths(scan_df: pd.DataFrame) -> dict[str, Any]:
    missing: list[dict[str, str]] = []
    path_columns = [
        "image_path",
        "tumor_mask_path",
        "liver_mask_path",
        "vessel_mask_path",
        "multilabel_path",
        "phase_nc_path",
        "phase_art_path",
        "phase_pvp_path",
        "phase_delay_path",
    ]
    for row in scan_df.to_dict("records"):
        if not to_bool_usable(str(row.get("status", ""))):
            continue
        for col in path_columns:
            value = str(row.get(col, "") or "")
            if not value or "::" in value:
                continue
            path = PROJECT_ROOT / value
            if not path.exists():
                missing.append({"dataset": row.get("dataset", ""), "scan_id": row.get("scan_id", ""), "column": col, "path": value})
    return {"missing_path_count": len(missing), "missing_paths_first20": missing[:20]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--idc-status", default="")
    parser.add_argument("--idc-lesions", default="")
    parser.add_argument("--coala-status", default="")
    parser.add_argument("--coala-lesions", default="")
    parser.add_argument("--archive-status", default="")
    parser.add_argument("--archive-lesions", default="")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    idc_status = PROJECT_ROOT / args.idc_status if args.idc_status else latest("stage2_idc_conversion_status_full_*.tsv")
    idc_lesions = PROJECT_ROOT / args.idc_lesions if args.idc_lesions else latest("stage2_idc_lesion_components_full_*.tsv")
    coala_status = PROJECT_ROOT / args.coala_status if args.coala_status else latest("stage2_nifti_link_status_coala_*.tsv")
    coala_lesions = PROJECT_ROOT / args.coala_lesions if args.coala_lesions else latest("stage2_nifti_lesion_components_coala_*.tsv")
    archive_status = PROJECT_ROOT / args.archive_status if args.archive_status else latest("stage2_nifti_link_status_archive_*.tsv")
    archive_lesions = PROJECT_ROOT / args.archive_lesions if args.archive_lesions else latest("stage2_nifti_lesion_components_archive_*.tsv")

    status_frames = [read_tsv(p) for p in [idc_status, coala_status, archive_status]]
    lesion_frames = [read_tsv(p) for p in [idc_lesions, coala_lesions, archive_lesions]]
    scan_df = align_concat(status_frames)
    lesion_df = align_concat(lesion_frames)
    if "status" in scan_df.columns:
        scan_df["usable"] = scan_df["status"].map(to_bool_usable)
    if "dataset" in scan_df.columns and "patient_id" in scan_df.columns and "scan_id" in scan_df.columns:
        scan_df = scan_df.sort_values(["dataset", "patient_id", "scan_id"]).reset_index(drop=True)
    if "dataset" in lesion_df.columns and "patient_id" in lesion_df.columns and "scan_id" in lesion_df.columns:
        lesion_df = lesion_df.sort_values(["dataset", "patient_id", "scan_id", "component_index"]).reset_index(drop=True)

    patient_df = build_patient_table(scan_df)
    series_df = build_series_metadata(scan_df)

    scan_out = write_table(scan_df, "stage2_processed_scan_table_current")
    scan_alias_out = write_table(scan_df, "stage2_scan_table_current")
    lesion_out = write_table(lesion_df, "stage2_lesion_table_current")
    patient_out = write_table(patient_df, "stage2_patient_table_current")
    series_out = write_table(series_df, "stage2_series_metadata_current")

    status_counts = scan_df.groupby(["dataset", "status"]).size().unstack(fill_value=0).to_dict(orient="index") if not scan_df.empty else {}
    lesion_counts = lesion_df["dataset"].value_counts().to_dict() if "dataset" in lesion_df.columns else {}
    path_qc = qc_paths(scan_df)
    failed_count = int(scan_df["status"].isin(["FAILED", "MISSING_NIFTI_MEMBER"]).sum()) if "status" in scan_df.columns else 0
    warning_count = int(scan_df["status"].isin(["GEOMETRY_WARNING", "SKIPPED_MISSING_PAIR", "IMAGE_ONLY_PHASE", "MISSING_PRIMARY_SEG"]).sum()) if "status" in scan_df.columns else 0
    summary = {
        "created_at": utc_now(),
        "tag": args.tag,
        "overall_status": "FAILED" if failed_count or path_qc["missing_path_count"] else ("PASS_WITH_WARNINGS" if warning_count else "PASS"),
        "input_files": {
            "idc_status": rel(idc_status),
            "idc_lesions": rel(idc_lesions),
            "coala_status": rel(coala_status),
            "coala_lesions": rel(coala_lesions),
            "archive_status": rel(archive_status),
            "archive_lesions": rel(archive_lesions),
        },
        "processed_scan_rows": int(len(scan_df)),
        "usable_processed_scans": int(scan_df["usable"].sum()) if "usable" in scan_df.columns else 0,
        "lesion_rows": int(len(lesion_df)),
        "patients": int(patient_df[["dataset", "patient_id"]].drop_duplicates().shape[0]) if not patient_df.empty else 0,
        "series_metadata_rows": int(len(series_df)),
        "lesions_by_dataset": {str(k): int(v) for k, v in lesion_counts.items()},
        "scan_status_by_dataset": {str(ds): {str(k): int(v) for k, v in counts.items()} for ds, counts in status_counts.items()},
        "path_qc": path_qc,
        "outputs": {
            "processed_scan_table": scan_out,
            "scan_table": scan_alias_out,
            "lesion_table": lesion_out,
            "patient_table": patient_out,
            "series_metadata": series_out,
        },
        "warnings": [
            "GEOMETRY_WARNING rows are retained but flagged for downstream sensitivity/QC.",
            "WAW IMAGE_ONLY_PHASE rows are expected because only the radiologist-selected best-visible phase has tumor masks.",
            "COALA public missing-pair records remain skipped.",
            "HCC_048 fallback same-study CT rows remain excluded when FrameOfReferenceUID mismatched.",
        ],
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "stage2_current_database_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

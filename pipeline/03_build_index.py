#!/usr/bin/env python3
"""Build raw-data indexes without expanding large archives.

This script is intentionally conservative:
- reads DICOM headers only, never pixel data;
- lists tar/zip members but does not extract archives;
- pairs already-public NIfTI/NRRD files at the metadata level;
- writes small TSV/Parquet/QC artifacts for the next conversion step.
"""

from __future__ import annotations

import sys
import argparse
import csv
import gzip
import json
import math
import re
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import pandas as pd
import pydicom


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
RAW = PROJECT_ROOT / "data_raw"
METADATA = PROJECT_ROOT / "metadata"
REPORTS = PROJECT_ROOT / "reports" / "qc"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


def scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "\\".join(str(x) for x in value)
    try:
        if isinstance(value, float) and math.isnan(value):
            return ""
    except TypeError:
        pass
    return str(value)


def write_table(df: pd.DataFrame, stem: str) -> dict[str, str]:
    METADATA.mkdir(parents=True, exist_ok=True)
    tsv = METADATA / f"{stem}.tsv"
    parquet = METADATA / f"{stem}.parquet"
    df.to_csv(tsv, sep="\t", index=False)
    df.to_parquet(parquet, index=False)
    return {"tsv": rel(tsv), "parquet": rel(parquet), "rows": str(len(df))}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str).fillna("")


def find_one_dicom(series_dir: Path) -> Path | None:
    for path in series_dir.rglob("*.dcm"):
        return path
    return None


def read_header(path: Path) -> pydicom.Dataset:
    return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)


def collect_nested_series_uids(ds: pydicom.Dataset) -> set[str]:
    out: set[str] = set()

    def walk(obj: Any) -> None:
        if not hasattr(obj, "__iter__"):
            return
        for elem in obj:
            if getattr(elem, "keyword", "") == "SeriesInstanceUID":
                out.add(str(elem.value))
            elif getattr(elem, "VR", "") == "SQ":
                for item in elem.value:
                    walk(item)

    walk(ds)
    return out


def segment_labels(ds: pydicom.Dataset) -> list[str]:
    labels: list[str] = []
    for item in getattr(ds, "SegmentSequence", []):
        number = scalar(getattr(item, "SegmentNumber", ""))
        label = scalar(getattr(item, "SegmentLabel", ""))
        labels.append(f"{number}:{label}" if number else label)
    return labels


def idc_dataset_from_root(root: Path) -> str:
    if root.name == "TCIA_CRLM":
        return "TCIA_CRLM"
    if root.name == "HCC_TACE_SEG":
        return "HCC_TACE_SEG"
    return root.name


def inspect_ct_series(task: tuple[str, Path, dict[str, str]]) -> dict[str, Any]:
    dataset, series_dir, meta = task
    files = sorted(series_dir.glob("*.dcm"))
    first = files[0] if files else find_one_dicom(series_dir)
    row: dict[str, Any] = {
        "dataset": dataset,
        "patient_id": meta.get("PatientID", ""),
        "study_uid": meta.get("StudyInstanceUID", ""),
        "series_uid": meta.get("SeriesInstanceUID", series_dir.name.replace("CT_", "")),
        "series_dir": rel(series_dir),
        "dicom_files": len(files),
        "expected_instances": meta.get("instanceCount", ""),
        "series_description": meta.get("SeriesDescription", ""),
        "study_description": meta.get("StudyDescription", ""),
        "manufacturer": meta.get("Manufacturer", ""),
        "manufacturer_model": meta.get("ManufacturerModelName", ""),
        "series_size_mb": meta.get("series_size_MB", ""),
        "status": "MISSING_DICOM" if first is None else "OK",
    }
    if first is None:
        return row
    try:
        ds = read_header(first)
        row.update(
            {
                "rows": scalar(getattr(ds, "Rows", "")),
                "columns": scalar(getattr(ds, "Columns", "")),
                "pixel_spacing": scalar(getattr(ds, "PixelSpacing", "")),
                "slice_thickness": scalar(getattr(ds, "SliceThickness", "")),
                "spacing_between_slices": scalar(getattr(ds, "SpacingBetweenSlices", "")),
                "convolution_kernel": scalar(getattr(ds, "ConvolutionKernel", "")),
                "kvp": scalar(getattr(ds, "KVP", "")),
                "tube_current": scalar(getattr(ds, "XRayTubeCurrent", "")),
                "exposure": scalar(getattr(ds, "Exposure", "")),
                "ctdi_vol": scalar(getattr(ds, "CTDIvol", "")),
                "frame_of_reference_uid": scalar(getattr(ds, "FrameOfReferenceUID", "")),
                "image_orientation_patient": scalar(getattr(ds, "ImageOrientationPatient", "")),
                "sample_file": rel(first),
            }
        )
    except Exception as exc:  # noqa: BLE001
        row["status"] = "HEADER_FAILED"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def build_idc_ct_index(jobs: int) -> pd.DataFrame:
    metadata_frames: list[pd.DataFrame] = []
    for path, dataset in [
        (METADATA / "tcia_crlm_idc_series.tsv", "TCIA_CRLM"),
        (METADATA / "hcc_tace_seg_referenced_ct_series.tsv", "HCC_TACE_SEG"),
    ]:
        if not path.exists():
            continue
        df = read_tsv(path)
        if dataset == "TCIA_CRLM":
            df = df[df["Modality"] == "CT"].copy()
            df["dataset"] = dataset
            df["ct_series_uid"] = df["SeriesInstanceUID"]
        else:
            df["dataset"] = dataset
            df["SeriesInstanceUID"] = df["ct_series_uid"]
            df["StudyDescription"] = ""
            df["Manufacturer"] = ""
            df["ManufacturerModelName"] = ""
            df["series_size_MB"] = df.get("series_size_MB", "")
        metadata_frames.append(df)

    tasks: list[tuple[str, Path, dict[str, str]]] = []
    for df in metadata_frames:
        dataset = str(df["dataset"].iloc[0])
        root = RAW / dataset
        for record in df.to_dict("records"):
            uid = record.get("SeriesInstanceUID", "")
            matches = list(root.glob(f"*/**/CT_{uid}"))
            series_dir = matches[0] if matches else root / f"MISSING_CT_{uid}"
            tasks.append((dataset, series_dir, record))

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = [pool.submit(inspect_ct_series, task) for task in tasks]
        for future in as_completed(futures):
            rows.append(future.result())
    return pd.DataFrame(rows).sort_values(["dataset", "patient_id", "series_uid"]).reset_index(drop=True)


def inspect_seg_file(path: Path, dataset: str, ct_uids: set[str]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "dataset": dataset,
        "seg_file": rel(path),
        "status": "OK",
    }
    try:
        ds = read_header(path)
        nested = collect_nested_series_uids(ds)
        seg_uid = scalar(getattr(ds, "SeriesInstanceUID", ""))
        referenced = sorted((nested - {seg_uid}) & ct_uids)
        row.update(
            {
                "patient_id": scalar(getattr(ds, "PatientID", "")),
                "study_uid": scalar(getattr(ds, "StudyInstanceUID", "")),
                "seg_series_uid": seg_uid,
                "frame_of_reference_uid": scalar(getattr(ds, "FrameOfReferenceUID", "")),
                "rows": scalar(getattr(ds, "Rows", "")),
                "columns": scalar(getattr(ds, "Columns", "")),
                "number_of_frames": scalar(getattr(ds, "NumberOfFrames", "")),
                "segment_count": len(getattr(ds, "SegmentSequence", [])),
                "segment_labels": ";".join(segment_labels(ds)),
                "referenced_ct_series_uids": ";".join(referenced),
                "referenced_ct_count": len(referenced),
            }
        )
    except Exception as exc:  # noqa: BLE001
        row["status"] = "HEADER_FAILED"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def build_idc_seg_index(ct_df: pd.DataFrame, jobs: int) -> pd.DataFrame:
    ct_uids = set(ct_df["series_uid"].astype(str))
    tasks: list[tuple[Path, str]] = []
    for root in [RAW / "TCIA_CRLM", RAW / "HCC_TACE_SEG"]:
        dataset = idc_dataset_from_root(root)
        tasks.extend((path, dataset) for path in sorted(root.glob("*/**/SEG_*/*.dcm")))

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = [pool.submit(inspect_seg_file, path, dataset, ct_uids) for path, dataset in tasks]
        for future in as_completed(futures):
            rows.append(future.result())
    return pd.DataFrame(rows).sort_values(["dataset", "patient_id", "seg_series_uid"]).reset_index(drop=True)


def nifti_header(path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "path": rel(path),
        "status": "OK",
    }
    try:
        img = nib.load(str(path))
        row.update(
            {
                "shape": "x".join(str(x) for x in img.shape),
                "zooms": "x".join(f"{float(x):.6g}" for x in img.header.get_zooms()[: len(img.shape)]),
                "dtype": str(img.get_data_dtype()),
            }
        )
    except Exception as exc:  # noqa: BLE001
        row["status"] = "HEADER_FAILED"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def build_coala_index() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    root = RAW / "COALA"
    images = {p.name.removesuffix("_0000.nii.gz"): p for p in sorted(root.glob("*_0000.nii.gz"))}
    labels = {p.name.removesuffix(".nii.gz"): p for p in sorted(root.glob("*.nii.gz")) if not p.name.endswith("_0000.nii.gz")}
    keys = sorted(set(images) | set(labels))
    for key in keys:
        patient = key.split("_")[0]
        image = images.get(key)
        label = labels.get(key)
        row = {
            "dataset": "COALA",
            "patient_id": patient,
            "scan_id": key,
            "image_path": rel(image) if image else "",
            "label_path": rel(label) if label else "",
            "has_image": image is not None,
            "has_label": label is not None,
            "status": "OK" if image and label else "MISSING_PAIR",
        }
        if image:
            row.update({f"image_{k}": v for k, v in nifti_header(image).items() if k != "path"})
        if label:
            row.update({f"label_{k}": v for k, v in nifti_header(label).items() if k != "path"})
        rows.append(row)
    return pd.DataFrame(rows)


def zip_members(path: Path, dataset: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = 0
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        for info in infos:
            if info.is_dir():
                continue
            total += int(info.file_size)
            rows.append(
                {
                    "dataset": dataset,
                    "archive_type": "zip",
                    "archive_path": rel(path),
                    "member": info.filename,
                    "member_size": int(info.file_size),
                    "suffix": "".join(Path(info.filename).suffixes),
                }
            )
    inv = {
        "dataset": dataset,
        "archive_type": "zip",
        "archive_path": rel(path),
        "member_files": len(rows),
        "total_uncompressed_size": total,
    }
    return rows, inv


def tar_members(path: Path, dataset: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = 0
    with tarfile.open(path) as tf:
        for member in tf:
            if not member.isfile():
                continue
            total += int(member.size)
            name = member.name.lstrip("./")
            rows.append(
                {
                    "dataset": dataset,
                    "archive_type": "tar",
                    "archive_path": rel(path),
                    "member": name,
                    "member_size": int(member.size),
                    "suffix": "".join(Path(name).suffixes),
                }
            )
    suffix_counts: dict[str, int] = {}
    for row in rows:
        suffix_counts[row["suffix"] or "NO_SUFFIX"] = suffix_counts.get(row["suffix"] or "NO_SUFFIX", 0) + 1
    inv = {
        "dataset": dataset,
        "archive_type": "tar",
        "archive_path": rel(path),
        "member_files": len(rows),
        "total_uncompressed_size": total,
        "suffix_counts": json.dumps(suffix_counts, sort_keys=True),
    }
    return rows, inv


def build_archive_indexes(jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    archives: list[tuple[Path, str, str]] = []
    for path in sorted((RAW / "WAW_TACE").glob("*.zip")):
        archives.append((path, "WAW_TACE", "zip"))
    for path in sorted((RAW / "BARTS_CRL").glob("*.zip")):
        archives.append((path, "BARTS_CRL", "zip"))
    for path in sorted((RAW / "MCT_LTDiag" / "dataverse_archives").glob("*.tar")):
        archives.append((path, "MCT_LTDiag", "tar"))

    member_rows: list[dict[str, Any]] = []
    inventory_rows: list[dict[str, Any]] = []

    def inspect(item: tuple[Path, str, str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        path, dataset, kind = item
        return zip_members(path, dataset) if kind == "zip" else tar_members(path, dataset)

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = [pool.submit(inspect, item) for item in archives]
        for future in as_completed(futures):
            members, inv = future.result()
            member_rows.extend(members)
            inventory_rows.append(inv)

    members_df = pd.DataFrame(member_rows)
    inv_df = pd.DataFrame(inventory_rows).sort_values(["dataset", "archive_path"]).reset_index(drop=True)

    members_path = METADATA / "stage2_archive_members.tsv.gz"
    with gzip.open(members_path, "wt", newline="") as fh:
        if member_rows:
            writer = csv.DictWriter(fh, fieldnames=list(member_rows[0].keys()), delimiter="\t")
            writer.writeheader()
            writer.writerows(member_rows)
    return members_df, inv_df


def build_waw_phase_index(members_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    waw = members_df[members_df["dataset"] == "WAW_TACE"] if not members_df.empty else pd.DataFrame()
    scan_re = re.compile(r"^(?P<patient>[^/]+)/(?P=patient)_(?P<phase>[0-3])_scan\.nii\.gz$")
    mask_re = re.compile(r".*/(?P<patient>[^/]+)/(?P=patient)_(?P<phase>[0-3])_(?P<lesion>[0-9]+)_tumor_seg\.nrrd$")
    for row in waw.to_dict("records"):
        member = row["member"]
        m = scan_re.match(member)
        if m:
            rows.append(
                {
                    "dataset": "WAW_TACE",
                    "patient_id": m.group("patient"),
                    "phase": m.group("phase"),
                    "record_type": "scan",
                    "archive_path": row["archive_path"],
                    "member": member,
                    "lesion_index": "",
                    "member_size": row["member_size"],
                }
            )
            continue
        m = mask_re.match(member)
        if m:
            rows.append(
                {
                    "dataset": "WAW_TACE",
                    "patient_id": m.group("patient"),
                    "phase": m.group("phase"),
                    "record_type": "tumor_mask",
                    "archive_path": row["archive_path"],
                    "member": member,
                    "lesion_index": m.group("lesion"),
                    "member_size": row["member_size"],
                }
            )
    return pd.DataFrame(rows)


def build_barts_pair_index(members_df: pd.DataFrame) -> pd.DataFrame:
    barts = members_df[members_df["dataset"] == "BARTS_CRL"] if not members_df.empty else pd.DataFrame()
    images: dict[str, dict[str, Any]] = {}
    labels: dict[str, dict[str, Any]] = {}
    for row in barts.to_dict("records"):
        member = row["member"]
        name = Path(member).name
        key = name.removesuffix(".nii.gz")
        if member.startswith("images/") and name.endswith(".nii.gz"):
            images[key] = row
        elif member.startswith("lms/") and name.endswith(".nii.gz"):
            labels[key] = row
    rows: list[dict[str, Any]] = []
    for key in sorted(set(images) | set(labels)):
        image = images.get(key, {})
        label = labels.get(key, {})
        patient = key.removeprefix("crc_").split("_")[0]
        rows.append(
            {
                "dataset": "BARTS_CRL",
                "patient_id": patient,
                "scan_id": key,
                "image_archive": image.get("archive_path", ""),
                "image_member": image.get("member", ""),
                "label_archive": label.get("archive_path", ""),
                "label_member": label.get("member", ""),
                "status": "OK" if image and label else "MISSING_PAIR",
            }
        )
    return pd.DataFrame(rows)


def build_scan_table(ct_df: pd.DataFrame, coala_df: pd.DataFrame, waw_df: pd.DataFrame, barts_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in ct_df.to_dict("records"):
        rows.append(
            {
                "dataset": row.get("dataset", ""),
                "patient_id": row.get("patient_id", ""),
                "scan_id": row.get("series_uid", ""),
                "format": "DICOM_CT",
                "image_path": row.get("series_dir", ""),
                "mask_path": "",
                "phase": "",
                "status": row.get("status", ""),
            }
        )
    for row in coala_df.to_dict("records"):
        rows.append(
            {
                "dataset": "COALA",
                "patient_id": row.get("patient_id", ""),
                "scan_id": row.get("scan_id", ""),
                "format": "NIFTI_PAIR",
                "image_path": row.get("image_path", ""),
                "mask_path": row.get("label_path", ""),
                "phase": "",
                "status": row.get("status", ""),
            }
        )
    if not waw_df.empty:
        scans = waw_df[waw_df["record_type"] == "scan"]
        for row in scans.to_dict("records"):
            rows.append(
                {
                    "dataset": "WAW_TACE",
                    "patient_id": row.get("patient_id", ""),
                    "scan_id": f"{row.get('patient_id', '')}_{row.get('phase', '')}",
                    "format": "ZIP_NIFTI",
                    "image_path": f"{row.get('archive_path', '')}::{row.get('member', '')}",
                    "mask_path": "",
                    "phase": row.get("phase", ""),
                    "status": "ARCHIVE_INDEXED",
                }
            )
    for row in barts_df.to_dict("records"):
        rows.append(
            {
                "dataset": "BARTS_CRL",
                "patient_id": row.get("patient_id", ""),
                "scan_id": row.get("scan_id", ""),
                "format": "ZIP_NIFTI_PAIR",
                "image_path": f"{row.get('image_archive', '')}::{row.get('image_member', '')}",
                "mask_path": f"{row.get('label_archive', '')}::{row.get('label_member', '')}",
                "phase": "",
                "status": row.get("status", ""),
            }
        )
    return pd.DataFrame(rows)


def summarize(
    ct_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    coala_df: pd.DataFrame,
    archive_inv: pd.DataFrame,
    waw_df: pd.DataFrame,
    barts_df: pd.DataFrame,
    scan_df: pd.DataFrame,
    outputs: dict[str, dict[str, str]],
) -> dict[str, Any]:
    def status_counts(df: pd.DataFrame, field: str = "status") -> dict[str, int]:
        if df.empty or field not in df:
            return {}
        return {str(k): int(v) for k, v in df[field].value_counts(dropna=False).to_dict().items()}

    core_failures: list[str] = []
    warnings: list[str] = []
    if int((ct_df["dataset"] == "TCIA_CRLM").sum()) != 197:
        core_failures.append("TCIA_CRLM CT series count != 197")
    if int((ct_df["dataset"] == "HCC_TACE_SEG").sum()) != 107:
        core_failures.append("HCC_TACE_SEG referenced CT series count != 107")
    if int((seg_df["dataset"] == "TCIA_CRLM").sum()) != 421:
        core_failures.append("TCIA_CRLM SEG count != 421")
    if int((seg_df["dataset"] == "HCC_TACE_SEG").sum()) != 105:
        core_failures.append("HCC_TACE_SEG SEG count != 105")
    if status_counts(ct_df).get("MISSING_DICOM", 0) or status_counts(ct_df).get("HEADER_FAILED", 0):
        core_failures.append("IDC CT header/index failure")
    if status_counts(seg_df).get("HEADER_FAILED", 0):
        core_failures.append("IDC SEG header failure")
    coala_missing = status_counts(coala_df).get("MISSING_PAIR", 0)
    if coala_missing:
        warnings.append(
            f"COALA has {coala_missing} image/label missing-pair records in the public Zenodo file list; downstream usable complete pairs are "
            f"{status_counts(coala_df).get('OK', 0)}."
        )
    if status_counts(barts_df).get("MISSING_PAIR", 0):
        core_failures.append("BARTS missing image/label pair")

    archive_counts = archive_inv.groupby("dataset")["archive_path"].count().to_dict() if not archive_inv.empty else {}
    summary = {
        "created_at": utc_now(),
        "overall_status": "PASS" if not core_failures and not warnings else ("PASS_WITH_WARNINGS" if not core_failures else "FAILED"),
        "core_failures": core_failures,
        "warnings": warnings,
        "ct_series": {
            "rows": int(len(ct_df)),
            "by_dataset": {str(k): int(v) for k, v in ct_df["dataset"].value_counts().to_dict().items()},
            "status_counts": status_counts(ct_df),
        },
        "seg_series": {
            "rows": int(len(seg_df)),
            "by_dataset": {str(k): int(v) for k, v in seg_df["dataset"].value_counts().to_dict().items()},
            "status_counts": status_counts(seg_df),
        },
        "coala": {"rows": int(len(coala_df)), "status_counts": status_counts(coala_df)},
        "archives": {
            "rows": int(len(archive_inv)),
            "by_dataset": {str(k): int(v) for k, v in archive_counts.items()},
        },
        "waw_phase_index": {
            "rows": int(len(waw_df)),
            "record_type_counts": {str(k): int(v) for k, v in waw_df["record_type"].value_counts().to_dict().items()} if not waw_df.empty else {},
        },
        "barts": {"rows": int(len(barts_df)), "status_counts": status_counts(barts_df)},
        "scan_table": {"rows": int(len(scan_df)), "status_counts": status_counts(scan_df)},
        "outputs": outputs,
        "notes": [
            "Archive indexes list members only; large WAW/BARTS/MCT archives were not extracted.",
            "DICOM CT and SEG indexes use header-only reads.",
            "Stage 2 conversion and lesion component extraction remain downstream steps.",
        ],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    METADATA.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print(f"[{utc_now()}] build_idc_ct_index jobs={args.jobs}", flush=True)
    ct_df = build_idc_ct_index(args.jobs)
    print(f"[{utc_now()}] build_idc_ct_index done rows={len(ct_df)}", flush=True)
    seg_df = build_idc_seg_index(ct_df, args.jobs)
    print(f"[{utc_now()}] build_idc_seg_index done rows={len(seg_df)}", flush=True)
    coala_df = build_coala_index()
    print(f"[{utc_now()}] build_coala_index done rows={len(coala_df)}", flush=True)
    archive_members, archive_inv = build_archive_indexes(args.jobs)
    print(f"[{utc_now()}] build_archive_indexes done archives={len(archive_inv)} members={len(archive_members)}", flush=True)
    waw_df = build_waw_phase_index(archive_members)
    print(f"[{utc_now()}] build_waw_phase_index done rows={len(waw_df)}", flush=True)
    barts_df = build_barts_pair_index(archive_members)
    print(f"[{utc_now()}] build_barts_pair_index done rows={len(barts_df)}", flush=True)
    scan_df = build_scan_table(ct_df, coala_df, waw_df, barts_df)
    print(f"[{utc_now()}] build_scan_table done rows={len(scan_df)}", flush=True)

    outputs = {
        "ct_series": write_table(ct_df, "stage2_idc_ct_series_index"),
        "seg_series": write_table(seg_df, "stage2_idc_seg_series_index"),
        "coala_pairs": write_table(coala_df, "stage2_coala_pair_index"),
        "archive_inventory": write_table(archive_inv, "stage2_archive_inventory"),
        "waw_phase": write_table(waw_df, "stage2_waw_phase_index"),
        "barts_pairs": write_table(barts_df, "stage2_barts_pair_index"),
        "scan_table": write_table(scan_df, "stage2_scan_table"),
        "archive_members": {"tsv_gz": rel(METADATA / "stage2_archive_members.tsv.gz"), "rows": str(len(archive_members))},
    }
    summary = summarize(ct_df, seg_df, coala_df, archive_inv, waw_df, barts_df, scan_df, outputs)
    summary_path = REPORTS / "stage2_preprocess_index_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if summary["overall_status"] == "FAILED":
        raise SystemExit("Stage 2 index QC failed.")


if __name__ == "__main__":
    main()

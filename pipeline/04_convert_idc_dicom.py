#!/usr/bin/env python3
"""Convert selected IDC CT + DICOM-SEG pairs to native NIfTI masks.

The converter keeps native geometry and does not resample. It chooses the
manual/full TCIA CRLM segmentation instead of the 2-label AIMI auxiliary SEG.
"""

from __future__ import annotations

import sys
import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cc3d
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
METADATA = PROJECT_ROOT / "metadata"
PROCESSED = PROJECT_ROOT / "data_processed" / "master_native"
REPORTS = PROJECT_ROOT / "reports" / "qc"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


def uid_hash(uid: str) -> str:
    return hashlib.sha1(uid.encode("utf-8")).hexdigest()[:12]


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


def parse_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    return [float(x) for x in value]


def normal_from_iop(iop: list[float]) -> np.ndarray:
    row = np.asarray(iop[:3], dtype=float)
    col = np.asarray(iop[3:], dtype=float)
    normal = np.cross(row, col)
    norm = np.linalg.norm(normal)
    if norm == 0:
        raise ValueError("Invalid ImageOrientationPatient normal.")
    return normal / norm


def position_scalar(ipp: Any, normal: np.ndarray) -> float:
    return float(np.dot(np.asarray(parse_float_list(ipp), dtype=float), normal))


def read_header(path: Path) -> pydicom.Dataset:
    return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)


def read_ct_headers(files: list[str]) -> tuple[np.ndarray, dict[float, int], list[dict[str, Any]]]:
    headers: list[dict[str, Any]] = []
    first = read_header(Path(files[0]))
    normal = normal_from_iop(parse_float_list(getattr(first, "ImageOrientationPatient")))
    scalars: list[float] = []
    for index, file_name in enumerate(files):
        ds = read_header(Path(file_name))
        ipp = getattr(ds, "ImagePositionPatient", None)
        z = position_scalar(ipp, normal)
        scalars.append(z)
        headers.append(
            {
                "file": file_name,
                "index": index,
                "position_scalar": z,
                "instance_number": scalar(getattr(ds, "InstanceNumber", "")),
                "sop_instance_uid": scalar(getattr(ds, "SOPInstanceUID", "")),
            }
        )
    z_to_index = {round(z, 3): i for i, z in enumerate(scalars)}
    return normal, z_to_index, headers


def segment_label_map(ds: pydicom.Dataset) -> dict[int, str]:
    out: dict[int, str] = {}
    for item in getattr(ds, "SegmentSequence", []):
        out[int(getattr(item, "SegmentNumber"))] = scalar(getattr(item, "SegmentLabel", ""))
    return out


def label_category(label: str) -> str:
    l = label.lower()
    if "tumor" in l or "mass" in l or "necrosis" in l:
        return "tumor"
    if "liver" in l:
        return "liver"
    if "portal" in l or "hepatic" in l or "vein" in l or "aorta" in l:
        return "vessel"
    return "other"


def write_mask(mask: np.ndarray, reference: sitk.Image, path: Path) -> None:
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(path), useCompression=True)


def convert_seg_to_masks(seg_file: Path, reference_image: sitk.Image, ct_z_to_index: dict[float, int], normal: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    ds = pydicom.dcmread(str(seg_file), force=True)
    frame_array = ds.pixel_array
    if frame_array.ndim == 2:
        frame_array = frame_array[np.newaxis, :, :]
    z_size, y_size, x_size = sitk.GetArrayFromImage(reference_image).shape
    masks = {
        "tumor": np.zeros((z_size, y_size, x_size), dtype=np.uint8),
        "liver": np.zeros((z_size, y_size, x_size), dtype=np.uint8),
        "vessel": np.zeros((z_size, y_size, x_size), dtype=np.uint8),
        "multilabel": np.zeros((z_size, y_size, x_size), dtype=np.uint8),
    }
    labels = segment_label_map(ds)
    missed_frames = 0
    used_frames = 0
    category_values = {"liver": 1, "tumor": 2, "vessel": 3, "other": 4}
    for frame_index, fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        segment_number = int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        category = label_category(labels.get(segment_number, ""))
        ipp = fg.PlanePositionSequence[0].ImagePositionPatient
        key = round(position_scalar(ipp, normal), 3)
        z_index = ct_z_to_index.get(key)
        if z_index is None:
            # Tiny floating differences occur in some objects; use nearest slice.
            if not ct_z_to_index:
                missed_frames += 1
                continue
            nearest_key = min(ct_z_to_index, key=lambda k: abs(k - key))
            if abs(nearest_key - key) > 1.0:
                missed_frames += 1
                continue
            z_index = ct_z_to_index[nearest_key]
        frame = frame_array[frame_index].astype(bool)
        if frame.shape != (y_size, x_size):
            missed_frames += 1
            continue
        used_frames += 1
        masks[category][z_index][frame] = 1
        value = category_values[category]
        masks["multilabel"][z_index][frame] = np.maximum(masks["multilabel"][z_index][frame], value)
    meta = {
        "segment_labels": labels,
        "used_frames": used_frames,
        "missed_frames": missed_frames,
        "number_of_frames": int(getattr(ds, "NumberOfFrames", len(frame_array))),
    }
    return masks, meta


def lesion_components(mask: np.ndarray, reference: sitk.Image, base: dict[str, Any]) -> list[dict[str, Any]]:
    labeled, count = cc3d.connected_components(mask.astype(np.uint8), connectivity=26, return_N=True)
    spacing = reference.GetSpacing()
    voxel_volume = float(spacing[0] * spacing[1] * spacing[2])
    rows: list[dict[str, Any]] = []
    for component in range(1, count + 1):
        coords = np.argwhere(labeled == component)
        if coords.size == 0:
            continue
        zmin, ymin, xmin = coords.min(axis=0)
        zmax, ymax, xmax = coords.max(axis=0)
        center_zyx = coords.mean(axis=0)
        center_index_xyz = (int(round(center_zyx[2])), int(round(center_zyx[1])), int(round(center_zyx[0])))
        try:
            center_phys = reference.TransformIndexToPhysicalPoint(center_index_xyz)
        except Exception:  # noqa: BLE001
            center_phys = ("", "", "")
        voxels = int(coords.shape[0])
        rows.append(
            {
                **base,
                "component_index": component,
                "voxels": voxels,
                "volume_mm3": voxels * voxel_volume,
                "bbox_zyx_min": f"{int(zmin)},{int(ymin)},{int(xmin)}",
                "bbox_zyx_max": f"{int(zmax)},{int(ymax)},{int(xmax)}",
                "center_index_xyz": ",".join(str(x) for x in center_index_xyz),
                "center_physical_lps": ",".join(str(float(x)) for x in center_phys),
            }
        )
    return rows


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t").fillna("")


def select_pairs(datasets: list[str]) -> pd.DataFrame:
    ct = read_table(METADATA / "stage2_idc_ct_series_index.tsv")
    seg = read_table(METADATA / "stage2_idc_seg_series_index.tsv")
    rows: list[dict[str, Any]] = []
    for ct_row in ct.to_dict("records"):
        dataset = ct_row["dataset"]
        if dataset not in datasets:
            continue
        uid = str(ct_row["series_uid"])
        candidates = seg[(seg["dataset"] == dataset) & (seg["referenced_ct_series_uids"].astype(str).str.split(";").apply(lambda vals: uid in vals))]
        if dataset == "TCIA_CRLM":
            candidates = candidates[candidates["segment_labels"].str.contains("Liver Remnant", regex=False) & candidates["segment_labels"].str.contains("Portal", regex=False)]
        elif dataset == "HCC_TACE_SEG":
            candidates = candidates[candidates["segment_labels"].str.contains("Mass", regex=False)]
        if candidates.empty:
            rows.append({**ct_row, "pair_status": "MISSING_PRIMARY_SEG", "seg_file": "", "seg_series_uid": "", "segment_labels": ""})
            continue
        candidates = candidates.copy()
        candidates["_segment_count_num"] = pd.to_numeric(candidates["segment_count"], errors="coerce").fillna(0)
        candidates["_number_of_frames_num"] = pd.to_numeric(candidates["number_of_frames"], errors="coerce").fillna(0)
        seg_row = candidates.sort_values(["_segment_count_num", "_number_of_frames_num"], ascending=[False, False]).iloc[0].to_dict()
        rows.append(
            {
                **ct_row,
                "pair_status": "OK",
                "seg_file": seg_row["seg_file"],
                "seg_series_uid": seg_row["seg_series_uid"],
                "segment_labels": seg_row["segment_labels"],
            }
        )
    return pd.DataFrame(rows).sort_values(["dataset", "patient_id", "series_uid"]).reset_index(drop=True)


def convert_one(row: dict[str, Any], overwrite: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = row["dataset"]
    patient_id = str(row["patient_id"])
    series_uid = str(row["series_uid"])
    scan_id = f"ct_{uid_hash(series_uid)}"
    out_dir = PROCESSED / dataset / patient_id / scan_id
    out_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "dataset": dataset,
        "patient_id": patient_id,
        "scan_id": scan_id,
        "ct_series_uid": series_uid,
        "seg_series_uid": row.get("seg_series_uid", ""),
        "out_dir": rel(out_dir),
        "status": "OK",
    }
    lesion_rows: list[dict[str, Any]] = []
    try:
        if row.get("pair_status") != "OK":
            status["status"] = row.get("pair_status", "PAIR_NOT_OK")
            return status, lesion_rows
        image_path = out_dir / "image.nii.gz"
        tumor_path = out_dir / "tumor_mask.nii.gz"
        liver_path = out_dir / "liver_mask.nii.gz"
        vessel_path = out_dir / "vessel_mask.nii.gz"
        multilabel_path = out_dir / "segment_multilabel.nii.gz"
        meta_path = out_dir / "conversion_meta.json"
        if image_path.exists() and tumor_path.exists() and not overwrite:
            status["status"] = "SKIPPED_EXISTS"
            return status, lesion_rows

        series_dir = PROJECT_ROOT / str(row["series_dir"])
        reader = sitk.ImageSeriesReader()
        files = list(reader.GetGDCMSeriesFileNames(str(series_dir)))
        if not files:
            files = sorted(str(p) for p in series_dir.glob("*.dcm"))
        if not files:
            raise RuntimeError(f"No DICOM files found in {series_dir}")
        normal, z_to_index, ct_headers = read_ct_headers(files)
        reader.SetFileNames(files)
        ct_image = reader.Execute()
        sitk.WriteImage(ct_image, str(image_path), useCompression=True)

        masks, seg_meta = convert_seg_to_masks(PROJECT_ROOT / str(row["seg_file"]), ct_image, z_to_index, normal)
        write_mask(masks["tumor"], ct_image, tumor_path)
        write_mask(masks["liver"], ct_image, liver_path)
        write_mask(masks["vessel"], ct_image, vessel_path)
        write_mask(masks["multilabel"], ct_image, multilabel_path)
        meta = {
            "dataset": dataset,
            "patient_id": patient_id,
            "scan_id": scan_id,
            "ct_series_uid": series_uid,
            "seg_series_uid": row.get("seg_series_uid", ""),
            "ct_files": len(files),
            "ct_size_xyz": list(ct_image.GetSize()),
            "ct_spacing_xyz": list(ct_image.GetSpacing()),
            "ct_origin_lps": list(ct_image.GetOrigin()),
            "ct_direction": list(ct_image.GetDirection()),
            "ct_header_count": len(ct_headers),
            **seg_meta,
            "outputs": {
                "image": rel(image_path),
                "tumor_mask": rel(tumor_path),
                "liver_mask": rel(liver_path),
                "vessel_mask": rel(vessel_path),
                "segment_multilabel": rel(multilabel_path),
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        status.update(
            {
                "image_path": rel(image_path),
                "tumor_mask_path": rel(tumor_path),
                "liver_mask_path": rel(liver_path),
                "vessel_mask_path": rel(vessel_path),
                "multilabel_path": rel(multilabel_path),
                "tumor_voxels": int(masks["tumor"].sum()),
                "liver_voxels": int(masks["liver"].sum()),
                "vessel_voxels": int(masks["vessel"].sum()),
                "used_frames": seg_meta["used_frames"],
                "missed_frames": seg_meta["missed_frames"],
            }
        )
        lesion_rows = lesion_components(
            masks["tumor"],
            ct_image,
            {
                "dataset": dataset,
                "patient_id": patient_id,
                "scan_id": scan_id,
                "ct_series_uid": series_uid,
            },
        )
        status["lesion_components"] = len(lesion_rows)
    except Exception as exc:  # noqa: BLE001
        status["status"] = "FAILED"
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status, lesion_rows


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["TCIA_CRLM", "HCC_TACE_SEG"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    REPORTS.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    pairs = select_pairs(args.datasets)
    if args.limit:
        # Keep both datasets represented when possible.
        limited = []
        per_dataset = max(1, args.limit // max(1, len(args.datasets)))
        for dataset in args.datasets:
            limited.append(pairs[pairs["dataset"] == dataset].head(per_dataset))
        pairs = pd.concat(limited, ignore_index=True).head(args.limit)

    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pair_path = METADATA / f"stage2_idc_conversion_pairs_{tag}.tsv"
    pairs.to_csv(pair_path, sep="\t", index=False)
    print(f"[{utc_now()}] selected_pairs rows={len(pairs)} path={rel(pair_path)}", flush=True)

    status_rows: list[dict[str, Any]] = []
    lesion_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(convert_one, row, args.overwrite) for row in pairs.to_dict("records")]
        for future in as_completed(futures):
            status, lesions = future.result()
            status_rows.append(status)
            lesion_rows.extend(lesions)
            print(f"[{utc_now()}] {status.get('dataset')} {status.get('patient_id')} {status.get('scan_id')} {status.get('status')} lesions={status.get('lesion_components', 0)}", flush=True)

    status_rows.sort(key=lambda r: (r.get("dataset", ""), r.get("patient_id", ""), r.get("scan_id", "")))
    lesion_rows.sort(key=lambda r: (r.get("dataset", ""), r.get("patient_id", ""), r.get("scan_id", ""), int(r.get("component_index", 0))))
    status_path = METADATA / f"stage2_idc_conversion_status_{tag}.tsv"
    lesion_path = METADATA / f"stage2_idc_lesion_components_{tag}.tsv"
    write_tsv(status_path, status_rows)
    write_tsv(lesion_path, lesion_rows)

    status_counts = pd.Series([r["status"] for r in status_rows]).value_counts().to_dict() if status_rows else {}
    failed = int(status_counts.get("FAILED", 0))
    missing_primary = int(status_counts.get("MISSING_PRIMARY_SEG", 0))
    warnings: list[str] = []
    if missing_primary:
        warnings.append(
            f"{missing_primary} CT series had no safe primary SEG pairing and were excluded from usable converted outputs."
        )
    overall_status = "PASS"
    if failed:
        overall_status = "FAILED"
    elif missing_primary:
        overall_status = "PASS_WITH_WARNINGS"
    summary = {
        "created_at": utc_now(),
        "tag": tag,
        "datasets": args.datasets,
        "limit": args.limit,
        "jobs": args.jobs,
        "pairs": len(pairs),
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "warnings": warnings,
        "lesion_components": len(lesion_rows),
        "pair_path": rel(pair_path),
        "status_path": rel(status_path),
        "lesion_path": rel(lesion_path),
        "overall_status": overall_status,
    }
    summary_path = REPORTS / f"stage2_idc_conversion_summary_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if summary["overall_status"] == "FAILED":
        raise SystemExit("IDC conversion had failures.")


if __name__ == "__main__":
    main()

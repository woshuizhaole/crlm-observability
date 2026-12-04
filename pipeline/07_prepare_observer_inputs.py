#!/usr/bin/env python3
"""Prepare the development-cohort (TCIA CRLM) observer-ensemble inputs.

This script performs only the data preparation:
- patient-level 5-fold split for TCIA_CRLM;
- liver bbox + margin crop;
- resampling to the fixed observer-ensemble spacing (1 x 1 x 2.5 mm);
- HU clipping and liver-region robust z-score normalization;
- path and shape QC for the cached observer input.
"""

from __future__ import annotations

import sys
import argparse
import csv
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from sklearn.model_selection import KFold, StratifiedKFold


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
METADATA = PROJECT_ROOT / "metadata"
REPORTS = PROJECT_ROOT / "reports" / "qc"
SPLITS = PROJECT_ROOT / "splits"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data_processed" / "stage3_tcia_crlm_observer_input"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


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


def fmt_tuple(values: Any) -> str:
    return "x".join(str(x) for x in values)


def fmt_float_tuple(values: Any) -> str:
    return "x".join(f"{float(x):.6g}" for x in values)


def read_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    scan = pd.read_parquet(METADATA / "stage2_processed_scan_table_current.parquet")
    lesion = pd.read_parquet(METADATA / "stage2_lesion_table_current.parquet")
    return scan.fillna(""), lesion.fillna("")


def build_split(scan: pd.DataFrame, lesion: pd.DataFrame, folds: int, seed: int) -> pd.DataFrame:
    tcia = scan[(scan["dataset"] == "TCIA_CRLM") & (scan["status"] == "OK")].copy()
    if tcia.empty:
        raise RuntimeError("No TCIA_CRLM OK scans found in Stage 2 current table")
    lesion_counts = lesion[lesion["dataset"] == "TCIA_CRLM"].groupby(["patient_id", "scan_id"]).size().rename("lesion_count")
    tcia = tcia.merge(lesion_counts.reset_index(), on=["patient_id", "scan_id"], how="left")
    tcia["lesion_count"] = tcia["lesion_count"].fillna(0).astype(int)
    tcia = tcia.sort_values(["patient_id", "scan_id"]).reset_index(drop=True)
    strata = tcia["lesion_count"].clip(upper=4).astype(int).to_numpy()
    indices = np.arange(len(tcia))
    if pd.Series(strata).value_counts().min() >= folds:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        fold_iter = splitter.split(indices, strata)
        split_method = "StratifiedKFold_lesion_count_clipped_to_4"
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        fold_iter = splitter.split(indices)
        split_method = "KFold_patient_level"
    tcia["fold"] = -1
    for fold, (_, val_idx) in enumerate(fold_iter):
        tcia.loc[val_idx, "fold"] = fold
    if (tcia["fold"] < 0).any():
        raise RuntimeError("Failed to assign all TCIA_CRLM scans to folds")
    tcia["split_method"] = split_method
    return tcia


def bbox_with_margin(mask_arr: np.ndarray, spacing_xyz: tuple[float, float, float], margin_mm: float) -> tuple[list[int], list[int]]:
    coords = np.argwhere(mask_arr > 0)
    if coords.size == 0:
        raise RuntimeError("liver mask is empty")
    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0)
    mx = int(math.ceil(margin_mm / float(spacing_xyz[0])))
    my = int(math.ceil(margin_mm / float(spacing_xyz[1])))
    mz = int(math.ceil(margin_mm / float(spacing_xyz[2])))
    shape = mask_arr.shape
    zmin = max(0, int(zmin) - mz)
    ymin = max(0, int(ymin) - my)
    xmin = max(0, int(xmin) - mx)
    zmax = min(shape[0] - 1, int(zmax) + mz)
    ymax = min(shape[1] - 1, int(ymax) + my)
    xmax = min(shape[2] - 1, int(xmax) + mx)
    return [int(xmin), int(ymin), int(zmin)], [int(xmax), int(ymax), int(zmax)]


def crop_image(img: sitk.Image, xyz_min: list[int], xyz_max: list[int]) -> sitk.Image:
    size = [int(xyz_max[i] - xyz_min[i] + 1) for i in range(3)]
    return sitk.RegionOfInterest(img, size=size, index=[int(x) for x in xyz_min])


def resample(img: sitk.Image, spacing_xyz: tuple[float, float, float], is_mask: bool) -> sitk.Image:
    original_size = np.array(img.GetSize(), dtype=np.float64)
    original_spacing = np.array(img.GetSpacing(), dtype=np.float64)
    target_spacing = np.array(spacing_xyz, dtype=np.float64)
    new_size = np.maximum(np.round(original_size * original_spacing / target_spacing).astype(int), 1)
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing([float(x) for x in target_spacing])
    resampler.SetSize([int(x) for x in new_size])
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0 if is_mask else -150)
    return resampler.Execute(img)


def normalize_image(image: sitk.Image, liver: sitk.Image, hu_min: float, hu_max: float, z_clip: tuple[float, float]) -> sitk.Image:
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    liver_arr = sitk.GetArrayFromImage(liver) > 0
    arr = np.clip(arr, hu_min, hu_max)
    values = arr[liver_arr]
    if values.size < 100:
        values = arr.reshape(-1)
    median = float(np.median(values))
    q25, q75 = np.percentile(values, [25, 75])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < 1e-3:
        scale = float(np.std(values))
    if not np.isfinite(scale) or scale < 1e-3:
        scale = 1.0
    arr = (arr - median) / scale
    arr = np.clip(arr, z_clip[0], z_clip[1]).astype(np.float32)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(image)
    return out


def process_case(record: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    patient = str(record["patient_id"])
    scan_id = str(record["scan_id"])
    out_dir = Path(args.output_root) / patient / scan_id
    image_out = out_dir / "image.nii.gz"
    label_out = out_dir / "tumor_mask.nii.gz"
    liver_out = out_dir / "liver_mask.nii.gz"
    status: dict[str, Any] = {
        "dataset": "TCIA_CRLM",
        "patient_id": patient,
        "scan_id": scan_id,
        "fold": int(record["fold"]),
        "lesion_count": int(record["lesion_count"]),
        "source_image_path": record["image_path"],
        "source_tumor_mask_path": record["tumor_mask_path"],
        "source_liver_mask_path": record["liver_mask_path"],
        "image_path": rel(image_out),
        "tumor_mask_path": rel(label_out),
        "liver_mask_path": rel(liver_out),
    }
    try:
        if not args.overwrite and image_out.exists() and label_out.exists() and liver_out.exists():
            img = sitk.ReadImage(str(image_out))
            lab = sitk.ReadImage(str(label_out))
            status.update(
                {
                    "status": "REUSED",
                    "output_shape": fmt_tuple(img.GetSize()),
                    "output_spacing": fmt_float_tuple(img.GetSpacing()),
                    "tumor_voxels": int((sitk.GetArrayFromImage(lab) > 0).sum()),
                }
            )
            return status
        image = sitk.ReadImage(str(PROJECT_ROOT / record["image_path"]))
        label = sitk.ReadImage(str(PROJECT_ROOT / record["tumor_mask_path"]))
        liver = sitk.ReadImage(str(PROJECT_ROOT / record["liver_mask_path"]))
        liver_arr = sitk.GetArrayFromImage(liver)
        xyz_min, xyz_max = bbox_with_margin(liver_arr, image.GetSpacing(), float(args.margin_mm))
        image_crop = crop_image(image, xyz_min, xyz_max)
        label_crop = crop_image(label, xyz_min, xyz_max)
        liver_crop = crop_image(liver, xyz_min, xyz_max)
        spacing = tuple(float(x) for x in args.spacing)
        image_rs = resample(image_crop, spacing, is_mask=False)
        label_rs = resample(label_crop, spacing, is_mask=True)
        liver_rs = resample(liver_crop, spacing, is_mask=True)
        image_norm = normalize_image(image_rs, liver_rs, float(args.hu_min), float(args.hu_max), (float(args.z_min), float(args.z_max)))
        label_arr = (sitk.GetArrayFromImage(label_rs) > 0).astype(np.uint8)
        liver_rs_arr = (sitk.GetArrayFromImage(liver_rs) > 0).astype(np.uint8)
        label_bin = sitk.GetImageFromArray(label_arr)
        label_bin.CopyInformation(label_rs)
        liver_bin = sitk.GetImageFromArray(liver_rs_arr)
        liver_bin.CopyInformation(liver_rs)
        out_dir.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image_norm, str(image_out), True)
        sitk.WriteImage(label_bin, str(label_out), True)
        sitk.WriteImage(liver_bin, str(liver_out), True)
        status.update(
            {
                "status": "OK",
                "source_shape": fmt_tuple(image.GetSize()),
                "source_spacing": fmt_float_tuple(image.GetSpacing()),
                "crop_xyz_min": ",".join(str(x) for x in xyz_min),
                "crop_xyz_max": ",".join(str(x) for x in xyz_max),
                "output_shape": fmt_tuple(image_norm.GetSize()),
                "output_spacing": fmt_float_tuple(image_norm.GetSpacing()),
                "tumor_voxels": int(label_arr.sum()),
                "liver_voxels": int(liver_rs_arr.sum()),
            }
        )
        return status
    except Exception as exc:  # noqa: BLE001
        status.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260609)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--margin-mm", type=float, default=10.0)
    parser.add_argument("--spacing", type=float, nargs=3, default=[1.0, 1.0, 2.5])
    parser.add_argument("--hu-min", type=float, default=-150.0)
    parser.add_argument("--hu-max", type=float, default=250.0)
    parser.add_argument("--z-min", type=float, default=-5.0)
    parser.add_argument("--z-max", type=float, default=5.0)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    args.output_root = str(PROJECT_ROOT / args.output_root) if not Path(args.output_root).is_absolute() else args.output_root
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    scan, lesion = read_tables()
    split = build_split(scan, lesion, args.folds, args.seed)
    split_path = SPLITS / "stage3_tcia_crlm_5fold.csv"
    SPLITS.mkdir(parents=True, exist_ok=True)
    split.to_csv(split_path, index=False)

    records = split.to_dict("records")
    if args.limit:
        records = records[: args.limit]
    rows: list[dict[str, Any]] = []
    total = len(records)
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(process_case, record, args) for record in records]
        for i, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            if i == 1 or i == total or i % 25 == 0:
                print(f"[{utc_now()}] prepared {i}/{total} TCIA_CRLM cases", flush=True)
    rows.sort(key=lambda r: (int(r.get("fold", 0)), str(r.get("patient_id", "")), str(r.get("scan_id", ""))))
    manifest_path = METADATA / f"stage3_tcia_crlm_observer_manifest_{tag}.tsv"
    write_tsv(manifest_path, rows)
    manifest_df = pd.DataFrame(rows)
    manifest_df.to_parquet(manifest_path.with_suffix(".parquet"), index=False)
    current_tsv = METADATA / "stage3_tcia_crlm_observer_manifest_current.tsv"
    current_parquet = METADATA / "stage3_tcia_crlm_observer_manifest_current.parquet"
    if not args.limit:
        manifest_df.to_csv(current_tsv, sep="\t", index=False)
        manifest_df.to_parquet(current_parquet, index=False)
    status_counts = manifest_df["status"].value_counts().to_dict() if not manifest_df.empty else {}
    fold_counts = split.groupby("fold").agg(cases=("patient_id", "count"), lesions=("lesion_count", "sum")).reset_index().to_dict("records")
    missing_paths: list[str] = []
    for col in ["image_path", "tumor_mask_path", "liver_mask_path"]:
        for value in manifest_df.get(col, []):
            if value and not (PROJECT_ROOT / str(value)).exists():
                missing_paths.append(str(value))
    summary = {
        "created_at": utc_now(),
        "tag": tag,
        "status": "FAILED" if status_counts.get("FAILED", 0) or missing_paths else ("PASS_WITH_REUSE" if status_counts.get("REUSED", 0) else "PASS"),
        "input_scan_rows": int(len(split)),
        "processed_rows": int(len(manifest_df)),
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "fold_counts": [{str(k): int(v) if isinstance(v, (int, np.integer)) else v for k, v in row.items()} for row in fold_counts],
        "split_path": rel(split_path),
        "manifest_tsv": rel(manifest_path),
        "manifest_parquet": rel(manifest_path.with_suffix(".parquet")),
        "current_manifest_tsv": rel(current_tsv) if not args.limit else "",
        "current_manifest_parquet": rel(current_parquet) if not args.limit else "",
        "output_root": rel(Path(args.output_root)),
        "missing_path_count": len(missing_paths),
        "missing_paths_first20": missing_paths[:20],
        "preprocessing": {
            "liver_bbox_margin_mm": float(args.margin_mm),
            "hu_clip": [float(args.hu_min), float(args.hu_max)],
            "robust_zscore_clip": [float(args.z_min), float(args.z_max)],
            "resample_spacing_mm": [float(x) for x in args.spacing],
        },
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS / f"stage3_prepare_tcia_crlm_summary_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (REPORTS / "stage3_prepare_tcia_crlm_summary_current.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extract lesion-anchored features (geometry, local contrast and appearance, location, patient context, acquisition).

The feature table is lesion-anchored and may use the reference lesion component for
feature extraction. Observability columns (pipeline/13_observability_labels.py) are copied only as targets
and are excluded by the lesion-feature model (observability/predictor.py).
"""

from __future__ import annotations

import sys
import argparse
import csv
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_gradient_magnitude
from scipy.spatial.distance import jensenshannon
from skimage import measure


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
RESULTS = PROJECT_ROOT / "results" / "features"
REPORTS = PROJECT_ROOT / "reports" / "qc"
FAMILIES = ["SegResNet", "DynUNet", "SwinUNETR"]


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
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_table_both(path: Path, rows: list[dict[str, Any]]) -> None:
    write_tsv(path, rows)
    pd.DataFrame(rows).to_parquet(path.with_suffix(".parquet"), index=False)


def read_image(path: str | Path) -> tuple[np.ndarray, sitk.Image]:
    img = sitk.ReadImage(str(PROJECT_ROOT / path if not Path(path).is_absolute() else path))
    return sitk.GetArrayFromImage(img), img


def parse_triplet(text: Any, sep: str = ",") -> list[float] | None:
    if text is None:
        return None
    value = str(text).strip()
    if not value:
        return None
    value = value.replace("x", sep)
    try:
        parts = [float(x) for x in value.split(sep) if str(x).strip()]
    except ValueError:
        return None
    return parts if len(parts) == 3 and all(np.isfinite(parts)) else None


def parse_numeric(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text:
        return math.nan
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else math.nan


def parse_pixel_spacing(value: Any) -> tuple[float, float]:
    if value is None:
        return math.nan, math.nan
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
        return float(value[0]), float(value[1])
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(value))
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return math.nan, math.nan


def fmt_triplet(values: np.ndarray | list[float]) -> str:
    return ",".join(f"{float(x):.6g}" for x in values)


def bbox_from_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        empty = np.asarray([-1, -1, -1], dtype=int)
        return empty, empty
    return coords.min(axis=0).astype(int), coords.max(axis=0).astype(int)


def crop_slices(mask: np.ndarray, pad: int = 2) -> tuple[slice, slice, slice]:
    lo, hi = bbox_from_mask(mask)
    if lo[0] < 0:
        return (slice(0, 0), slice(0, 0), slice(0, 0))
    lo = np.maximum(lo - pad, 0)
    hi = np.minimum(hi + pad, np.asarray(mask.shape) - 1)
    return tuple(slice(int(lo[i]), int(hi[i]) + 1) for i in range(3))  # type: ignore[return-value]


def physical_structure(spacing_zyx: tuple[float, float, float], radius_mm: float) -> np.ndarray:
    if radius_mm <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    ranges = [range(-int(math.ceil(radius_mm / s)), int(math.ceil(radius_mm / s)) + 1) for s in spacing_zyx]
    shape = [len(r) for r in ranges]
    structure = np.zeros(shape, dtype=bool)
    for iz, dz in enumerate(ranges[0]):
        for iy, dy in enumerate(ranges[1]):
            for ix, dx in enumerate(ranges[2]):
                distance = math.sqrt((dz * spacing_zyx[0]) ** 2 + (dy * spacing_zyx[1]) ** 2 + (dx * spacing_zyx[2]) ** 2)
                if distance <= radius_mm + 1e-9:
                    structure[iz, iy, ix] = True
    return structure


def surface_area_mm2(mask: np.ndarray, spacing_zyx: tuple[float, float, float]) -> float:
    if int(mask.sum()) < 2:
        return 0.0
    cropped = np.pad(mask[crop_slices(mask, pad=1)].astype(np.uint8), 1)
    try:
        verts, faces, _, _ = measure.marching_cubes(cropped, level=0.5, spacing=spacing_zyx)
        return float(measure.mesh_surface_area(verts, faces))
    except Exception:
        boundary = np.logical_xor(cropped > 0, binary_erosion(cropped > 0))
        return float(boundary.sum() * np.mean([spacing_zyx[0] * spacing_zyx[1], spacing_zyx[0] * spacing_zyx[2], spacing_zyx[1] * spacing_zyx[2]]))


def histogram_features(values: np.ndarray, prefix: str) -> dict[str, float]:
    if values.size == 0:
        return {f"{prefix}_{name}": math.nan for name in ["mean", "median", "sd", "q10", "q90", "iqr", "min", "max"]}
    q10, q25, q75, q90 = np.percentile(values, [10, 25, 75, 90])
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_sd": float(np.std(values)),
        f"{prefix}_q10": float(q10),
        f"{prefix}_q90": float(q90),
        f"{prefix}_iqr": float(q75 - q25),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
    }


def glcm_glrlm_proxy(image: np.ndarray, mask: np.ndarray, bins: int = 16) -> dict[str, float]:
    if int(mask.sum()) < 2:
        return {k: math.nan for k in ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_entropy", "glrlm_sre", "glrlm_lre", "glrlm_gln", "glrlm_rln"]}
    cropped_mask = mask[crop_slices(mask, pad=1)]
    cropped_img = image[crop_slices(mask, pad=1)]
    q = np.clip(((np.clip(cropped_img, -5, 5) + 5.0) / 10.0 * bins).astype(int), 0, bins - 1)
    matrix = np.zeros((bins, bins), dtype=np.float64)
    for axis in range(3):
        sl1 = [slice(None), slice(None), slice(None)]
        sl2 = [slice(None), slice(None), slice(None)]
        sl1[axis] = slice(0, -1)
        sl2[axis] = slice(1, None)
        m = cropped_mask[tuple(sl1)] & cropped_mask[tuple(sl2)]
        if m.any():
            a = q[tuple(sl1)][m]
            b = q[tuple(sl2)][m]
            np.add.at(matrix, (a, b), 1)
            np.add.at(matrix, (b, a), 1)
    total = matrix.sum()
    if total > 0:
        p = matrix / total
        i, j = np.indices(p.shape)
        glcm = {
            "glcm_contrast": float(np.sum(p * (i - j) ** 2)),
            "glcm_homogeneity": float(np.sum(p / (1.0 + np.abs(i - j)))),
            "glcm_energy": float(np.sum(p**2)),
            "glcm_entropy": float(-np.sum(p[p > 0] * np.log2(p[p > 0]))),
        }
    else:
        glcm = {k: math.nan for k in ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_entropy"]}

    run_counts: dict[tuple[int, int], int] = {}
    for axis in range(3):
        moved_q = np.moveaxis(q, axis, -1)
        moved_m = np.moveaxis(cropped_mask, axis, -1)
        for idx in np.ndindex(moved_m.shape[:-1]):
            line_mask = moved_m[idx]
            line_q = moved_q[idx]
            run_gray = None
            run_len = 0
            for is_in, gray in zip(line_mask, line_q):
                if not is_in:
                    if run_gray is not None and run_len:
                        run_counts[(int(run_gray), int(run_len))] = run_counts.get((int(run_gray), int(run_len)), 0) + 1
                    run_gray = None
                    run_len = 0
                    continue
                if run_gray is None or int(gray) != int(run_gray):
                    if run_gray is not None and run_len:
                        run_counts[(int(run_gray), int(run_len))] = run_counts.get((int(run_gray), int(run_len)), 0) + 1
                    run_gray = int(gray)
                    run_len = 1
                else:
                    run_len += 1
            if run_gray is not None and run_len:
                run_counts[(int(run_gray), int(run_len))] = run_counts.get((int(run_gray), int(run_len)), 0) + 1
    run_total = float(sum(run_counts.values()))
    if run_total <= 0:
        glrlm = {k: math.nan for k in ["glrlm_sre", "glrlm_lre", "glrlm_gln", "glrlm_rln"]}
    else:
        sre = sum(count / (length**2) for (_, length), count in run_counts.items()) / run_total
        lre = sum(count * (length**2) for (_, length), count in run_counts.items()) / run_total
        gray_totals: dict[int, float] = {}
        run_totals: dict[int, float] = {}
        for (gray, length), count in run_counts.items():
            gray_totals[gray] = gray_totals.get(gray, 0.0) + count
            run_totals[length] = run_totals.get(length, 0.0) + count
        glrlm = {
            "glrlm_sre": float(sre),
            "glrlm_lre": float(lre),
            "glrlm_gln": float(sum(v * v for v in gray_totals.values()) / run_total),
            "glrlm_rln": float(sum(v * v for v in run_totals.values()) / run_total),
        }
    return {**glcm, **glrlm}


def crop_resample_mask(source_mask_path: str, manifest_row: pd.Series, reference_img: sitk.Image) -> np.ndarray | None:
    if not source_mask_path:
        return None
    path = PROJECT_ROOT / str(source_mask_path)
    if not path.exists():
        return None
    try:
        source = sitk.ReadImage(str(path))
        xyz_min = [int(float(x)) for x in str(manifest_row.get("crop_xyz_min", "")).split(",") if x != ""]
        xyz_max = [int(float(x)) for x in str(manifest_row.get("crop_xyz_max", "")).split(",") if x != ""]
        if len(xyz_min) != 3 or len(xyz_max) != 3:
            return None
        size = [int(xyz_max[i] - xyz_min[i] + 1) for i in range(3)]
        cropped = sitk.RegionOfInterest(source, size=size, index=xyz_min)
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(reference_img)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
        arr = sitk.GetArrayFromImage(resampler.Execute(cropped)) > 0
        return arr
    except Exception:
        return None


def kernel_group(value: Any) -> str:
    text = str(value).lower()
    if not text:
        return "missing"
    if any(token in text for token in ["bone", "sharp", "lung", "edge", "b70", "b80"]):
        return "sharp"
    if any(token in text for token in ["soft", "smooth", "standard", "body", "b30", "b31", "b40"]):
        return "standard_or_smooth"
    return "other"


def first_nonempty(series: pd.Series) -> Any:
    for item in series:
        if str(item).strip() not in {"", "nan", "None"}:
            return item
    return ""


def build_scan_metadata(scan_table: pd.DataFrame, series_table: pd.DataFrame) -> pd.DataFrame:
    scan_tcia = scan_table[scan_table["dataset"] == "TCIA_CRLM"].copy()
    series_tcia = series_table[series_table["dataset"] == "TCIA_CRLM"].copy()
    if "metadata_source" in series_tcia.columns:
        ct_rows = series_tcia[series_tcia["metadata_source"].astype(str).str.contains("CT_HEADER", na=False)].copy()
        if not ct_rows.empty:
            series_tcia = ct_rows
    series_by_uid = series_tcia.groupby(["patient_id", "series_uid"], dropna=False).agg(first_nonempty).reset_index()
    merged = scan_tcia.merge(
        series_by_uid,
        left_on=["patient_id", "ct_series_uid"],
        right_on=["patient_id", "series_uid"],
        how="left",
        suffixes=("", "_series"),
    )
    if merged.get("slice_thickness", pd.Series(dtype=object)).astype(str).str.strip().eq("").mean() > 0.5:
        series_by_scan = series_tcia.groupby(["patient_id", "scan_id"], dropna=False).agg(first_nonempty).reset_index()
        merged_scan = scan_tcia.merge(series_by_scan, on=["patient_id", "scan_id"], how="left", suffixes=("", "_series"))
        for col in merged_scan.columns:
            if col not in merged.columns:
                merged[col] = merged_scan[col]
            elif col not in {"patient_id", "scan_id"}:
                missing = merged[col].astype(str).str.strip().eq("")
                merged.loc[missing, col] = merged_scan.loc[missing, col]
    rows = []
    for _, row in merged.iterrows():
        px, py = parse_pixel_spacing(row.get("pixel_spacing", ""))
        rows.append(
            {
                "patient_id": str(row["patient_id"]),
                "scan_id": str(row["scan_id"]),
                "ct_series_uid": str(row.get("ct_series_uid", "")),
                "source_vessel_mask_path": str(row.get("vessel_mask_path", "")),
                "source_image_zooms": str(row.get("image_zooms", "")),
                "acq_pixel_spacing_x_mm": px,
                "acq_pixel_spacing_y_mm": py,
                "acq_mean_inplane_spacing_mm": float(np.nanmean([px, py])) if np.isfinite(px) or np.isfinite(py) else math.nan,
                "acq_slice_thickness_mm": parse_numeric(row.get("slice_thickness", "")),
                "acq_spacing_between_slices_mm": parse_numeric(row.get("spacing_between_slices", "")),
                "acq_kvp": parse_numeric(row.get("kvp", "")),
                "acq_tube_current": parse_numeric(row.get("tube_current", "")),
                "acq_exposure": parse_numeric(row.get("exposure", "")),
                "acq_ctdi_vol": parse_numeric(row.get("ctdi_vol", "")),
                "acq_kernel_raw": str(row.get("convolution_kernel", "")),
                "acq_kernel_group": kernel_group(row.get("convolution_kernel", "")),
                "acq_manufacturer": str(row.get("manufacturer", "")) or "missing",
                "acq_model": str(row.get("manufacturer_model", "")) or "missing",
                "acq_series_description": str(row.get("series_description", "")),
                "acq_phase": "PVP_or_portal_venous_TCIA_CRLM",
            }
        )
    return pd.DataFrame(rows)


def process_scan(
    scan_id: str,
    labels: pd.DataFrame,
    manifest_row: pd.Series,
    scan_meta: dict[str, Any],
    burden_by_scan: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    image, image_img = read_image(manifest_row["image_path"])
    tumor, _ = read_image(manifest_row["tumor_mask_path"])
    liver, _ = read_image(manifest_row["liver_mask_path"])
    image = image.astype(np.float32)
    tumor = tumor > 0
    liver = liver > 0
    gt_labels, _ = cc3d.connected_components(tumor.astype(np.uint8), connectivity=26, return_N=True)
    spacing_xyz = tuple(float(x) for x in image_img.GetSpacing())
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    voxel_volume = float(np.prod(spacing_xyz))
    struct_1 = physical_structure(spacing_zyx, 1.5)
    struct_3 = physical_structure(spacing_zyx, 3.0)
    struct_5 = physical_structure(spacing_zyx, 5.0)
    gradient = gaussian_gradient_magnitude(image, sigma=1.0)
    liver_dt = distance_transform_edt(liver, sampling=spacing_zyx)
    vessel = crop_resample_mask(str(scan_meta.get("source_vessel_mask_path", "")), manifest_row, image_img)
    vessel_dt = distance_transform_edt(~vessel, sampling=spacing_zyx) if vessel is not None and vessel.any() else None
    liver_coords = np.argwhere(liver)
    liver_lo = liver_coords.min(axis=0) if liver_coords.size else np.zeros(3)
    liver_hi = liver_coords.max(axis=0) if liver_coords.size else np.asarray(image.shape) - 1
    liver_values = image[liver]
    liver_median = float(np.median(liver_values)) if liver_values.size else math.nan
    liver_noise = float(np.std(liver_values)) if liver_values.size else math.nan
    rows: list[dict[str, Any]] = []
    for _, label_row in labels.sort_values("gt_component_index").iterrows():
        component = int(label_row["gt_component_index"])
        lesion = gt_labels == component
        if not lesion.any():
            rows.append({"lesion_id": label_row["lesion_id"], "feature_extraction_status": "FAILED_EMPTY_COMPONENT"})
            continue
        values = image[lesion]
        lesion_voxels = int(lesion.sum())
        volume_mm3 = float(lesion_voxels * voxel_volume)
        bbox_min, bbox_max = bbox_from_mask(lesion)
        extents_vox = bbox_max - bbox_min + 1
        extents_mm = np.asarray([extents_vox[2] * spacing_xyz[0], extents_vox[1] * spacing_xyz[1], extents_vox[0] * spacing_xyz[2]], dtype=float)
        long_axis = float(np.max(extents_mm))
        equiv_diameter = float((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0)) if volume_mm3 > 0 else 0.0
        surface = surface_area_mm2(lesion, spacing_zyx)
        sphericity = float((math.pi ** (1.0 / 3.0)) * ((6.0 * volume_mm3) ** (2.0 / 3.0)) / surface) if surface > 0 and volume_mm3 > 0 else math.nan
        shell3 = binary_dilation(lesion, structure=struct_3) & liver & ~lesion
        shell5 = binary_dilation(lesion, structure=struct_5) & liver & ~lesion
        boundary = (binary_dilation(lesion, structure=struct_1) ^ binary_erosion(lesion, structure=struct_1)) & liver
        shell_values = image[shell5] if shell5.any() else image[shell3]
        lesion_mean = float(np.mean(values))
        shell_mean = float(np.mean(shell_values)) if shell_values.size else math.nan
        shell_sd = float(np.std(shell_values)) if shell_values.size else math.nan
        abs_contrast = float(abs(lesion_mean - shell_mean)) if np.isfinite(shell_mean) else math.nan
        cnr = float(abs_contrast / shell_sd) if np.isfinite(abs_contrast) and np.isfinite(shell_sd) and shell_sd > 1e-6 else math.nan
        hist_l, _ = np.histogram(values, bins=32, range=(-5, 5), density=False)
        hist_s, _ = np.histogram(shell_values, bins=32, range=(-5, 5), density=False) if shell_values.size else (np.zeros(32), None)
        hist_l = hist_l.astype(float) + 1e-9
        hist_s = hist_s.astype(float) + 1e-9
        js = float(jensenshannon(hist_l / hist_l.sum(), hist_s / hist_s.sum(), base=2.0) ** 2)
        center = np.argwhere(lesion).mean(axis=0)
        rel_center = (center - liver_lo) / np.maximum(liver_hi - liver_lo, 1)
        min_capsule = float(np.min(liver_dt[lesion])) if liver_dt.size else math.nan
        min_vessel = float(np.min(vessel_dt[lesion])) if vessel_dt is not None else math.nan
        row: dict[str, Any] = {
            "lesion_id": str(label_row["lesion_id"]),
            "dataset": str(label_row["dataset"]),
            "patient_id": str(label_row["patient_id"]),
            "scan_id": str(label_row["scan_id"]),
            "observer_manifest_fold": int(label_row["observer_manifest_fold"]),
            "gt_component_index": component,
            "stage3_image_path": str(manifest_row["image_path"]),
            "stage3_liver_mask_path": str(manifest_row["liver_mask_path"]),
            "feature_extraction_status": "OK",
            "lesion_voxels": lesion_voxels,
            "lesion_volume_mm3": volume_mm3,
            "lesion_log10_volume_mm3": float(math.log10(volume_mm3 + 1.0)),
            "lesion_equivalent_diameter_mm": equiv_diameter,
            "lesion_long_axis_bbox_mm": long_axis,
            "lesion_bbox_extent_x_mm": float(extents_mm[0]),
            "lesion_bbox_extent_y_mm": float(extents_mm[1]),
            "lesion_bbox_extent_z_mm": float(extents_mm[2]),
            "lesion_surface_area_mm2": surface,
            "lesion_sphericity": sphericity,
            "lesion_surface_to_volume": float(surface / volume_mm3) if volume_mm3 > 0 else math.nan,
            "lesion_center_index_zyx": fmt_triplet(center),
            "lesion_center_liver_rel_z": float(rel_center[0]),
            "lesion_center_liver_rel_y": float(rel_center[1]),
            "lesion_center_liver_rel_x": float(rel_center[2]),
            "lesion_liver_half_x": "left_index_half" if rel_center[2] < 0.5 else "right_index_half",
            "lesion_liver_level_z": "inferior" if rel_center[0] < 0.33 else ("mid" if rel_center[0] < 0.67 else "superior"),
            "lesion_mean_minus_shell_mean": float(lesion_mean - shell_mean) if np.isfinite(shell_mean) else math.nan,
            "lesion_abs_contrast_to_shell": abs_contrast,
            "lesion_shell_noise_sd": shell_sd,
            "lesion_cnr_proxy": cnr,
            "lesion_shell_js_divergence": js,
            "lesion_boundary_gradient_mean": float(np.mean(gradient[boundary])) if boundary.any() else math.nan,
            "lesion_boundary_gradient_q90": float(np.quantile(gradient[boundary], 0.90)) if boundary.any() else math.nan,
            "scan_liver_median_intensity": liver_median,
            "scan_liver_noise_sd": liver_noise,
            "distance_to_liver_capsule_mm": min_capsule,
            "subcapsular_lt5mm": bool(np.isfinite(min_capsule) and min_capsule < 5.0),
            "distance_to_vessel_mm": min_vessel,
            "vessel_adjacent_lt3mm": bool(np.isfinite(min_vessel) and min_vessel < 3.0),
            **histogram_features(values, "lesion_intensity"),
            **histogram_features(shell_values, "shell5mm_intensity"),
            **glcm_glrlm_proxy(image, lesion),
            **burden_by_scan[str(scan_id)],
        }
        for key, value in scan_meta.items():
            if key not in {"source_vessel_mask_path"}:
                row[key] = value
        for target in [
            "O_det",
            "O_seg_surface_dice2mm",
            "O_seg_dice",
            "O_comb",
            "n_detected",
            "n_observers",
            "raw_detection_rate",
            "low_observability_bottom10",
            "low_observability_bottom20",
            "low_observability_bottom30",
        ]:
            row[f"target_{target}"] = label_row[target]
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="results/observability/observability_scores_current.parquet")
    parser.add_argument("--manifest", default="metadata/stage3_tcia_crlm_observer_manifest_current.parquet")
    parser.add_argument("--scan-table", default="metadata/stage2_scan_table_current.parquet")
    parser.add_argument("--series-table", default="metadata/stage2_series_metadata_current.parquet")
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--limit-scans", type=int, default=0)
    parser.add_argument("--tag", default=datetime.now().strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--write-current", action="store_true")
    args = parser.parse_args()

    labels = pd.read_parquet(PROJECT_ROOT / args.labels).fillna("")
    manifest = pd.read_parquet(PROJECT_ROOT / args.manifest).fillna("")
    scan_table = pd.read_parquet(PROJECT_ROOT / args.scan_table).fillna("")
    series_table = pd.read_parquet(PROJECT_ROOT / args.series_table).fillna("")
    scan_meta = build_scan_metadata(scan_table, series_table)
    scan_meta_by_scan = {str(row["scan_id"]): row.to_dict() for _, row in scan_meta.iterrows()}
    manifest_by_scan = {str(row["scan_id"]): row for _, row in manifest.iterrows()}
    burden = labels.groupby("scan_id").agg(
        scan_lesion_count=("lesion_id", "count"),
        scan_total_tumor_volume_mm3=("gt_volume_mm3", "sum"),
        scan_largest_lesion_volume_mm3=("gt_volume_mm3", "max"),
    )
    burden["scan_log10_total_tumor_volume_mm3"] = np.log10(burden["scan_total_tumor_volume_mm3"].astype(float) + 1.0)
    burden_by_scan = {str(idx): row.to_dict() for idx, row in burden.iterrows()}

    scan_ids = sorted(labels["scan_id"].astype(str).unique())
    if args.limit_scans:
        scan_ids = scan_ids[: args.limit_scans]
    rows: list[dict[str, Any]] = []
    missing_inputs: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {}
        for scan_id in scan_ids:
            if scan_id not in manifest_by_scan:
                missing_inputs.append(f"manifest:{scan_id}")
                continue
            if scan_id not in scan_meta_by_scan:
                missing_inputs.append(f"scan_metadata:{scan_id}")
                continue
            frame = labels[labels["scan_id"].astype(str) == scan_id].copy()
            futures[pool.submit(process_scan, scan_id, frame, manifest_by_scan[scan_id], scan_meta_by_scan[scan_id], burden_by_scan)] = scan_id
        total = len(futures)
        for i, future in enumerate(as_completed(futures), start=1):
            scan_id = futures[future]
            try:
                rows.extend(future.result())
            except Exception as exc:  # noqa: BLE001
                missing_inputs.append(f"{scan_id}:{type(exc).__name__}:{exc}")
            if i == 1 or i == total or i % 25 == 0:
                print(f"[{utc_now()}] extracted lesion features for {i}/{total} scans", flush=True)
    rows.sort(key=lambda r: (str(r.get("patient_id", "")), str(r.get("scan_id", "")), int(r.get("gt_component_index", 0) or 0)))
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    mode = "smoke" if args.limit_scans else "full"
    out_path = RESULTS / f"stage5_lesion_features_{mode}_{args.tag}.tsv"
    write_table_both(out_path, rows)
    if args.write_current and not args.limit_scans:
        write_table_both(RESULTS / "features_lesion_current.tsv", rows)
    feature_frame = pd.DataFrame(rows)
    status_counts = feature_frame.get("feature_extraction_status", pd.Series(dtype=str)).value_counts().to_dict()
    expected_rows = len(labels[labels["scan_id"].astype(str).isin(scan_ids)])
    checks = {
        "input_labels_nonzero": int(len(labels)) > 0,
        "output_rows_match_expected": int(len(feature_frame)) == int(expected_rows),
        "all_features_ok": int(status_counts.get("OK", 0)) == int(len(feature_frame)) and len(feature_frame) > 0,
        "has_acquisition_metadata_columns": all(col in feature_frame.columns for col in ["acq_slice_thickness_mm", "acq_mean_inplane_spacing_mm", "acq_kernel_group", "acq_manufacturer"]),
        "has_context_columns": all(col in feature_frame.columns for col in ["distance_to_liver_capsule_mm", "subcapsular_lt5mm", "distance_to_vessel_mm", "vessel_adjacent_lt3mm"]),
        "has_texture_proxy_columns": all(col in feature_frame.columns for col in ["glcm_contrast", "glrlm_sre"]),
    }
    numeric_missing = {}
    for col in ["lesion_volume_mm3", "lesion_cnr_proxy", "distance_to_liver_capsule_mm", "acq_slice_thickness_mm"]:
        if col in feature_frame:
            numeric_missing[col] = int(pd.to_numeric(feature_frame[col], errors="coerce").isna().sum())
    summary = {
        "created_at": utc_now(),
        "stage": "Stage 5A",
        "stage_name": "lesion-anchored explanatory feature extraction",
        "tag": args.tag,
        "mode": mode.upper(),
        "status": "PASS" if all(checks.values()) and not missing_inputs else "FAILED",
        "checks": checks,
        "input_label_rows": int(len(labels)),
        "processed_scans": int(len(scan_ids)),
        "expected_feature_rows": int(expected_rows),
        "feature_rows": int(len(feature_frame)),
        "feature_columns": int(len(feature_frame.columns)) if not feature_frame.empty else 0,
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "numeric_missing_counts": numeric_missing,
        "missing_inputs_count": int(len(missing_inputs)),
        "missing_inputs_first20": missing_inputs[:20],
        "output_tsv": rel(out_path),
        "output_parquet": rel(out_path.with_suffix(".parquet")),
        "current_tsv": rel(RESULTS / "features_lesion_current.tsv") if args.write_current and not args.limit_scans else "",
        "method_notes": [
            "Features are extracted on the Stage 3 observer-input grid to align with Stage 4 connected-component labels.",
            "Intensity features use Stage 3 liver-normalized CT values, not raw HU; acquisition tags are copied from Stage 2 DICOM metadata.",
            "Target columns are prefixed with target_ and must be excluded from model feature matrices.",
            "Vessel distance is computed by replaying the Stage 3 crop/resample transform on the Stage 2 native vessel mask when available.",
            "Texture features are deterministic GLCM/GLRLM proxies on quantized normalized intensity within each lesion component.",
        ],
    }
    summary_path = REPORTS / f"stage5_lesion_features_{mode}_{args.tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if args.write_current and not args.limit_scans:
        (REPORTS / "stage5_lesion_features_current.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

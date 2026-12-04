#!/usr/bin/env python3
"""Lesion features recomputed in every phase (multiphase condition A), for the hepatocellular-carcinoma cohort (WAW-TACE)
and for synthetically thickened sections of the development cohort.

MCT-LTDiag CRLM: each registered phase image is robust-z normalised within the PVP liver mask and features are extracted
for every PVP tumour component (>= 5 voxels and >= 50 mm3) with the definitions of 18_extract_lesion_features.py.
WAW-TACE: every available phase, lesion mask propagated from the anchor phase in physical space, body soft-tissue ROI.
Synthetic: development-cohort scans resampled along z to 5, 7.5 and 10 mm sections (first 50 scans).
The feature frames are scored with the lesion-feature model by 40_multiphase_scoring.py, which also uses the summary
functions defined here.
"""

from __future__ import annotations

import sys
import argparse
import csv
import json
import math
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk
from catboost import CatBoostRegressor, Pool  # noqa: F401  (predict_observability)
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    gaussian_filter1d,
    gaussian_gradient_magnitude,
    zoom,
)
from scipy.spatial.distance import jensenshannon
from scipy.stats import ttest_1samp, wilcoxon
from skimage import measure
from sklearn.metrics import f1_score


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
RESULTS = PROJECT_ROOT / "results" / "counterfactual"
REPORTS = PROJECT_ROOT / "reports" / "qc"
ROOT_RESULTS = PROJECT_ROOT / "results"
PHASES = ["nc", "art", "pvp", "delay"]
PHASE_LABELS = {"nc": "NC", "art": "AP", "pvp": "PVP", "delay": "DP"}
WAW_PHASES = ["0", "1", "2", "3"]
HU_MIN = -150.0
HU_MAX = 250.0
Z_MIN = -5.0
Z_MAX = 5.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_ready(v) for v in value]
    if isinstance(value, tuple):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        out = float(value)
        return None if not math.isfinite(out) else out
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    return value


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


def write_table(path: Path, rows: list[dict[str, Any]]) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, sep="\t", index=False)
    frame.to_parquet(path.with_suffix(".parquet"), index=False)
    return frame


def write_csv_alias(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def read_current_frame(stem: str) -> pd.DataFrame:
    path = RESULTS / f"{stem}_current.tsv"
    if not path.exists() or path.stat().st_size <= 1:
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t")


def read_image(path: str | Path) -> tuple[np.ndarray, sitk.Image]:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    img = sitk.ReadImage(str(p))
    return sitk.GetArrayFromImage(img), img


def read_mask(path: str | Path) -> tuple[np.ndarray, sitk.Image]:
    arr, img = read_image(path)
    return arr > 0, img


def resample_mask_to_reference(mask_img: sitk.Image, reference_img: sitk.Image) -> np.ndarray:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference_img)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    out = resampler.Execute(mask_img)
    return sitk.GetArrayFromImage(out) > 0


def same_grid(a: sitk.Image, b: sitk.Image, atol: float = 1e-4) -> bool:
    if a.GetSize() != b.GetSize():
        return False
    checks = [
        np.allclose(a.GetSpacing(), b.GetSpacing(), atol=atol),
        np.allclose(a.GetOrigin(), b.GetOrigin(), atol=atol),
        np.allclose(a.GetDirection(), b.GetDirection(), atol=atol),
    ]
    return bool(all(checks))


def robust_normalize_hu(arr: np.ndarray, roi: np.ndarray | None) -> np.ndarray:
    raw = arr.astype(np.float32, copy=False)
    clipped = np.clip(raw, HU_MIN, HU_MAX)
    values = clipped[roi] if roi is not None and roi.shape == clipped.shape and int(roi.sum()) >= 100 else clipped.reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 100:
        values = clipped[np.isfinite(clipped)]
    median = float(np.median(values)) if values.size else 0.0
    q25, q75 = np.percentile(values, [25, 75]) if values.size else (0.0, 1.0)
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < 1e-3:
        scale = float(np.std(values)) if values.size else 1.0
    if not np.isfinite(scale) or scale < 1e-3:
        scale = 1.0
    norm = (clipped - median) / scale
    return np.clip(norm, Z_MIN, Z_MAX).astype(np.float32)


def body_like_roi(arr: np.ndarray) -> np.ndarray:
    finite = np.isfinite(arr)
    return finite & (arr > -250) & (arr < 350)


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


def surface_area_mm2(mask: np.ndarray, spacing_zyx: tuple[float, float, float]) -> float:
    if int(mask.sum()) < 2:
        return 0.0
    if int(mask.sum()) > 200000:
        # Fast approximation for very large tumors; exact marching cubes is not
        # needed for Stage 8 phase ranking and can dominate runtime.
        boundary = np.logical_xor(mask, binary_erosion(mask))
        return float(boundary.sum() * np.mean([spacing_zyx[0] * spacing_zyx[1], spacing_zyx[0] * spacing_zyx[2], spacing_zyx[1] * spacing_zyx[2]]))
    cropped = np.pad(mask[crop_slices(mask, pad=1)].astype(np.uint8), 1)
    try:
        verts, faces, _, _ = measure.marching_cubes(cropped, level=0.5, spacing=spacing_zyx)
        return float(measure.mesh_surface_area(verts, faces))
    except Exception:
        boundary = np.logical_xor(cropped > 0, binary_erosion(cropped > 0))
        return float(boundary.sum() * np.mean([spacing_zyx[0] * spacing_zyx[1], spacing_zyx[0] * spacing_zyx[2], spacing_zyx[1] * spacing_zyx[2]]))


def fmt_triplet(values: np.ndarray | list[float]) -> str:
    return ",".join(f"{float(x):.6g}" for x in values)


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


def glcm_glrlm_proxy(image: np.ndarray, mask: np.ndarray, bins: int = 16, max_pair_samples: int = 200000) -> dict[str, float]:
    if int(mask.sum()) < 2:
        return {k: math.nan for k in ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_entropy", "glrlm_sre", "glrlm_lre", "glrlm_gln", "glrlm_rln"]}
    cropped_mask = mask[crop_slices(mask, pad=1)]
    cropped_img = image[crop_slices(mask, pad=1)]
    q = np.clip(((np.clip(cropped_img, -5, 5) + 5.0) / 10.0 * bins).astype(int), 0, bins - 1)
    matrix = np.zeros((bins, bins), dtype=np.float64)
    rng = np.random.default_rng(20260612)
    for axis in range(3):
        sl1 = [slice(None), slice(None), slice(None)]
        sl2 = [slice(None), slice(None), slice(None)]
        sl1[axis] = slice(0, -1)
        sl2[axis] = slice(1, None)
        m = cropped_mask[tuple(sl1)] & cropped_mask[tuple(sl2)]
        if m.any():
            a = q[tuple(sl1)][m]
            b = q[tuple(sl2)][m]
            if a.size > max_pair_samples:
                keep = rng.choice(a.size, size=max_pair_samples, replace=False)
                a = a[keep]
                b = b[keep]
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
    # Stage 8 needs thousands of cross-phase rows; full line-run enumeration is
    # prohibitively slow for large WAW tumors. These deterministic proxies keep
    # the Stage 5 column contract while avoiding a hidden quadratic bottleneck.
    gray_values = q[cropped_mask]
    if gray_values.size <= 1:
        glrlm = {k: math.nan for k in ["glrlm_sre", "glrlm_lre", "glrlm_gln", "glrlm_rln"]}
    else:
        gray_counts = np.bincount(gray_values.astype(int), minlength=bins).astype(float)
        probs = gray_counts / max(gray_counts.sum(), 1.0)
        component_extent = np.maximum(np.asarray(cropped_mask.shape, dtype=float), 1.0)
        occupancy = float(cropped_mask.sum() / np.prod(component_extent))
        equivalent_run = float(max(1.0, np.cbrt(float(cropped_mask.sum())) * max(occupancy, 1e-3)))
        glrlm = {
            "glrlm_sre": float(1.0 / (equivalent_run**2)),
            "glrlm_lre": float(equivalent_run**2),
            "glrlm_gln": float(np.sum((probs * gray_values.size) ** 2) / max(gray_values.size, 1)),
            "glrlm_rln": float(gray_values.size / max(equivalent_run, 1.0)),
        }
    return {**glcm, **glrlm}


def precompute_context(image: np.ndarray, liver: np.ndarray, spacing_zyx: tuple[float, float, float]) -> dict[str, Any]:
    liver = liver.astype(bool) & np.isfinite(image)
    if int(liver.sum()) < 100:
        liver = np.isfinite(image)
    liver_coords = np.argwhere(liver)
    liver_lo = liver_coords.min(axis=0) if liver_coords.size else np.zeros(3)
    liver_hi = liver_coords.max(axis=0) if liver_coords.size else np.asarray(image.shape) - 1
    liver_values = image[liver]
    return {
        "liver": liver,
        "gradient": gaussian_gradient_magnitude(image, sigma=1.0),
        "liver_dt": distance_transform_edt(liver, sampling=spacing_zyx),
        "liver_lo": liver_lo,
        "liver_hi": liver_hi,
        "liver_median": float(np.median(liver_values)) if liver_values.size else math.nan,
        "liver_noise": float(np.std(liver_values)) if liver_values.size else math.nan,
    }


def extract_component_features(
    image: np.ndarray,
    lesion: np.ndarray,
    liver: np.ndarray,
    image_img: sitk.Image,
    component_index: int,
    lesion_id: str,
    dataset: str,
    patient_id: str,
    scan_id: str,
    phase: str,
    burden: dict[str, Any],
    diagnosis_type: str = "",
    anchor_phase: str = "",
    source_mask_path: str = "",
    context_label: str = "liver_mask",
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spacing_xyz = tuple(float(x) for x in image_img.GetSpacing())
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    voxel_volume = float(np.prod(spacing_xyz))
    struct_1 = physical_structure(spacing_zyx, 1.5)
    struct_3 = physical_structure(spacing_zyx, 3.0)
    struct_5 = physical_structure(spacing_zyx, 5.0)
    lesion = lesion.astype(bool)
    if context is None:
        context = precompute_context(image, liver, spacing_zyx)
    liver = context["liver"]
    if int(liver.sum()) < int(lesion.sum()) + 100:
        liver = binary_dilation(lesion, structure=struct_5) | lesion
        context = precompute_context(image, liver, spacing_zyx)
        liver = context["liver"]
    gradient = context["gradient"]
    liver_dt = context["liver_dt"]
    liver_lo = context["liver_lo"]
    liver_hi = context["liver_hi"]
    liver_median = context["liver_median"]
    liver_noise = context["liver_noise"]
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
    lesion_mean = float(np.mean(values)) if values.size else math.nan
    shell_mean = float(np.mean(shell_values)) if shell_values.size else math.nan
    shell_sd = float(np.std(shell_values)) if shell_values.size else math.nan
    abs_contrast = float(abs(lesion_mean - shell_mean)) if np.isfinite(lesion_mean) and np.isfinite(shell_mean) else math.nan
    cnr = float(abs_contrast / shell_sd) if np.isfinite(abs_contrast) and np.isfinite(shell_sd) and shell_sd > 1e-6 else math.nan
    hist_l, _ = np.histogram(values, bins=32, range=(-5, 5), density=False) if values.size else (np.zeros(32), None)
    hist_s, _ = np.histogram(shell_values, bins=32, range=(-5, 5), density=False) if shell_values.size else (np.zeros(32), None)
    hist_l = hist_l.astype(float) + 1e-9
    hist_s = hist_s.astype(float) + 1e-9
    js = float(jensenshannon(hist_l / hist_l.sum(), hist_s / hist_s.sum(), base=2.0) ** 2)
    center = np.argwhere(lesion).mean(axis=0)
    rel_center = (center - liver_lo) / np.maximum(liver_hi - liver_lo, 1)
    min_capsule = float(np.min(liver_dt[lesion])) if liver_dt.size else math.nan
    row: dict[str, Any] = {
        "lesion_id": lesion_id,
        "dataset": dataset,
        "patient_id": patient_id,
        "scan_id": scan_id,
        "diagnosis_type": diagnosis_type,
        "phase": phase,
        "phase_label": PHASE_LABELS.get(phase, str(phase)),
        "anchor_phase": anchor_phase,
        "source_mask_path": source_mask_path,
        "context_label": context_label,
        "gt_component_index": int(component_index),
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
        "lesion_mean_minus_shell_mean": float(lesion_mean - shell_mean) if np.isfinite(lesion_mean) and np.isfinite(shell_mean) else math.nan,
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
        "distance_to_vessel_mm": math.nan,
        "vessel_adjacent_lt3mm": False,
        **histogram_features(values, "lesion_intensity"),
        **histogram_features(shell_values, "shell5mm_intensity"),
        **glcm_glrlm_proxy(image, lesion),
        **burden,
        "source_image_zooms": "x".join(f"{float(x):.6g}" for x in spacing_xyz),
        "acq_pixel_spacing_x_mm": float(spacing_xyz[0]),
        "acq_pixel_spacing_y_mm": float(spacing_xyz[1]),
        "acq_mean_inplane_spacing_mm": float(np.mean([spacing_xyz[0], spacing_xyz[1]])),
        "acq_slice_thickness_mm": float(spacing_xyz[2]),
        "acq_spacing_between_slices_mm": float(spacing_xyz[2]),
        "acq_kvp": math.nan,
        "acq_tube_current": math.nan,
        "acq_exposure": math.nan,
        "acq_ctdi_vol": math.nan,
        "acq_kernel_group": "missing",
        "acq_manufacturer": "missing",
        "acq_model": "missing",
        "acq_phase": phase,
    }
    return row


def prepare_X(df: pd.DataFrame, features: list[str], cat_cols: list[str]) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for col in features:
        if col not in df.columns:
            X[col] = "missing" if col in cat_cols else np.nan
        else:
            X[col] = df[col]
    for col in X.columns:
        if col in cat_cols:
            X[col] = X[col].astype(str).replace({"": "missing", "nan": "missing", "None": "missing"})
        elif pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(str)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    return X


def predict_observability(frame: pd.DataFrame, features: list[str], cats: list[str], models: list[CatBoostRegressor]) -> np.ndarray:
    X = prepare_X(frame, features, cats)
    cat_indices = [features.index(c) for c in cats if c in features]
    pool = Pool(X, cat_features=cat_indices)
    preds = np.vstack([np.asarray(model.predict(pool), dtype=float) for model in models])
    out = np.nanmean(preds, axis=0)
    return np.clip(out, 0.0, 1.0)


def lesion_masks_from_tumor(tumor: np.ndarray, min_voxels: int, min_volume_mm3: float, voxel_volume: float) -> list[tuple[int, np.ndarray]]:
    labels, n_labels = cc3d.connected_components(tumor.astype(np.uint8), connectivity=26, return_N=True)
    out: list[tuple[int, np.ndarray]] = []
    for idx in range(1, int(n_labels) + 1):
        lesion = labels == idx
        voxels = int(lesion.sum())
        if voxels < min_voxels:
            continue
        if voxels * voxel_volume < min_volume_mm3:
            continue
        out.append((idx, lesion))
    return out


def mct_burden(lesions: list[tuple[int, np.ndarray]], voxel_volume: float) -> dict[str, Any]:
    volumes = [float(mask.sum() * voxel_volume) for _, mask in lesions]
    total = float(np.sum(volumes)) if volumes else 0.0
    largest = float(np.max(volumes)) if volumes else 0.0
    return {
        "scan_lesion_count": float(len(volumes)),
        "scan_total_tumor_volume_mm3": total,
        "scan_largest_lesion_volume_mm3": largest,
        "scan_log10_total_tumor_volume_mm3": float(math.log10(total + 1.0)),
    }


def process_mct_scan(row: dict[str, Any], min_voxels: int, min_volume_mm3: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    patient_id = str(row["patient_id"])
    diagnosis = str(row.get("diagnosis_type", ""))
    tumor_path = row["tumor_mask_path"]
    liver_path = row["liver_mask_path"]
    tumor, tumor_img = read_mask(tumor_path)
    liver, liver_img = read_mask(liver_path)
    voxel_volume = float(np.prod(tumor_img.GetSpacing()))
    lesions = lesion_masks_from_tumor(tumor, min_voxels, min_volume_mm3, voxel_volume)
    burden = mct_burden(lesions, voxel_volume)
    grid_qc: dict[str, Any] = {
        "patient_id": patient_id,
        "diagnosis_type": diagnosis,
        "components_included": len(lesions),
        "tumor_mask_grid_matches_liver": same_grid(tumor_img, liver_img),
    }
    phase_rows: list[dict[str, Any]] = []
    for phase in PHASES:
        image_path = str(row.get(f"phase_{phase}_path", ""))
        if not image_path or image_path == "nan" or not (PROJECT_ROOT / image_path).exists():
            grid_qc[f"{phase}_status"] = "MISSING_IMAGE"
            continue
        raw, image_img = read_image(image_path)
        phase_liver = liver if same_grid(liver_img, image_img) else resample_mask_to_reference(liver_img, image_img)
        phase_tumor = tumor if same_grid(tumor_img, image_img) else resample_mask_to_reference(tumor_img, image_img)
        if phase_tumor.shape != raw.shape:
            grid_qc[f"{phase}_status"] = "MASK_SHAPE_MISMATCH"
            continue
        image = robust_normalize_hu(raw, phase_liver)
        spacing_xyz = tuple(float(x) for x in image_img.GetSpacing())
        phase_context = precompute_context(image, phase_liver, (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]))
        grid_qc[f"{phase}_grid_matches_pvp_mask"] = bool(phase_tumor.shape == raw.shape)
        grid_qc[f"{phase}_image_shape"] = "x".join(str(x) for x in raw.shape)
        for component_index, pvp_lesion in lesions:
            if same_grid(tumor_img, image_img):
                lesion = pvp_lesion
            else:
                phase_labels, _ = cc3d.connected_components(phase_tumor.astype(np.uint8), connectivity=26, return_N=True)
                lesion = phase_labels == component_index
                if not lesion.any():
                    lesion = resample_mask_to_reference(tumor_img, image_img) & phase_tumor
            if not lesion.any():
                continue
            lesion_id = f"MCT_LTDiag:{patient_id}:cc{component_index:04d}"
            phase_rows.append(
                extract_component_features(
                    image,
                    lesion,
                    phase_liver,
                    image_img,
                    component_index,
                    lesion_id,
                    "MCT_LTDiag",
                    patient_id,
                    f"{patient_id}_pvp",
                    phase,
                    burden,
                    diagnosis_type=diagnosis,
                    anchor_phase="pvp",
                    source_mask_path=str(tumor_path),
                    context_label="pvp_liver_mask_propagated_to_phase",
                    context=phase_context,
                )
            )
    return phase_rows, grid_qc


def run_mct(args: argparse.Namespace) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    scan_table = pd.read_parquet(PROJECT_ROOT / args.scan_table).fillna("")
    mct = scan_table[(scan_table["dataset"] == "MCT_LTDiag") & (scan_table["status"] == "OK") & (scan_table["usable"].astype(str).str.lower().isin(["true", "1"]))].copy()
    requested_diagnoses = [x.strip().upper() for x in str(args.mct_diagnoses).split(",") if x.strip()]
    if requested_diagnoses:
        mct = mct[mct["diagnosis_type"].astype(str).str.upper().isin(requested_diagnoses)].copy()
    diagnosis_priority = {"CRLM": 0, "BCLM": 1, "HCC": 2, "ICC": 3, "HH": 4}
    mct["_diagnosis_priority"] = mct["diagnosis_type"].map(diagnosis_priority).fillna(9)
    mct = mct.sort_values(["_diagnosis_priority", "patient_id"])
    if args.limit_mct_scans:
        mct = mct.head(args.limit_mct_scans)
    rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(process_mct_scan, row.to_dict(), args.min_lesion_voxels, args.min_lesion_volume_mm3) for _, row in mct.iterrows()]
        total = len(futures)
        for i, future in enumerate(as_completed(futures), start=1):
            phase_rows, grid_qc = future.result()
            rows.extend(phase_rows)
            grid_rows.append(grid_qc)
            if i == 1 or i == total or i % 25 == 0:
                print(f"[{utc_now()}] MCT scans processed {i}/{total}", flush=True)
    detail = pd.DataFrame(rows)
    return detail, grid_rows


def summarize_mct_best_phase(detail: pd.DataFrame) -> pd.DataFrame:
    if detail.empty:
        return pd.DataFrame()
    phase_wide = detail.pivot_table(index=["lesion_id", "patient_id", "diagnosis_type"], columns="phase", values="predicted_observability", aggfunc="mean").reset_index()
    for phase in PHASES:
        if phase not in phase_wide.columns:
            phase_wide[phase] = np.nan
    obs_cols = PHASES
    phase_wide["best_phase"] = phase_wide[obs_cols].astype(float).idxmax(axis=1)
    phase_wide["best_observability"] = phase_wide.lookup(phase_wide.index, phase_wide["best_phase"]) if hasattr(phase_wide, "lookup") else [row[phase] for _, row, phase in zip(phase_wide.index, phase_wide.to_dict("records"), phase_wide["best_phase"])]
    phase_wide["pvp_observability"] = pd.to_numeric(phase_wide["pvp"], errors="coerce")
    phase_wide["current_to_best_lift"] = phase_wide["best_observability"].astype(float) - phase_wide["pvp_observability"].astype(float)
    pvp_features = detail[detail["phase"] == "pvp"].copy()
    keep = [
        "lesion_id",
        "lesion_volume_mm3",
        "lesion_long_axis_bbox_mm",
        "lesion_cnr_proxy",
        "subcapsular_lt5mm",
        "distance_to_liver_capsule_mm",
    ]
    phase_wide = phase_wide.merge(pvp_features[keep].drop_duplicates("lesion_id"), on="lesion_id", how="left")
    phase_wide["small_lt20mm"] = pd.to_numeric(phase_wide["lesion_long_axis_bbox_mm"], errors="coerce") < 20.0
    phase_wide["size_matched_ge10mm"] = pd.to_numeric(phase_wide["lesion_long_axis_bbox_mm"], errors="coerce") >= 10.0
    phase_wide["subcapsular_lt5mm"] = phase_wide["subcapsular_lt5mm"].astype(bool)
    phase_wide["lift_gt_0p1"] = pd.to_numeric(phase_wide["current_to_best_lift"], errors="coerce") > 0.1
    phase_wide["lift_gt_0p2"] = pd.to_numeric(phase_wide["current_to_best_lift"], errors="coerce") > 0.2
    phase_wide["analysis_cohort"] = np.where(phase_wide["diagnosis_type"].astype(str).isin(["CRLM", "BCLM"]), "metastases", "all_mct")
    crlm_cnr = pd.to_numeric(phase_wide.loc[phase_wide["diagnosis_type"].astype(str) == "CRLM", "lesion_cnr_proxy"], errors="coerce")
    all_cnr = pd.to_numeric(phase_wide["lesion_cnr_proxy"], errors="coerce")
    crlm_cut = float(crlm_cnr.quantile(0.33)) if crlm_cnr.notna().any() else float(all_cnr.quantile(0.33))
    all_cut = float(all_cnr.quantile(0.33)) if all_cnr.notna().any() else math.nan
    phase_wide["low_cnr_bottom_tertile_crlm_cut"] = pd.to_numeric(phase_wide["lesion_cnr_proxy"], errors="coerce") <= crlm_cut
    phase_wide["low_cnr_bottom_tertile_all_cut"] = pd.to_numeric(phase_wide["lesion_cnr_proxy"], errors="coerce") <= all_cut
    return phase_wide


def summarize_one_group(df: pd.DataFrame, cohort: str, subgroup: str) -> dict[str, Any]:
    lift = pd.to_numeric(df.get("current_to_best_lift", pd.Series(dtype=float)), errors="coerce")
    row = {
        "cohort": cohort,
        "subgroup": subgroup,
        "n_lesions": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()) if "patient_id" in df else 0,
        "mean_pvp_observability": float(pd.to_numeric(df.get("pvp_observability", pd.Series(dtype=float)), errors="coerce").mean()) if len(df) else math.nan,
        "mean_best_observability": float(pd.to_numeric(df.get("best_observability", pd.Series(dtype=float)), errors="coerce").mean()) if len(df) else math.nan,
        "mean_current_to_best_lift": float(lift.mean()) if len(df) else math.nan,
        "median_current_to_best_lift": float(lift.median()) if len(df) else math.nan,
        "fraction_lift_gt_0p1": float((lift > 0.1).mean()) if len(df) else math.nan,
        "fraction_lift_gt_0p2": float((lift > 0.2).mean()) if len(df) else math.nan,
    }
    for phase in PHASES:
        row[f"best_phase_{phase}_count"] = int((df.get("best_phase", pd.Series(dtype=str)).astype(str) == phase).sum()) if len(df) else 0
        row[f"best_phase_{phase}_fraction"] = float((df.get("best_phase", pd.Series(dtype=str)).astype(str) == phase).mean()) if len(df) else math.nan
    return row


def summarize_mct_groups(best: pd.DataFrame) -> pd.DataFrame:
    if best.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    cohorts = {
        "CRLM_only_primary": best[best["diagnosis_type"].astype(str) == "CRLM"].copy(),
        "metastases_CRLM_BCLM": best[best["diagnosis_type"].astype(str).isin(["CRLM", "BCLM"])].copy(),
        "all_MCT": best.copy(),
    }
    for name, frame in cohorts.items():
        rows.append(summarize_one_group(frame, name, "all"))
        rows.append(summarize_one_group(frame[frame["small_lt20mm"].astype(bool)], name, "small_lt20mm"))
        rows.append(summarize_one_group(frame[frame["low_cnr_bottom_tertile_all_cut"].astype(bool)], name, "low_cnr_bottom_tertile"))
        rows.append(summarize_one_group(frame[frame["subcapsular_lt5mm"].astype(bool)], name, "subcapsular_lt5mm"))
        rows.append(summarize_one_group(frame[frame["size_matched_ge10mm"].astype(bool)], name, "size_matched_ge10mm"))
    return pd.DataFrame(rows)


def paired_test(values: pd.Series) -> dict[str, Any]:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size < 3:
        return {"ttest_p": math.nan, "wilcoxon_p": math.nan}
    try:
        t_p = float(ttest_1samp(arr, 0.0, nan_policy="omit").pvalue)
    except Exception:
        t_p = math.nan
    try:
        w_p = float(wilcoxon(arr).pvalue) if np.any(np.abs(arr) > 1e-12) else 1.0
    except Exception:
        w_p = math.nan
    return {"ttest_p": t_p, "wilcoxon_p": w_p}


def summarize_phase_effects(detail: pd.DataFrame) -> pd.DataFrame:
    if detail.empty:
        return pd.DataFrame()
    wide = detail.pivot_table(index=["lesion_id", "patient_id", "diagnosis_type"], columns="phase", values="predicted_observability", aggfunc="mean").reset_index()
    rows: list[dict[str, Any]] = []
    cohort_defs = {
        "CRLM_only_primary": wide[wide["diagnosis_type"].astype(str) == "CRLM"],
        "metastases_CRLM_BCLM": wide[wide["diagnosis_type"].astype(str).isin(["CRLM", "BCLM"])],
        "all_MCT": wide,
    }
    for cohort, frame in cohort_defs.items():
        for phase in PHASES:
            if phase not in frame.columns or "pvp" not in frame.columns:
                continue
            delta = pd.to_numeric(frame[phase], errors="coerce") - pd.to_numeric(frame["pvp"], errors="coerce")
            tests = paired_test(delta)
            rows.append(
                {
                    "cohort": cohort,
                    "phase": phase,
                    "reference_phase": "pvp",
                    "n_lesions": int(delta.notna().sum()),
                    "mean_observability": float(pd.to_numeric(frame[phase], errors="coerce").mean()),
                    "mean_delta_vs_pvp": float(delta.mean()),
                    "median_delta_vs_pvp": float(delta.median()),
                    "sd_delta_vs_pvp": float(delta.std()),
                    **tests,
                    "effect_definition": "within_lesion_mean_delta_equivalent_to_balanced_phase_dummy_with_lesion_fixed_effect",
                }
            )
    return pd.DataFrame(rows)


def waw_burden(lesion_rows: pd.DataFrame, patient_id: str) -> dict[str, Any]:
    sub = lesion_rows[lesion_rows["patient_id"].astype(str) == str(patient_id)].copy()
    volumes = pd.to_numeric(sub["volume_mm3"], errors="coerce").dropna().to_numpy(dtype=float)
    total = float(np.sum(volumes)) if volumes.size else 0.0
    return {
        "scan_lesion_count": float(len(sub)),
        "scan_total_tumor_volume_mm3": total,
        "scan_largest_lesion_volume_mm3": float(np.max(volumes)) if volumes.size else 0.0,
        "scan_log10_total_tumor_volume_mm3": float(math.log10(total + 1.0)),
    }


def process_waw_lesion(
    lesion_row: dict[str, Any],
    phase_paths_by_patient: dict[str, dict[str, str]],
    burden: dict[str, Any],
) -> list[dict[str, Any]]:
    patient_id = str(lesion_row["patient_id"])
    anchor_phase = str(lesion_row["phase"])
    source_mask_path = str(lesion_row["source_mask_path"])
    source_mask_img = sitk.ReadImage(str(PROJECT_ROOT / source_mask_path))
    rows: list[dict[str, Any]] = []
    for phase in WAW_PHASES:
        image_path = phase_paths_by_patient.get(patient_id, {}).get(phase, "")
        if not image_path or not (PROJECT_ROOT / image_path).exists():
            continue
        raw, image_img = read_image(image_path)
        lesion = resample_mask_to_reference(source_mask_img, image_img)
        if int(lesion.sum()) < 2:
            continue
        roi = body_like_roi(raw)
        image = robust_normalize_hu(raw, roi)
        local_context = binary_dilation(lesion, structure=physical_structure((image_img.GetSpacing()[2], image_img.GetSpacing()[1], image_img.GetSpacing()[0]), 30.0)) & roi
        if int(local_context.sum()) < int(lesion.sum()) + 100:
            local_context = roi
        spacing_xyz = tuple(float(x) for x in image_img.GetSpacing())
        precomputed = precompute_context(image, local_context, (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]))
        lesion_id = f"WAW_TACE:{patient_id}:anchor{anchor_phase}:lesion{int(float(lesion_row.get('source_lesion_index', lesion_row.get('component_index', 0)))):04d}"
        rows.append(
            extract_component_features(
                image,
                lesion,
                local_context,
                image_img,
                int(float(lesion_row.get("component_index", 1))),
                lesion_id,
                "WAW_TACE",
                patient_id,
                f"{patient_id}_phase{phase}",
                phase,
                burden,
                diagnosis_type="HCC",
                anchor_phase=anchor_phase,
                source_mask_path=source_mask_path,
                context_label="body_soft_tissue_local_shell_not_liver_mask",
                context=precomputed,
            )
        )
    return rows


def process_waw_patient(
    patient_id: str,
    lesion_records: list[dict[str, Any]],
    phase_paths_by_patient: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    patient_rows = pd.DataFrame(lesion_records)
    burden = waw_burden(patient_rows, patient_id)
    phase_cache: dict[str, dict[str, Any]] = {}
    for phase in WAW_PHASES:
        image_path = phase_paths_by_patient.get(patient_id, {}).get(phase, "")
        if not image_path or not (PROJECT_ROOT / image_path).exists():
            continue
        raw, image_img = read_image(image_path)
        roi = body_like_roi(raw)
        image = robust_normalize_hu(raw, roi)
        spacing_xyz = tuple(float(x) for x in image_img.GetSpacing())
        phase_cache[phase] = {
            "image_img": image_img,
            "image": image,
            "roi": roi,
            "context": precompute_context(image, roi, (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])),
        }
    rows: list[dict[str, Any]] = []
    for lesion_row in lesion_records:
        anchor_phase = str(lesion_row["phase"])
        source_mask_path = str(lesion_row["source_mask_path"])
        source_mask_img = sitk.ReadImage(str(PROJECT_ROOT / source_mask_path))
        for phase, cached in phase_cache.items():
            image_img = cached["image_img"]
            lesion = resample_mask_to_reference(source_mask_img, image_img)
            if int(lesion.sum()) < 2:
                continue
            lesion_id = f"WAW_TACE:{patient_id}:anchor{anchor_phase}:lesion{int(float(lesion_row.get('source_lesion_index', lesion_row.get('component_index', 0)))):04d}"
            rows.append(
                extract_component_features(
                    cached["image"],
                    lesion,
                    cached["roi"],
                    image_img,
                    int(float(lesion_row.get("component_index", 1))),
                    lesion_id,
                    "WAW_TACE",
                    patient_id,
                    f"{patient_id}_phase{phase}",
                    phase,
                    burden,
                    diagnosis_type="HCC",
                    anchor_phase=anchor_phase,
                    source_mask_path=source_mask_path,
                    context_label="body_soft_tissue_roi_not_liver_mask",
                    context=cached["context"],
                )
            )
    return rows


def run_waw(args: argparse.Namespace) -> pd.DataFrame:
    link = pd.read_parquet(PROJECT_ROOT / args.nifti_link_table).fillna("")
    phase_paths: dict[str, dict[str, str]] = {}
    for _, row in link[link["dataset"] == "WAW_TACE"].iterrows():
        phase_paths.setdefault(str(row["patient_id"]), {})[str(row["phase"])] = str(row["image_path"])
    lesion_rows = pd.read_parquet(PROJECT_ROOT / args.lesion_table).fillna("")
    waw_lesions = lesion_rows[(lesion_rows["dataset"] == "WAW_TACE") & (lesion_rows["source_mask_path"].astype(str).str.len() > 0)].copy()
    waw_lesions = waw_lesions.sort_values(["patient_id", "phase", "source_lesion_index"])
    if args.limit_waw_lesions:
        waw_lesions = waw_lesions.head(args.limit_waw_lesions)
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = []
        for patient_id, group in waw_lesions.groupby("patient_id", sort=False):
            futures.append(pool.submit(process_waw_patient, str(patient_id), group.to_dict("records"), phase_paths))
        total = len(futures)
        for i, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            if i == 1 or i == total or i % 25 == 0:
                print(f"[{utc_now()}] WAW patients processed {i}/{total}", flush=True)
    detail = pd.DataFrame(rows)
    return detail


def summarize_waw_agreement(detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank one predicted observability value per lesion phase."""

    agreement_rows: list[dict[str, Any]] = []
    if not detail.empty:
        phase_detail = (
            detail.groupby(["lesion_id", "patient_id", "anchor_phase", "phase"], as_index=False)
            .agg(predicted_observability=("predicted_observability", "mean"))
            .sort_values(["lesion_id", "predicted_observability"], ascending=[True, False])
        )
        for lesion_id, sub in phase_detail.groupby("lesion_id", sort=False):
            sub = sub.sort_values("predicted_observability", ascending=False)
            anchor = str(sub["anchor_phase"].iloc[0])
            ranked = sub["phase"].astype(str).tolist()
            best_phase = ranked[0] if ranked else ""
            anchor_values = sub.loc[sub["phase"].astype(str) == anchor, "predicted_observability"]
            agreement_rows.append(
                {
                    "lesion_id": lesion_id,
                    "patient_id": str(sub["patient_id"].iloc[0]),
                    "anchor_phase": anchor,
                    "predicted_best_phase": best_phase,
                    "top1_agreement": bool(best_phase == anchor),
                    "top2_agreement": bool(anchor in ranked[:2]),
                    "available_phase_count": int(len(sub)),
                    "anchor_predicted_observability": float(anchor_values.mean()) if len(anchor_values) else math.nan,
                    "best_predicted_observability": float(sub["predicted_observability"].iloc[0]) if len(sub) else math.nan,
                    "phase_ranking": ">".join(ranked),
                }
            )
    agreement = pd.DataFrame(agreement_rows)
    macro_rows: list[dict[str, Any]] = []
    if not agreement.empty:
        valid = agreement[agreement["available_phase_count"] >= 2].copy()
        y_true = valid["anchor_phase"].astype(str)
        y_pred = valid["predicted_best_phase"].astype(str)
        macro_f1 = float(f1_score(y_true, y_pred, labels=WAW_PHASES, average="macro", zero_division=0)) if len(valid) else math.nan
        macro_rows.append(
            {
                "validation": "WAW_TACE_radiologist_mask_phase_anchor",
                "n_lesions": int(len(valid)),
                "n_patients": int(valid["patient_id"].nunique()) if len(valid) else 0,
                "top1_agreement": float(valid["top1_agreement"].mean()) if len(valid) else math.nan,
                "top2_agreement": float(valid["top2_agreement"].mean()) if len(valid) else math.nan,
                "macro_f1": macro_f1,
                "interpretation_scope": "mechanistic_external_validation_not_CRLM_primary",
            }
        )
    return agreement, pd.DataFrame(macro_rows)


def degrade_z(image: np.ndarray, source_z: float, target_z: float) -> np.ndarray:
    factor = max(float(target_z) / max(float(source_z), 1e-6), 1.0)
    if factor <= 1.01:
        return image.copy()
    sigma = max((factor - 1.0) * 0.6, 0.1)
    blurred = gaussian_filter1d(image, sigma=sigma, axis=0, mode="nearest")
    down_z = max(2, int(round(image.shape[0] / factor)))
    down = zoom(blurred, (down_z / image.shape[0], 1.0, 1.0), order=1)
    up = zoom(down, (image.shape[0] / down.shape[0], 1.0, 1.0), order=1)
    if up.shape[0] > image.shape[0]:
        up = up[: image.shape[0], :, :]
    elif up.shape[0] < image.shape[0]:
        pad = image.shape[0] - up.shape[0]
        up = np.pad(up, ((0, pad), (0, 0), (0, 0)), mode="edge")
    return np.clip(up, Z_MIN, Z_MAX).astype(np.float32)


def process_synthetic_scan(scan_id: str, label_records: list[dict[str, Any]], manifest_row: dict[str, Any], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    image, image_img = read_image(manifest_row["image_path"])
    tumor, _ = read_mask(manifest_row["tumor_mask_path"])
    liver, _ = read_mask(manifest_row["liver_mask_path"])
    image = image.astype(np.float32)
    spacing_xyz = tuple(float(x) for x in image_img.GetSpacing())
    source_z = float(spacing_xyz[2])
    labels_cc, _ = cc3d.connected_components(tumor.astype(np.uint8), connectivity=26, return_N=True)
    sub = pd.DataFrame(label_records)
    tumor_volume_sum = float(pd.to_numeric(sub["gt_volume_mm3"], errors="coerce").sum()) if len(sub) else 0.0
    tumor_volume_max = float(pd.to_numeric(sub["gt_volume_mm3"], errors="coerce").max()) if len(sub) else 0.0
    burden = {
        "scan_lesion_count": float(len(sub)),
        "scan_total_tumor_volume_mm3": tumor_volume_sum,
        "scan_largest_lesion_volume_mm3": tumor_volume_max,
        "scan_log10_total_tumor_volume_mm3": float(math.log10(tumor_volume_sum + 1.0)),
    }
    targets = [source_z, 5.0, 7.5, 10.0]
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    for target_z in targets:
        synth = image if abs(target_z - source_z) < 1e-6 else degrade_z(image, source_z, target_z)
        synth_context = precompute_context(synth, liver, spacing_zyx)
        for label in label_records:
            component = int(label["gt_component_index"])
            lesion = labels_cc == component
            if int(lesion.sum()) < args.min_lesion_voxels:
                continue
            lesion_id = str(label["lesion_id"])
            row = extract_component_features(
                synth,
                lesion,
                liver,
                image_img,
                component,
                lesion_id,
                "TCIA_CRLM",
                str(label["patient_id"]),
                scan_id,
                f"synthetic_z{target_z:g}mm",
                burden,
                diagnosis_type="CRLM",
                anchor_phase=f"source_z{source_z:g}mm",
                source_mask_path=str(manifest_row["tumor_mask_path"]),
                context_label="stage3_liver_mask",
                context=synth_context,
            )
            row["synthetic_source_z_mm"] = source_z
            row["synthetic_target_z_mm"] = float(target_z)
            row["synthetic_degradation_factor"] = float(target_z / source_z) if source_z else math.nan
            rows.append(row)
    qc_row = {"scan_id": scan_id, "source_z_mm": source_z, "target_z_mm": "5,7.5,10", "real_paired_thick_scan_available": False}
    return rows, qc_row


def run_synthetic(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_parquet(PROJECT_ROOT / "results" / "observability" / "observability_scores_current.parquet").fillna("")
    manifest = pd.read_parquet(PROJECT_ROOT / "metadata" / "stage3_tcia_crlm_observer_manifest_current.parquet").fillna("")
    labels = labels.sort_values(["scan_id", "gt_component_index"])
    if args.limit_synthetic_scans:
        keep_scans = sorted(labels["scan_id"].astype(str).unique())[: args.limit_synthetic_scans]
    else:
        keep_scans = sorted(labels["scan_id"].astype(str).unique())[: args.synthetic_max_scans]
    labels = labels[labels["scan_id"].astype(str).isin(keep_scans)].copy()
    manifest_by_scan = {str(row["scan_id"]): row.to_dict() for _, row in manifest.iterrows()}
    rows: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = []
        for scan_id, sub in labels.groupby(labels["scan_id"].astype(str), sort=False):
            if scan_id not in manifest_by_scan:
                continue
            futures.append(pool.submit(process_synthetic_scan, str(scan_id), sub.to_dict("records"), manifest_by_scan[scan_id], args))
        total = len(futures)
        for i, future in enumerate(as_completed(futures), start=1):
            scan_rows, qc_row = future.result()
            rows.extend(scan_rows)
            qc_rows.append(qc_row)
            if i == 1 or i == total or i % 10 == 0:
                print(f"[{utc_now()}] synthetic scans processed {i}/{total}", flush=True)
    frame = pd.DataFrame(rows)
    return frame, pd.DataFrame(qc_rows)


def concise_counts(frame: pd.DataFrame, col: str) -> dict[str, int]:
    if frame.empty or col not in frame:
        return {}
    return {str(k): int(v) for k, v in frame[col].value_counts(dropna=False).to_dict().items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-table", default="metadata/stage2_scan_table_current.parquet")
    parser.add_argument("--lesion-table", default="metadata/stage2_lesion_table_current.parquet")
    parser.add_argument("--nifti-link-table", default="metadata/stage2_nifti_link_status_archive_full.parquet")
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--limit-mct-scans", type=int, default=0)
    parser.add_argument("--mct-diagnoses", default="", help="Comma-separated MCT diagnosis_type values to include, for example CRLM or CRLM,BCLM.")
    parser.add_argument("--limit-waw-lesions", type=int, default=0)
    parser.add_argument("--limit-synthetic-scans", type=int, default=0)
    parser.add_argument("--synthetic-max-scans", type=int, default=50)
    parser.add_argument("--skip-mct", action="store_true")
    parser.add_argument("--skip-waw", action="store_true")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--min-lesion-voxels", type=int, default=5)
    parser.add_argument("--min-lesion-volume-mm3", type=float, default=50.0)
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    outputs: list[tuple[str, pd.DataFrame]] = []
    if not args.skip_mct:
        mct_detail, mct_grid = run_mct(args)
        outputs += [("phase_observability_mct", mct_detail), ("mct_registration_grid_qc", pd.DataFrame(mct_grid))]
    if not args.skip_waw:
        outputs += [("waw_phase_observability", run_waw(args))]
    if not args.skip_synthetic:
        synth_detail, synth_qc = run_synthetic(args)
        outputs += [("synthetic_thickness_curves", synth_detail), ("synthetic_qc", synth_qc)]
    for stem, frame in outputs:
        path = RESULTS / f"{stem}_current.tsv"
        frame.to_csv(path, sep="\t", index=False)
        frame.to_parquet(path.with_suffix(".parquet"), index=False)
    print(json.dumps({stem: int(len(frame)) for stem, frame in outputs}, indent=2), flush=True)


if __name__ == "__main__":
    main()

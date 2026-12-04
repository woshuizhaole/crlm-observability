#!/usr/bin/env python3
"""Lesion-level observability labels from the out-of-fold predictions of the three observer families.

Lesions are 26-connected components of the observer-grid reference mask; a lesion is detected by an observer when a
prediction component (>= 10 mm3) is assigned to it by one-to-one Hungarian matching on overlap with the reference
component dilated by 2 mm. O_det = (k + 0.5) / (n + 1)."""

from __future__ import annotations

import sys
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

try:
    from surface_distance import metrics as surface_metrics
except Exception:  # pragma: no cover - fallback only used if optional package is absent.
    surface_metrics = None


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
METADATA = PROJECT_ROOT / "metadata"
PREDICTIONS = PROJECT_ROOT / "predictions" / "oof"
RESULTS = PROJECT_ROOT / "results" / "observability"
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


def read_mask(path: Path) -> tuple[np.ndarray, sitk.Image]:
    img = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(img) > 0, img


def parse_lps(text: Any) -> np.ndarray | None:
    if text is None:
        return None
    value = str(text).strip()
    if not value:
        return None
    value = value.replace("x", ",")
    try:
        parts = [float(x) for x in value.split(",") if str(x).strip()]
    except ValueError:
        return None
    if len(parts) != 3 or not all(np.isfinite(parts)):
        return None
    return np.asarray(parts, dtype=float)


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


def fmt_int_triplet(values: np.ndarray) -> str:
    return ",".join(str(int(x)) for x in values.tolist())


def fmt_float_triplet(values: np.ndarray) -> str:
    return ",".join(f"{float(x):.6g}" for x in values.tolist())


def component_rows_from_gt(
    gt: np.ndarray,
    ref_img: sitk.Image,
    record: pd.Series,
    stage2_by_scan: dict[str, pd.DataFrame],
) -> tuple[np.ndarray, int, list[dict[str, Any]]]:
    labels, n_components = cc3d.connected_components(gt.astype(np.uint8), connectivity=26, return_N=True)
    spacing_xyz = tuple(float(x) for x in ref_img.GetSpacing())
    voxel_volume = float(np.prod(spacing_xyz))
    scan_id = str(record["scan_id"])
    rows: list[dict[str, Any]] = []
    stage2 = stage2_by_scan.get(scan_id)
    stage2_centers: list[tuple[Any, np.ndarray]] = []
    if stage2 is not None:
        for _, srow in stage2.iterrows():
            center = parse_lps(srow.get("center_physical_lps", ""))
            if center is not None:
                stage2_centers.append((srow.get("component_index", ""), center))

    for component in range(1, n_components + 1):
        mask = labels == component
        coords = np.argwhere(mask)
        zyx_center = coords.mean(axis=0)
        xyz_center_index = [float(zyx_center[2]), float(zyx_center[1]), float(zyx_center[0])]
        center_lps = np.asarray(ref_img.TransformContinuousIndexToPhysicalPoint(xyz_center_index), dtype=float)
        bbox_min, bbox_max = bbox_from_mask(mask)
        nearest_component = ""
        nearest_distance = math.nan
        if stage2_centers:
            distances = [(comp, float(np.linalg.norm(center_lps - center))) for comp, center in stage2_centers]
            nearest_component, nearest_distance = min(distances, key=lambda item: item[1])
        lesion_id = f"TCIA_CRLM:{record['patient_id']}:{scan_id}:stage3cc{component:03d}"
        rows.append(
            {
                "lesion_id": lesion_id,
                "dataset": "TCIA_CRLM",
                "patient_id": str(record["patient_id"]),
                "scan_id": scan_id,
                "observer_manifest_fold": int(record["fold"]),
                "gt_component_index": int(component),
                "stage3_tumor_mask_path": str(record["tumor_mask_path"]),
                "gt_voxels": int(mask.sum()),
                "gt_volume_mm3": float(mask.sum() * voxel_volume),
                "gt_bbox_zyx_min": fmt_int_triplet(bbox_min),
                "gt_bbox_zyx_max": fmt_int_triplet(bbox_max),
                "gt_center_index_zyx": fmt_float_triplet(zyx_center),
                "gt_center_physical_lps": fmt_float_triplet(center_lps),
                "stage2_nearest_component_index": nearest_component,
                "stage2_nearest_center_distance_mm": nearest_distance,
                "stage2_nearest_within_5mm": bool(np.isfinite(nearest_distance) and nearest_distance <= 5.0),
            }
        )
    return labels, n_components, rows


def remove_small_components(pred: np.ndarray, min_voxels: int) -> tuple[np.ndarray, int, dict[int, int]]:
    labels, n_components = cc3d.connected_components(pred.astype(np.uint8), connectivity=26, return_N=True)
    if n_components == 0:
        return labels, 0, {}
    counts = np.bincount(labels.reshape(-1))
    keep = np.zeros(n_components + 1, dtype=bool)
    for component in range(1, n_components + 1):
        keep[component] = counts[component] >= min_voxels
    filtered = keep[labels]
    labels, n_filtered = cc3d.connected_components(filtered.astype(np.uint8), connectivity=26, return_N=True)
    counts = np.bincount(labels.reshape(-1))
    return labels, int(n_filtered), {component: int(counts[component]) for component in range(1, n_filtered + 1)}


def crop_pair(mask_a: np.ndarray, mask_b: np.ndarray, pad: int = 2) -> tuple[np.ndarray, np.ndarray]:
    union = mask_a | mask_b
    if not union.any():
        return mask_a, mask_b
    lo, hi = bbox_from_mask(union)
    lo = np.maximum(lo - pad, 0)
    hi = np.minimum(hi + pad, np.asarray(union.shape) - 1)
    slices = tuple(slice(int(lo[i]), int(hi[i]) + 1) for i in range(3))
    return mask_a[slices], mask_b[slices]


def dice_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float]:
    inter = float(np.logical_and(mask_a, mask_b).sum())
    denom = float(mask_a.sum() + mask_b.sum())
    union = float(np.logical_or(mask_a, mask_b).sum())
    dice = 2.0 * inter / denom if denom else 1.0
    iou = inter / union if union else 1.0
    return dice, iou


def surface_dice(mask_gt: np.ndarray, mask_pred: np.ndarray, spacing_zyx: tuple[float, float, float], tolerance_mm: float) -> float:
    if not mask_gt.any() or not mask_pred.any():
        return 0.0
    cropped_gt, cropped_pred = crop_pair(mask_gt, mask_pred, pad=3)
    if surface_metrics is not None:
        distances = surface_metrics.compute_surface_distances(cropped_gt.astype(bool), cropped_pred.astype(bool), spacing_zyx)
        return float(surface_metrics.compute_surface_dice_at_tolerance(distances, tolerance_mm))
    # Fallback: volume Dice is less precise than surface Dice but keeps the pipeline executable.
    return dice_iou(cropped_gt, cropped_pred)[0]


def match_prediction_to_gt(
    gt_labels: np.ndarray,
    n_gt: int,
    pred_labels: np.ndarray,
    n_pred: int,
    pred_counts: dict[int, int],
    dilation_structure: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    tolerance_mm: float,
) -> dict[int, dict[str, Any]]:
    default = {
        gt_idx: {
            "detected": 0,
            "pred_component_label": 0,
            "pred_component_voxels": 0,
            "dilated_overlap_voxels": 0,
            "raw_overlap_voxels": 0,
            "dice": 0.0,
            "iou": 0.0,
            "surface_dice_2mm": 0.0,
        }
        for gt_idx in range(1, n_gt + 1)
    }
    if n_gt == 0 or n_pred == 0:
        return default

    overlap = np.zeros((n_gt, n_pred), dtype=np.int64)
    raw_overlap = np.zeros((n_gt, n_pred), dtype=np.int64)
    for gt_idx in range(1, n_gt + 1):
        gt_mask = gt_labels == gt_idx
        gt_dilated = binary_dilation(gt_mask, structure=dilation_structure)
        pred_values = pred_labels[gt_dilated]
        if pred_values.size:
            counts = np.bincount(pred_values, minlength=n_pred + 1)
            overlap[gt_idx - 1, :] = counts[1 : n_pred + 1]
        raw_values = pred_labels[gt_mask]
        if raw_values.size:
            counts = np.bincount(raw_values, minlength=n_pred + 1)
            raw_overlap[gt_idx - 1, :] = counts[1 : n_pred + 1]

    gt_assign, pred_assign = linear_sum_assignment(-overlap)
    for gt_pos, pred_pos in zip(gt_assign, pred_assign):
        dilated_overlap = int(overlap[gt_pos, pred_pos])
        if dilated_overlap <= 0:
            continue
        gt_idx = int(gt_pos + 1)
        pred_idx = int(pred_pos + 1)
        gt_mask = gt_labels == gt_idx
        pred_mask = pred_labels == pred_idx
        dice, iou = dice_iou(gt_mask, pred_mask)
        default[gt_idx] = {
            "detected": 1,
            "pred_component_label": pred_idx,
            "pred_component_voxels": int(pred_counts.get(pred_idx, int(pred_mask.sum()))),
            "dilated_overlap_voxels": dilated_overlap,
            "raw_overlap_voxels": int(raw_overlap[gt_pos, pred_pos]),
            "dice": float(dice),
            "iou": float(iou),
            "surface_dice_2mm": surface_dice(gt_mask, pred_mask, spacing_zyx, tolerance_mm),
        }
    return default


def summarize_numeric(values: pd.Series) -> dict[str, float]:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return {"min": math.nan, "q10": math.nan, "median": math.nan, "q90": math.nan, "max": math.nan}
    return {
        "min": float(np.min(arr)),
        "q10": float(np.quantile(arr, 0.10)),
        "median": float(np.median(arr)),
        "q90": float(np.quantile(arr, 0.90)),
        "max": float(np.max(arr)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="metadata/stage3_tcia_crlm_observer_manifest_current.parquet")
    parser.add_argument("--stage2-lesions", default="metadata/stage2_lesion_table_current.parquet")
    parser.add_argument("--families", nargs="+", default=FAMILIES)
    parser.add_argument("--dilation-mm", type=float, default=2.0)
    parser.add_argument("--surface-tolerance-mm", type=float, default=2.0)
    parser.add_argument("--min-pred-volume-mm3", type=float, default=10.0)
    parser.add_argument("--limit-cases", type=int, default=0)
    parser.add_argument("--tag", default=datetime.now().strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--write-current", action="store_true")
    args = parser.parse_args()

    manifest = pd.read_parquet(PROJECT_ROOT / args.manifest).fillna("")
    manifest = manifest[manifest["status"].isin(["OK", "REUSED"])].sort_values(["patient_id", "scan_id"]).reset_index(drop=True)
    if args.limit_cases:
        manifest = manifest.head(args.limit_cases).copy()

    stage2 = pd.read_parquet(PROJECT_ROOT / args.stage2_lesions).fillna("")
    stage2 = stage2[stage2["dataset"] == "TCIA_CRLM"].copy()
    stage2_by_scan = {scan_id: frame for scan_id, frame in stage2.groupby("scan_id", sort=False)}

    lesion_rows_base: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    prediction_missing: list[dict[str, str]] = []
    prediction_component_counter: Counter[str] = Counter()
    family_detection_counter: dict[str, Counter[str]] = {family: Counter() for family in args.families}
    detection_by_lesion: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_gt_by_scan: dict[str, int] = {}

    for _, record in manifest.iterrows():
        gt, ref_img = read_mask(PROJECT_ROOT / str(record["tumor_mask_path"]))
        spacing_xyz = tuple(float(x) for x in ref_img.GetSpacing())
        spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
        min_pred_voxels = max(1, int(math.ceil(args.min_pred_volume_mm3 / float(np.prod(spacing_xyz)))))
        dilation_structure = physical_structure(spacing_zyx, args.dilation_mm)
        gt_labels, n_gt, base_rows = component_rows_from_gt(gt, ref_img, record, stage2_by_scan)
        n_gt_by_scan[str(record["scan_id"])] = int(n_gt)
        lesion_rows_base.extend(base_rows)
        lesion_id_by_component = {int(row["gt_component_index"]): str(row["lesion_id"]) for row in base_rows}

        for family in args.families:
            pred_path = PREDICTIONS / family / f"fold_{int(record['fold'])}" / f"{record['scan_id']}.nii.gz"
            observer_id = f"{family}_fold{int(record['fold'])}"
            if not pred_path.exists():
                prediction_missing.append({"family": family, "scan_id": str(record["scan_id"]), "path": rel(pred_path)})
                matches = {
                    idx: {
                        "detected": 0,
                        "pred_component_label": 0,
                        "pred_component_voxels": 0,
                        "dilated_overlap_voxels": 0,
                        "raw_overlap_voxels": 0,
                        "dice": 0.0,
                        "iou": 0.0,
                        "surface_dice_2mm": 0.0,
                    }
                    for idx in range(1, n_gt + 1)
                }
            else:
                pred, pred_img = read_mask(pred_path)
                if pred.shape != gt.shape:
                    raise RuntimeError(f"Shape mismatch for {pred_path}: pred={pred.shape}, gt={gt.shape}")
                pred_labels, n_pred, pred_counts = remove_small_components(pred, min_pred_voxels)
                prediction_component_counter[family] += int(n_pred)
                matches = match_prediction_to_gt(
                    gt_labels,
                    n_gt,
                    pred_labels,
                    n_pred,
                    pred_counts,
                    dilation_structure,
                    spacing_zyx,
                    args.surface_tolerance_mm,
                )

            for gt_idx in range(1, n_gt + 1):
                lesion_id = lesion_id_by_component[gt_idx]
                match = matches[gt_idx]
                family_detection_counter[family][lesion_id] += int(match["detected"])
                detail = {
                    "lesion_id": lesion_id,
                    "dataset": "TCIA_CRLM",
                    "patient_id": str(record["patient_id"]),
                    "scan_id": str(record["scan_id"]),
                    "observer_family": family,
                    "observer_fold": int(record["fold"]),
                    "observer_id": observer_id,
                    "prediction_path": rel(pred_path),
                    **match,
                }
                detection_rows.append(detail)
                detection_by_lesion[lesion_id].append(detail)

    lesion_rows: list[dict[str, Any]] = []
    for base in lesion_rows_base:
        lesion_id = str(base["lesion_id"])
        details = detection_by_lesion[lesion_id]
        n_observers = len(details)
        n_detected = int(sum(int(row["detected"]) for row in details))
        detected_details = [row for row in details if int(row["detected"]) == 1]
        raw_rate = n_detected / n_observers if n_observers else math.nan
        o_det = (n_detected + 0.5) / (n_observers + 1.0) if n_observers else math.nan
        o_seg_surface = float(np.mean([float(row["surface_dice_2mm"]) for row in detected_details])) if detected_details else 0.0
        o_seg_dice = float(np.mean([float(row["dice"]) for row in detected_details])) if detected_details else 0.0
        row = {
            **base,
            "n_observers": n_observers,
            "n_detected": n_detected,
            "raw_detection_rate": raw_rate,
            "O_det": o_det,
            "O_seg_surface_dice2mm": o_seg_surface,
            "O_seg_dice": o_seg_dice,
            "O_comb": o_det * o_seg_surface if np.isfinite(o_det) else math.nan,
        }
        for family in args.families:
            family_details = [item for item in details if item["observer_family"] == family]
            family_n = len(family_details)
            family_detected = int(sum(int(item["detected"]) for item in family_details))
            row[f"{family}_n_observers"] = family_n
            row[f"{family}_n_detected"] = family_detected
            row[f"{family}_raw_detection_rate"] = family_detected / family_n if family_n else math.nan
            row[f"{family}_O_det"] = (family_detected + 0.5) / (family_n + 1.0) if family_n else math.nan
            leave_details = [item for item in details if item["observer_family"] != family]
            leave_n = len(leave_details)
            leave_detected = int(sum(int(item["detected"]) for item in leave_details))
            row[f"leave_out_{family}_O_det"] = (leave_detected + 0.5) / (leave_n + 1.0) if leave_n else math.nan
        lesion_rows.append(row)

    lesion_frame = pd.DataFrame(lesion_rows)
    if not lesion_frame.empty:
        for bottom in [0.10, 0.20, 0.30]:
            cutoff = float(lesion_frame["O_det"].quantile(bottom))
            label = int(bottom * 100)
            lesion_frame[f"low_observability_bottom{label}"] = lesion_frame["O_det"] <= cutoff
            lesion_frame[f"O_det_bottom{label}_cutoff"] = cutoff
        lesion_rows = lesion_frame.to_dict(orient="records")

    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    score_path = RESULTS / f"stage4_observability_scores_{args.tag}.tsv"
    detail_path = RESULTS / f"stage4_observer_lesion_detection_{args.tag}.tsv"
    component_count_path = RESULTS / f"stage4_gt_component_count_by_scan_{args.tag}.tsv"
    write_table_both(score_path, lesion_rows)
    write_table_both(detail_path, detection_rows)
    component_count_rows = []
    for _, row in manifest.iterrows():
        scan_id = str(row["scan_id"])
        stage4_components = int(n_gt_by_scan.get(scan_id, 0))
        manifest_lesion_count = int(row["lesion_count"])
        component_count_rows.append(
            {
                "patient_id": str(row["patient_id"]),
                "scan_id": scan_id,
                "manifest_lesion_count": manifest_lesion_count,
                "stage4_gt_components": stage4_components,
                "delta_stage4_minus_manifest": stage4_components - manifest_lesion_count,
                "tumor_voxels": int(row["tumor_voxels"]),
                "output_shape": str(row["output_shape"]),
            }
        )
    write_table_both(component_count_path, component_count_rows)
    if args.write_current:
        write_table_both(RESULTS / "observability_scores_current.tsv", lesion_rows)
        write_table_both(RESULTS / "observer_lesion_detection_current.tsv", detection_rows)
        write_table_both(RESULTS / "gt_component_count_by_scan_current.tsv", component_count_rows)

    trained_observer_model_count = len(args.families) * 5
    # For a given held-out case, only one fold model per family is truly OOF.
    # Using the other four fold models from the same family would include models trained on the patient
    # in its own observability label.
    oof_observer_count_expected = len(args.families)
    expected_detection_rows = len(lesion_rows) * len(args.families)
    expected_manifest_lesions = int(pd.to_numeric(manifest["lesion_count"], errors="coerce").fillna(0).sum())
    family_loo_spearman: dict[str, Any] = {}
    if not lesion_frame.empty:
        for family in args.families:
            corr = spearmanr(lesion_frame["O_det"], lesion_frame[f"leave_out_{family}_O_det"], nan_policy="omit")
            family_loo_spearman[family] = {"rho": float(corr.statistic), "pvalue": float(corr.pvalue)}
        size_corr = spearmanr(np.log10(lesion_frame["gt_volume_mm3"].astype(float) + 1.0), lesion_frame["O_det"], nan_policy="omit")
        size_o_det_spearman = {"rho": float(size_corr.statistic), "pvalue": float(size_corr.pvalue)}
    else:
        size_o_det_spearman = {"rho": math.nan, "pvalue": math.nan}

    component_count_matches_manifest = expected_manifest_lesions == len(lesion_rows)
    component_count_mismatch = [row for row in component_count_rows if int(row["delta_stage4_minus_manifest"]) != 0]
    checks = {
        "no_missing_predictions": len(prediction_missing) == 0,
        "lesion_rows_nonzero": len(lesion_rows) > 0,
        "detection_rows_match_expected": len(detection_rows) == expected_detection_rows,
        "observer_count_per_lesion_is_3_oof": bool(lesion_frame["n_observers"].eq(oof_observer_count_expected).all()) if not lesion_frame.empty else False,
        "output_scores_exist": score_path.exists() and score_path.with_suffix(".parquet").exists(),
        "output_details_exist": detail_path.exists() and detail_path.with_suffix(".parquet").exists(),
        "component_count_audit_exists": component_count_path.exists() and component_count_path.with_suffix(".parquet").exists(),
    }
    warnings: list[str] = []
    if not component_count_matches_manifest:
        warnings.append(
            f"Stage 3 manifest lesion_count sum is {expected_manifest_lesions}, but Stage 4 connected components in observer grid are {len(lesion_rows)}."
        )
    if abs(float(size_o_det_spearman["rho"])) > 0.95:
        warnings.append("O_det has very high Spearman correlation with log10 lesion volume; downstream analyses must be size-adjusted.")

    critical_pass = all(checks.values()) and len(prediction_missing) == 0
    summary = {
        "created_at": utc_now(),
        "tag": args.tag,
        "stage": "Stage 4",
        "stage_name": "observer-bank observability labels",
        "status": "PASS" if critical_pass and not warnings else ("PASS_WITH_WARNINGS" if critical_pass else "FAILED"),
        "mode": "SMOKE" if args.limit_cases else "FULL",
        "checks": checks,
        "manifest_lesion_count_matches_stage4_components": component_count_matches_manifest,
        "component_count_mismatch_scan_count": len(component_count_mismatch),
        "component_count_mismatch_scans_first20": component_count_mismatch[:20],
        "families": args.families,
        "cases": int(len(manifest)),
        "expected_manifest_lesions": expected_manifest_lesions,
        "stage4_gt_components": int(len(lesion_rows)),
        "trained_observer_models_total": trained_observer_model_count,
        "n_oof_observers_per_lesion_expected": oof_observer_count_expected,
        "detection_rows": int(len(detection_rows)),
        "prediction_missing_count": len(prediction_missing),
        "prediction_missing_first20": prediction_missing[:20],
        "prediction_components_after_10mm3_filter": dict(prediction_component_counter),
        "n_detected_distribution": {str(k): int(v) for k, v in Counter(lesion_frame["n_detected"].astype(int)).items()} if not lesion_frame.empty else {},
        "O_det_summary": summarize_numeric(lesion_frame["O_det"]) if not lesion_frame.empty else {},
        "O_seg_surface_dice2mm_summary": summarize_numeric(lesion_frame["O_seg_surface_dice2mm"]) if not lesion_frame.empty else {},
        "O_comb_summary": summarize_numeric(lesion_frame["O_comb"]) if not lesion_frame.empty else {},
        "bottom_cutoffs": {
            key: float(lesion_frame[key].iloc[0])
            for key in lesion_frame.columns
            if key.startswith("O_det_bottom") and not lesion_frame.empty
        },
        "family_leave_one_out_spearman": family_loo_spearman,
        "size_log10_volume_vs_O_det_spearman": size_o_det_spearman,
        "stage2_center_match_within_5mm_count": int(lesion_frame["stage2_nearest_within_5mm"].sum()) if not lesion_frame.empty else 0,
        "score_tsv": rel(score_path),
        "score_parquet": rel(score_path.with_suffix(".parquet")),
        "detail_tsv": rel(detail_path),
        "detail_parquet": rel(detail_path.with_suffix(".parquet")),
        "component_count_tsv": rel(component_count_path),
        "component_count_parquet": rel(component_count_path.with_suffix(".parquet")),
        "current_score_tsv": rel(RESULTS / "observability_scores_current.tsv") if args.write_current else "",
        "current_detail_tsv": rel(RESULTS / "observer_lesion_detection_current.tsv") if args.write_current else "",
        "current_component_count_tsv": rel(RESULTS / "gt_component_count_by_scan_current.tsv") if args.write_current else "",
        "method_notes": [
            "GT lesions are connected components in the Stage 3 observer-input tumor mask grid.",
            "Observer predictions are Stage 3 OOF binary masks exported at softmax threshold 0.5.",
            "Although the bank has 15 trained models, each lesion has 3 strictly OOF observer predictions: one held-out fold model per family.",
            "Prediction components smaller than 10 mm3 are removed before matching.",
            "Detection uses one-to-one Hungarian matching between GT components dilated by 2 mm and prediction components.",
            "O_det uses Jeffreys shrinkage: (n_detected + 0.5) / (n_observers + 1).",
            "O_seg_surface_dice2mm is the mean surface Dice@2mm among detected observer matches; O_comb = O_det * O_seg_surface_dice2mm.",
        ],
        "warnings": warnings,
    }
    summary_path = REPORTS / f"stage4_observability_labels_{args.tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if args.write_current:
        (REPORTS / "stage4_observability_labels_current.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

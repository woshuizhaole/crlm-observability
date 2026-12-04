"""Lesion-level detection labels.

physical_structure, remove_small_components, dice_iou, surface_dice and match_prediction_to_gt implement the same
matching as pipeline/13_observability_labels.py (2 mm physical dilation of the reference component, prediction
components >= 10 mm3, one-to-one Hungarian assignment). Additional rule options (any-overlap, dilation, minimum size)
are used by the matching-rule sensitivity analysis.
"""
from __future__ import annotations

import math
from typing import Any

import cc3d
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment

try:
    from surface_distance import metrics as surface_metrics
except Exception:  # pragma: no cover
    surface_metrics = None

SURFACE_METRICS_AVAILABLE = surface_metrics is not None


def physical_structure(spacing_zyx: tuple[float, float, float], radius_mm: float) -> np.ndarray:
    if radius_mm <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    ranges = [range(-int(math.ceil(radius_mm / s)), int(math.ceil(radius_mm / s)) + 1) for s in spacing_zyx]
    shape = [len(r) for r in ranges]
    structure = np.zeros(shape, dtype=bool)
    for iz, dz in enumerate(ranges[0]):
        for iy, dy in enumerate(ranges[1]):
            for ix, dx in enumerate(ranges[2]):
                d = math.sqrt((dz * spacing_zyx[0]) ** 2 + (dy * spacing_zyx[1]) ** 2 + (dx * spacing_zyx[2]) ** 2)
                if d <= radius_mm + 1e-9:
                    structure[iz, iy, ix] = True
    return structure


def gt_components(gt: np.ndarray) -> tuple[np.ndarray, int]:
    labels, n = cc3d.connected_components(gt.astype(np.uint8), connectivity=26, return_N=True)
    return labels, int(n)


def remove_small_components(pred: np.ndarray, min_voxels: int) -> tuple[np.ndarray, int, dict[int, int]]:
    labels, n_components = cc3d.connected_components(pred.astype(np.uint8), connectivity=26, return_N=True)
    if n_components == 0:
        return labels, 0, {}
    counts = np.bincount(labels.reshape(-1))
    keep = np.zeros(n_components + 1, dtype=bool)
    for c in range(1, n_components + 1):
        keep[c] = counts[c] >= min_voxels
    filtered = keep[labels]
    labels, n_filtered = cc3d.connected_components(filtered.astype(np.uint8), connectivity=26, return_N=True)
    counts = np.bincount(labels.reshape(-1))
    return labels, int(n_filtered), {c: int(counts[c]) for c in range(1, n_filtered + 1)}


def bbox_from_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        e = np.asarray([-1, -1, -1], dtype=int)
        return e, e
    return coords.min(axis=0).astype(int), coords.max(axis=0).astype(int)


def crop_pair(a: np.ndarray, b: np.ndarray, pad: int = 2) -> tuple[np.ndarray, np.ndarray]:
    union = a | b
    if not union.any():
        return a, b
    lo, hi = bbox_from_mask(union)
    lo = np.maximum(lo - pad, 0)
    hi = np.minimum(hi + pad, np.asarray(union.shape) - 1)
    sl = tuple(slice(int(lo[i]), int(hi[i]) + 1) for i in range(3))
    return a[sl], b[sl]


def dice_iou(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    inter = float(np.logical_and(a, b).sum())
    denom = float(a.sum() + b.sum())
    union = float(np.logical_or(a, b).sum())
    return (2.0 * inter / denom if denom else 1.0), (inter / union if union else 1.0)


def surface_dice(gt: np.ndarray, pred: np.ndarray, spacing_zyx: tuple[float, float, float], tol: float) -> float:
    if not gt.any() or not pred.any():
        return 0.0
    cg, cp = crop_pair(gt, pred, pad=3)
    if surface_metrics is not None:
        d = surface_metrics.compute_surface_distances(cg.astype(bool), cp.astype(bool), spacing_zyx)
        return float(surface_metrics.compute_surface_dice_at_tolerance(d, tol))
    return dice_iou(cg, cp)[0]


def _empty_match() -> dict[str, Any]:
    return {"detected": 0, "pred_component_label": 0, "pred_component_voxels": 0, "dilated_overlap_voxels": 0,
            "raw_overlap_voxels": 0, "dice": 0.0, "iou": 0.0, "surface_dice_2mm": 0.0}


def overlap_matrix(gt_labels: np.ndarray, n_gt: int, pred_labels: np.ndarray, n_pred: int,
                   structure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    overlap = np.zeros((n_gt, n_pred), dtype=np.int64)
    raw = np.zeros((n_gt, n_pred), dtype=np.int64)
    if n_gt == 0 or n_pred == 0:
        return overlap, raw
    for g in range(1, n_gt + 1):
        m = gt_labels == g
        md = binary_dilation(m, structure=structure)
        v = pred_labels[md]
        if v.size:
            overlap[g - 1, :] = np.bincount(v, minlength=n_pred + 1)[1:n_pred + 1]
        v = pred_labels[m]
        if v.size:
            raw[g - 1, :] = np.bincount(v, minlength=n_pred + 1)[1:n_pred + 1]
    return overlap, raw


def match_prediction_to_gt(gt_labels: np.ndarray, n_gt: int, pred_labels: np.ndarray, n_pred: int,
                           pred_counts: dict[int, int], structure: np.ndarray, spacing_zyx: tuple[float, float, float],
                           tol: float = 2.0, rule: str = "hungarian", compute_seg: bool = True,
                           overlap: np.ndarray | None = None, raw: np.ndarray | None = None
                           ) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Return per-GT match dict and scan-level component accounting.

    rule='hungarian': one-to-one assignment maximising dilated overlap (primary rule).
    rule='any_overlap': a GT is detected if any prediction component overlaps its dilated mask.
    Accounting (two explicit FP definitions):
      n_unmatched_pred      = prediction components not assigned to any GT under the rule (STRICT FP; under
                              Hungarian this includes extra fragments that touch an already-matched GT);
      n_pred_touching_no_gt = prediction components overlapping no dilated GT at all (DISJOINT FP);
      n_merge_pred          = prediction components overlapping >=2 dilated GT;
      n_split_gt            = GT components overlapped by >=2 prediction components.
    """
    res = {g: _empty_match() for g in range(1, n_gt + 1)}
    acct = {"n_gt": n_gt, "n_pred": n_pred, "n_unmatched_pred": n_pred, "n_pred_touching_no_gt": n_pred,
            "n_merge_pred": 0, "n_split_gt": 0}
    if n_gt == 0 or n_pred == 0:
        return res, acct
    if overlap is None or raw is None:
        overlap, raw = overlap_matrix(gt_labels, n_gt, pred_labels, n_pred, structure)
    touching = overlap > 0
    acct["n_merge_pred"] = int((touching.sum(axis=0) >= 2).sum())
    acct["n_split_gt"] = int((touching.sum(axis=1) >= 2).sum())
    matched_pred: set[int] = set()
    pairs: list[tuple[int, int]] = []
    if rule == "hungarian":
        ga, pa = linear_sum_assignment(-overlap)
        for g, p in zip(ga, pa):
            if overlap[g, p] > 0:
                pairs.append((int(g), int(p)))
    elif rule == "any_overlap":
        for g in range(n_gt):
            if touching[g].any():
                pairs.append((g, int(np.argmax(overlap[g]))))
    else:
        raise ValueError(rule)
    acct["n_pred_touching_no_gt"] = int((~touching.any(axis=0)).sum())
    if rule == "any_overlap":
        # every component touching >=1 GT counts as assigned (it contributes to a detection)
        acct["n_unmatched_pred"] = acct["n_pred_touching_no_gt"]
    else:
        acct["n_unmatched_pred"] = int(n_pred - len({p for _, p in pairs}))
    for g, p in pairs:
        gi, pi = g + 1, p + 1
        matched_pred.add(pi)
        d = {"detected": 1, "pred_component_label": pi, "pred_component_voxels": int(pred_counts.get(pi, 0)),
             "dilated_overlap_voxels": int(overlap[g, p]), "raw_overlap_voxels": int(raw[g, p])}
        if compute_seg:
            gm = gt_labels == gi
            pm = pred_labels == pi
            dc, io = dice_iou(gm, pm)
            d.update({"dice": float(dc), "iou": float(io), "surface_dice_2mm": surface_dice(gm, pm, spacing_zyx, tol)})
        else:
            d.update({"dice": math.nan, "iou": math.nan, "surface_dice_2mm": math.nan})
        res[gi] = d
    return res, acct


def o_det(k: float, n: float) -> float:
    return (k + 0.5) / (n + 1.0)


def detect_scan(gt: np.ndarray, spacing_zyx: tuple[float, float, float], preds: dict[str, np.ndarray],
                dilation_mm: float = 2.0, min_pred_volume_mm3: float = 10.0, tol: float = 2.0,
                rule: str = "hungarian", compute_seg: bool = True, gt_labels: np.ndarray | None = None,
                n_gt: int | None = None) -> tuple[np.ndarray, int, dict[str, dict[int, dict[str, Any]]], dict[str, dict]]:
    """Detection of all GT components of one scan by each observer prediction (binary arrays)."""
    if gt_labels is None:
        gt_labels, n_gt = gt_components(gt)
    voxel_mm3 = float(np.prod(spacing_zyx))
    min_vox = max(1, int(math.ceil(min_pred_volume_mm3 / voxel_mm3))) if min_pred_volume_mm3 > 0 else 1
    structure = physical_structure(spacing_zyx, dilation_mm)
    out: dict[str, dict[int, dict[str, Any]]] = {}
    acc: dict[str, dict] = {}
    for oid, pred in preds.items():
        if pred.shape != gt_labels.shape:
            raise RuntimeError(f"shape mismatch {oid}: {pred.shape} vs {gt_labels.shape}")
        pl, npred, pc = remove_small_components(pred > 0, min_vox)
        out[oid], acc[oid] = match_prediction_to_gt(gt_labels, n_gt, pl, npred, pc, structure, spacing_zyx, tol,
                                                    rule=rule, compute_seg=compute_seg)
    return gt_labels, int(n_gt), out, acc

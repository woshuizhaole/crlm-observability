"""Lesion features computed with the extraction code of pipeline/18_extract_lesion_features.py (process_scan), imported
as a module so that feature definitions are identical across cohorts and perturbations. Callers supply a manifest-like row with (absolute)
image/tumor/liver paths and crop box (crop only used to replay the vessel mask), a label table with gt_component_index
matching the 26-connected components of the supplied tumour mask, scan metadata and scan-level burden.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from common import load_step

F5 = load_step("18_extract_lesion_features.py", "lesion_feature_extraction")

TARGET_COLS = ["O_det", "O_seg_surface_dice2mm", "O_seg_dice", "O_comb", "n_detected", "n_observers", "raw_detection_rate",
               "low_observability_bottom10", "low_observability_bottom20", "low_observability_bottom30"]


def extract(scan_id: str, labels: pd.DataFrame, manifest_row: dict[str, Any] | pd.Series, scan_meta: dict[str, Any],
            burden: dict[str, Any]) -> list[dict[str, Any]]:
    lab = labels.copy()
    for c in TARGET_COLS:
        if c not in lab.columns:
            lab[c] = float("nan")
    for c in ["dataset", "observer_manifest_fold"]:
        if c not in lab.columns:
            lab[c] = "" if c == "dataset" else -1
    return F5.process_scan(scan_id, lab, pd.Series(manifest_row), scan_meta, {str(scan_id): burden})


def burden_from_mask(tumor_bool, spacing_xyz) -> dict[str, float]:
    import cc3d
    import numpy as np
    lab, n = cc3d.connected_components(tumor_bool.astype("uint8"), connectivity=26, return_N=True)
    vox = float(np.prod(spacing_xyz))
    vols = np.bincount(lab.reshape(-1))[1:] * vox if n else np.array([0.0])
    tot = float(vols.sum())
    return {"scan_lesion_count": int(n), "scan_total_tumor_volume_mm3": tot,
            "scan_largest_lesion_volume_mm3": float(vols.max()) if n else 0.0,
            "scan_log10_total_tumor_volume_mm3": float(np.log10(tot + 1.0))}

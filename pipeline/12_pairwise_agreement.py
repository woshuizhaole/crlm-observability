#!/usr/bin/env python3
"""Pairwise agreement (Dice, Jaccard) of the out-of-fold segmentations of the three observer families."""

from __future__ import annotations

import sys
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import SimpleITK as sitk


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
METADATA = PROJECT_ROOT / "metadata"
PREDICTIONS = PROJECT_ROOT / "predictions" / "oof"
REPORTS = PROJECT_ROOT / "reports" / "qc"
RESULTS = PROJECT_ROOT / "results" / "observer_bank"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def read_mask(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))) > 0


def binary_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    inter = float(np.logical_and(a, b).sum())
    a_sum = float(a.sum())
    b_sum = float(b.sum())
    union = float(np.logical_or(a, b).sum())
    return {
        "dice": (2.0 * inter / (a_sum + b_sum)) if (a_sum + b_sum) else 1.0,
        "jaccard": (inter / union) if union else 1.0,
        "positive_rate_a": a_sum / float(a.size),
        "positive_rate_b": b_sum / float(b.size),
        "intersection_voxels": inter,
        "union_voxels": union,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+", default=["SegResNet", "DynUNet", "SwinUNETR"])
    parser.add_argument("--tag", default=datetime.now().strftime("%Y%m%dT%H%M%S"))
    args = parser.parse_args()

    manifest = pd.read_csv(METADATA / "stage3_tcia_crlm_observer_manifest_current.tsv", sep="\t")
    expected = manifest[["scan_id", "fold"]].copy()
    expected["scan_id"] = expected["scan_id"].astype(str)

    family_paths: dict[str, dict[str, Path]] = {}
    family_counts: dict[str, int] = {}
    missing: list[dict[str, str]] = []
    for family in args.families:
        paths: dict[str, Path] = {}
        for _, row in expected.iterrows():
            scan_id = str(row["scan_id"])
            fold = int(row["fold"])
            pred = PREDICTIONS / family / f"fold_{fold}" / f"{scan_id}.nii.gz"
            if not pred.exists():
                missing.append({"family": family, "scan_id": scan_id, "path": rel(pred)})
            else:
                paths[scan_id] = pred
        family_paths[family] = paths
        family_counts[family] = len(paths)

    rows: list[dict[str, Any]] = []
    pair_summaries: dict[str, dict[str, Any]] = {}
    for family_a, family_b in combinations(args.families, 2):
        pair_key = f"{family_a}_vs_{family_b}"
        pair_rows: list[dict[str, Any]] = []
        shared = sorted(set(family_paths[family_a]) & set(family_paths[family_b]))
        for scan_id in shared:
            a = read_mask(family_paths[family_a][scan_id])
            b = read_mask(family_paths[family_b][scan_id])
            metrics = binary_metrics(a, b)
            row = {
                "family_a": family_a,
                "family_b": family_b,
                "scan_id": scan_id,
                "prediction_a": rel(family_paths[family_a][scan_id]),
                "prediction_b": rel(family_paths[family_b][scan_id]),
                **metrics,
            }
            rows.append(row)
            pair_rows.append(row)
        dice_values = np.asarray([r["dice"] for r in pair_rows], dtype=float)
        jaccard_values = np.asarray([r["jaccard"] for r in pair_rows], dtype=float)
        pair_summaries[pair_key] = {
            "shared_cases": len(shared),
            "mean_dice": float(dice_values.mean()) if dice_values.size else None,
            "median_dice": float(np.median(dice_values)) if dice_values.size else None,
            "p10_dice": float(np.quantile(dice_values, 0.10)) if dice_values.size else None,
            "p90_dice": float(np.quantile(dice_values, 0.90)) if dice_values.size else None,
            "mean_jaccard": float(jaccard_values.mean()) if jaccard_values.size else None,
            "median_jaccard": float(np.median(jaccard_values)) if jaccard_values.size else None,
        }

    if not rows:
        raise RuntimeError("No pairwise rows were computed")

    out_tsv = RESULTS / f"stage3_observer_pairwise_agreement_{args.tag}.tsv"
    write_rows(out_tsv, rows)
    pd.DataFrame(rows).to_parquet(out_tsv.with_suffix(".parquet"), index=False)
    current_tsv = RESULTS / "stage3_observer_pairwise_agreement_current.tsv"
    write_rows(current_tsv, rows)
    pd.DataFrame(rows).to_parquet(current_tsv.with_suffix(".parquet"), index=False)

    dice_means = [v["mean_dice"] for v in pair_summaries.values() if v["mean_dice"] is not None]
    summary = {
        "created_at": utc_now(),
        "tag": args.tag,
        "status": "PASS" if not missing and all(v["shared_cases"] == 197 for v in pair_summaries.values()) else "FAILED",
        "families": args.families,
        "expected_cases": 197,
        "family_prediction_counts": family_counts,
        "pair_summaries": pair_summaries,
        "mean_pairwise_dice_range": [float(min(dice_means)), float(max(dice_means))] if dice_means else None,
        "rows": len(rows),
        "agreement_tsv": rel(out_tsv),
        "agreement_parquet": rel(out_tsv.with_suffix(".parquet")),
        "current_tsv": rel(current_tsv),
        "current_parquet": rel(current_tsv.with_suffix(".parquet")),
        "missing_count": len(missing),
        "missing_first20": missing[:20],
        "notes": [
            "Agreement is computed on final binary OOF masks at the scan level.",
            "Heterogeneity/consistency summary only; observability labels are not computed here.",
        ],
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS / f"stage3_observer_pairwise_agreement_{args.tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (REPORTS / "stage3_observer_pairwise_agreement_current.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

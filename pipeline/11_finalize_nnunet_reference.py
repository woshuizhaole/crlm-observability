#!/usr/bin/env python3
"""Collect the nnU-Net reference-model validation (out-of-fold) outputs.

nnU-Net v2 stores validation probabilities when training is launched with
``--npz``. This script links those softmax files and derives a
binary-tumor log-odds array for downstream code that expects a
``reference_logits`` directory.
"""

from __future__ import annotations

import sys
import argparse
import csv
import json
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
METADATA = PROJECT_ROOT / "metadata"
REPORTS = PROJECT_ROOT / "reports" / "qc"
PREDICTIONS = PROJECT_ROOT / "predictions"
NNUNET_RESULTS = (
    PROJECT_ROOT
    / "models"
    / "nnunet_reference"
    / "Dataset501_TCIACRLM"
    / "nnUNetTrainer__nnUNetPlans__3d_fullres"
)
NNUNET_PREPROCESSED = PROJECT_ROOT / "data_processed" / "nnunet_preprocessed" / "Dataset501_TCIACRLM"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


def force_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.relpath(src, start=dst.parent), dst)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def extract_tumor_probability(npz_path: Path) -> tuple[np.ndarray, str, tuple[int, ...]]:
    with np.load(npz_path) as payload:
        key = "probabilities" if "probabilities" in payload.files else payload.files[0]
        arr = np.asarray(payload[key])
    original_shape = tuple(int(x) for x in arr.shape)
    if arr.ndim >= 4 and arr.shape[0] >= 2:
        tumor = arr[1]
    elif arr.ndim >= 4 and arr.shape[0] == 1:
        tumor = arr[0]
    elif arr.ndim == 3:
        tumor = arr
    else:
        raise ValueError(f"Unsupported probability array shape for {npz_path}: {arr.shape}")
    return tumor.astype(np.float32, copy=False), key, original_shape


def derive_log_odds(npz_path: Path, out_path: Path, case_id: str, scan_id: str, fold: int) -> dict[str, Any]:
    tumor, key, original_shape = extract_tumor_probability(npz_path)
    clipped = np.clip(tumor, 1e-6, 1 - 1e-6)
    log_odds = np.log(clipped / (1 - clipped)).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        logit_tumor=log_odds,
        tumor_probability=tumor.astype(np.float32, copy=False),
        source_npz=str(npz_path),
        source_key=key,
        original_probability_shape=np.asarray(original_shape, dtype=np.int32),
        case_id=case_id,
        scan_id=scan_id,
        fold=np.asarray(fold, dtype=np.int16),
        note=(
            "Derived log-odds from nnU-Net saved softmax probabilities; "
            "not raw pre-softmax network activations."
        ),
    )
    return {
        "source_npz_key": key,
        "source_npz_shape": "x".join(map(str, original_shape)),
        "logit_min": float(np.nanmin(log_odds)),
        "logit_max": float(np.nanmax(log_odds)),
    }


def write_components(seg_path: Path, out_path: Path) -> int:
    image = sitk.ReadImage(str(seg_path))
    arr = sitk.GetArrayFromImage(image) > 0
    labels, n_components = cc3d.connected_components(arr.astype(np.uint8), connectivity=26, return_N=True)
    labels = labels.astype(np.uint32 if n_components > np.iinfo(np.uint16).max else np.uint16)
    out = sitk.GetImageFromArray(labels)
    out.CopyInformation(image)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out, str(out_path), True)
    return int(n_components)


def parse_training_log(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return {
            "log_exists": False,
            "last_epoch": None,
            "last_pseudo_dice": None,
            "problem_lines": [],
        }
    text = log_path.read_text(errors="replace")
    epochs = re.findall(r"Epoch (\d+)", text)
    pseudo = re.findall(r"Pseudo dice \[([^\]]+)\]", text)
    problem_lines = [
        line[-500:]
        for line in text.splitlines()
        if re.search(r"(?i)traceback|out of memory|cuda error|killed|exception|failed", line)
    ]
    return {
        "log_exists": True,
        "last_epoch": int(epochs[-1]) if epochs else None,
        "last_pseudo_dice": pseudo[-1] if pseudo else None,
        "problem_lines": problem_lines,
    }


def load_nnunet_validation_folds() -> dict[str, int]:
    """Return case_id -> nnU-Net validation fold from splits_final.json or files."""
    split_path = NNUNET_PREPROCESSED / "splits_final.json"
    mapping: dict[str, int] = {}
    if split_path.exists():
        splits = json.loads(split_path.read_text())
        for fold, split in enumerate(splits):
            for case_id in split.get("val", []):
                mapping[str(case_id)] = int(fold)
    if mapping:
        return mapping

    for fold_dir in sorted(NNUNET_RESULTS.glob("fold_*")):
        try:
            fold = int(fold_dir.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        for seg_path in (fold_dir / "validation").glob("*.nii.gz"):
            mapping[seg_path.name.removesuffix(".nii.gz")] = fold
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default=datetime.now().strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = pd.read_csv(METADATA / "stage3_nnunet_reference_manifest_current.tsv", sep="\t")
    validation_fold_map = load_nnunet_validation_folds()
    if not validation_fold_map:
        raise RuntimeError("Could not determine nnU-Net validation folds")
    manifest["observer_manifest_fold"] = manifest["fold"].astype(int)
    manifest["nnunet_validation_fold"] = manifest["case_id"].map(validation_fold_map)
    missing_split = manifest[manifest["nnunet_validation_fold"].isna()]["case_id"].astype(str).tolist()
    out_ref = PREDICTIONS / "reference"
    out_softmax = PREDICTIONS / "reference_softmax"
    out_logits = PREDICTIONS / "reference_logits"
    out_components = PREDICTIONS / "reference_components"

    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    fold_logs: dict[int, dict[str, Any]] = {}
    for fold in sorted(manifest["fold"].dropna().astype(int).unique()):
        fold_dir = NNUNET_RESULTS / f"fold_{fold}"
        log_candidates = sorted((PROJECT_ROOT / "logs" / "analysis").glob(f"stage3_train_nnunet_reference_fold{fold}_*.log"))
        log_path = log_candidates[-1] if log_candidates else fold_dir / next(iter(fold_dir.glob("training_log_*.txt")), Path("__missing__"))
        parsed = parse_training_log(log_path)
        fold_logs[int(fold)] = {
            **parsed,
            "log_path": rel(log_path) if log_path.exists() else "",
            "checkpoint_final": (fold_dir / "checkpoint_final.pth").exists(),
            "checkpoint_best": (fold_dir / "checkpoint_best.pth").exists(),
        }

    for _, row in manifest.sort_values(["nnunet_validation_fold", "case_id"]).iterrows():
        if pd.isna(row["nnunet_validation_fold"]):
            continue
        fold = int(row["nnunet_validation_fold"])
        observer_fold = int(row["observer_manifest_fold"])
        case_id = str(row["case_id"])
        scan_id = str(row["scan_id"])
        validation = NNUNET_RESULTS / f"fold_{fold}" / "validation"
        seg_src = validation / f"{case_id}.nii.gz"
        prob_src = validation / f"{case_id}.npz"
        pkl_src = validation / f"{case_id}.pkl"
        if not seg_src.exists():
            missing.append(rel(seg_src))
        if not prob_src.exists():
            missing.append(rel(prob_src))
        if not pkl_src.exists():
            missing.append(rel(pkl_src))
        if missing and (not seg_src.exists() or not prob_src.exists()):
            continue

        seg_out = out_ref / f"{scan_id}.nii.gz"
        softmax_out = out_softmax / f"{scan_id}.npz"
        logits_out = out_logits / f"{scan_id}.npz"
        comp_out = out_components / f"{scan_id}.nii.gz"
        if args.overwrite or not seg_out.exists():
            force_symlink(seg_src, seg_out)
        if args.overwrite or not softmax_out.exists():
            force_symlink(prob_src, softmax_out)
        if args.overwrite or not logits_out.exists():
            logit_info = derive_log_odds(prob_src, logits_out, case_id, scan_id, fold)
        else:
            logit_info = {"source_npz_key": "", "source_npz_shape": "", "logit_min": math.nan, "logit_max": math.nan}
        if args.overwrite or not comp_out.exists():
            component_count = write_components(seg_src, comp_out)
        else:
            component_count = -1

        rows.append(
            {
                "dataset": row["dataset"],
                "patient_id": row["patient_id"],
                "scan_id": scan_id,
                "case_id": case_id,
                "nnunet_validation_fold": fold,
                "observer_manifest_fold": observer_fold,
                "fold_matches_observer_manifest": fold == observer_fold,
                "reference_prediction_path": rel(seg_out),
                "reference_softmax_path": rel(softmax_out),
                "reference_logits_path": rel(logits_out),
                "reference_component_path": rel(comp_out),
                "source_validation_prediction_path": rel(seg_src),
                "source_validation_npz_path": rel(prob_src),
                "source_validation_pkl_path": rel(pkl_src),
                "component_count": component_count,
                **logit_info,
            }
        )

    if not rows:
        raise RuntimeError("No nnU-Net reference rows were finalized")

    out_manifest = METADATA / f"stage3_nnunet_reference_outputs_{args.tag}.tsv"
    write_rows(out_manifest, rows)
    pd.DataFrame(rows).to_parquet(out_manifest.with_suffix(".parquet"), index=False)
    current = METADATA / "stage3_nnunet_reference_outputs_current.tsv"
    write_rows(current, rows)
    pd.DataFrame(rows).to_parquet(current.with_suffix(".parquet"), index=False)

    fold_counts = Counter(int(r["nnunet_validation_fold"]) for r in rows)
    fold_match_count = sum(1 for r in rows if bool(r["fold_matches_observer_manifest"]))
    summary = {
        "created_at": utc_now(),
        "tag": args.tag,
        "status": "PASS"
        if len(rows) == 197
        and not missing
        and not missing_split
        and all(v["checkpoint_final"] and not v["problem_lines"] for v in fold_logs.values())
        else "FAILED",
        "expected_cases": 197,
        "finalized_cases": len(rows),
        "nnunet_validation_fold_counts": dict(sorted(fold_counts.items())),
        "fold_matches_observer_manifest": fold_match_count,
        "fold_differs_from_observer_manifest": len(rows) - fold_match_count,
        "reference_prediction_count": len(list(out_ref.glob("*.nii.gz"))),
        "reference_softmax_count": len(list(out_softmax.glob("*.npz"))),
        "reference_logits_count": len(list(out_logits.glob("*.npz"))),
        "reference_component_count": len(list(out_components.glob("*.nii.gz"))),
        "manifest_tsv": rel(out_manifest),
        "manifest_parquet": rel(out_manifest.with_suffix(".parquet")),
        "current_manifest_tsv": rel(current),
        "current_manifest_parquet": rel(current.with_suffix(".parquet")),
        "fold_logs": fold_logs,
        "missing_path_count": len(missing),
        "missing_paths_first20": missing[:20],
        "missing_split_count": len(missing_split),
        "missing_split_first20": missing_split[:20],
        "notes": [
            "reference_softmax contains symlinks to nnU-Net v2 validation .npz files saved by --npz.",
            "reference_logits contains derived tumor log-odds from softmax probabilities, not raw pre-softmax activations.",
            "reference_components contains connected-component maps from the final validation segmentations.",
            "nnU-Net generated its own five-fold splits_final.json. The reference model is finalized using nnU-Net validation folds; observer_manifest_fold is preserved for traceability and should not be interpreted as the reference fold.",
        ],
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS / f"stage3_nnunet_reference_final_qc_{args.tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (REPORTS / "stage3_nnunet_reference_final_qc_current.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

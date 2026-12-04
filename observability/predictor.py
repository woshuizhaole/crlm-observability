"""Lesion-feature model (gradient-boosted trees, CatBoost) under patient-grouped cross-validation.

Feature sets are selected from the lesion-feature table (pipeline/18_extract_lesion_features.py) with select_features():
  full              every lesion, location, patient-context and acquisition feature (70 features); target-derived
                    columns and identifiers, including the reference component index gt_component_index, are excluded;
  size              lesion size features (log volume, volume, equivalent diameter, long axis);
  metadata_context  acquisition, scan context and location features.
Model: CatBoost with a fixed number of boosting iterations (500 for classification: Logloss, balanced class weights;
600 for regression: RMSE), learning rate 0.03, depth 4, no evaluation set and no early stopping. Folds: GroupKFold(5)
by patient on the row order of the feature table (group_folds); seed 20260612 + fold. Importance: CatBoost
PredictionValuesChange (FeatureImportance) on the training pool.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.model_selection import GroupKFold

from common import PROJECT

SEED = 20260612
EXCLUDE_FROM_FULL = {"gt_component_index"}

# Columns that hold targets or observer outputs; never used as features.
TARGET_DERIVED_PATTERNS = [
    r"^target_",
    r"^O_det$",
    r"O_seg",
    r"O_comb",
    r"n_detected",
    r"raw_detection",
    r"low_observability",
    r"observer",
    r"SegResNet",
    r"DynUNet",
    r"SwinUNETR",
    r"prediction",
    r"matched_lesion_id",
    r"candidate_target_",
    r"candidate_label_positive",
    r"candidate_gt_",
]
ID_COLUMNS = {
    "lesion_id",
    "candidate_id",
    "dataset",
    "patient_id",
    "scan_id",
    "stage3_image_path",
    "stage3_liver_mask_path",
    "stage3_tumor_mask_path",
    "stage3_tumor_mask_path",
    "feature_extraction_status",
    "ct_series_uid",
    "source_image_zooms",
    "acq_kernel_raw",
    "acq_series_description",
    "lesion_center_index_zyx",
    "candidate_center_index_zyx",
}


def is_target_derived_column(col: str) -> bool:
    return any(re.search(pattern, col) for pattern in TARGET_DERIVED_PATTERNS)


def coerce_bool_targets(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.astype(int).to_numpy()
    return series.astype(str).str.lower().isin(["true", "1", "yes"]).astype(int).to_numpy()


def select_features(df: pd.DataFrame, include_prefixes: list[str] | None = None, exclude_prefixes: list[str] | None = None) -> tuple[list[str], list[str]]:
    candidates = []
    for col in df.columns:
        if col in ID_COLUMNS or is_target_derived_column(col):
            continue
        if include_prefixes and not any(col.startswith(prefix) for prefix in include_prefixes):
            continue
        if exclude_prefixes and any(col.startswith(prefix) for prefix in exclude_prefixes):
            continue
        if df[col].dtype == object:
            # Keep low-cardinality structured categorical metadata.
            if df[col].nunique(dropna=True) <= 64:
                candidates.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            candidates.append(col)
    cat_features = [col for col in candidates if df[col].dtype == object or pd.api.types.is_bool_dtype(df[col])]
    return candidates, cat_features


def prepare_X(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = df[features].copy()
    for col in X.columns:
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(str)
        elif X[col].dtype == object:
            X[col] = X[col].astype(str).replace({"": "missing", "nan": "missing", "None": "missing"})
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    return X


@lru_cache(maxsize=1)
def _feature_manifest() -> dict[str, dict[str, Any]]:
    lesion = load_features()
    full_features, full_cats = select_features(lesion)
    size_features, size_cats = select_features(lesion, include_prefixes=["lesion_log10_volume", "lesion_volume", "lesion_equivalent", "lesion_long_axis"])
    metadata_features, metadata_cats = select_features(lesion, include_prefixes=["acq_", "scan_", "lesion_center_liver_rel", "distance_to_liver_capsule", "subcapsular", "distance_to_vessel", "vessel_adjacent"])
    return {"full": {"features": full_features, "categorical_features": full_cats},
            "size": {"features": size_features, "categorical_features": size_cats},
            "metadata_context": {"features": metadata_features, "categorical_features": metadata_cats}}


def feature_sets() -> dict[str, tuple[list[str], list[str]]]:
    man = _feature_manifest()

    def fs(r, drop=()):
        f = [c for c in r["features"] if c not in drop]
        return f, [c for c in r["categorical_features"] if c in f]
    return {"full": fs(man["full"], EXCLUDE_FROM_FULL), "size": fs(man["size"]), "metadata_context": fs(man["metadata_context"])}


def load_features() -> pd.DataFrame:
    df = pd.read_parquet(PROJECT / "results/features/features_lesion_current.parquet")
    return df[df["feature_extraction_status"] == "OK"].reset_index(drop=True)


def group_folds(df: pd.DataFrame, folds: int = 5) -> np.ndarray:
    """Fold index per row: GroupKFold(5) by patient (deterministic given row order and groups)."""
    fid = np.full(len(df), -1)
    for k, (_, te) in enumerate(GroupKFold(n_splits=folds).split(np.zeros(len(df)), groups=df["patient_id"].astype(str).to_numpy())):
        fid[te] = k
    return fid


def fold_of(lesion_ids) -> np.ndarray:
    """GroupKFold(5) fold of each lesion as assigned on the full 510-lesion cohort; use this for lesion subsets so that
    every lesion keeps its cohort fold (re-running GroupKFold on a subset reshuffles folds)."""
    full = load_features()
    m = dict(zip(full["lesion_id"], group_folds(full)))
    return np.array([m[x] for x in lesion_ids])


def shuffled_group_folds(df: pd.DataFrame, seed: int, folds: int = 5) -> np.ndarray:
    pats = np.array(sorted(df["patient_id"].astype(str).unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(pats)
    sizes = df.groupby(df["patient_id"].astype(str)).size()
    # greedy balanced assignment by lesion count in shuffled order (GroupKFold-like balance, random membership)
    load = np.zeros(folds); assign = {}
    for p in pats:
        k = int(np.argmin(load)); assign[p] = k; load[k] += sizes[p]
    return df["patient_id"].astype(str).map(assign).to_numpy()


def fit_cv(df: pd.DataFrame, target: Sequence | np.ndarray, features: list[str], cats: list[str], task: str,
           fold_ids: np.ndarray | None = None, seed: int = SEED, return_models: bool = False,
           importance: bool = True, thread_count: int = 4) -> dict[str, Any]:
    """task in {'classification','regression'}; target: array aligned with df rows. Returns OOF preds, importances."""
    X = prepare_X(df, features)
    y = np.asarray(target)
    if task == "classification":
        y = coerce_bool_targets(pd.Series(y)) if y.dtype != int else y.astype(int)
    else:
        y = y.astype(float)
    fold_ids = group_folds(df) if fold_ids is None else np.asarray(fold_ids)
    cat_idx = [features.index(c) for c in cats if c in features]
    oof = np.full(len(df), np.nan)
    imps, models = [], []
    for k in sorted(np.unique(fold_ids)):
        tr, te = np.where(fold_ids != k)[0], np.where(fold_ids == k)[0]
        if task == "classification":
            m = CatBoostClassifier(iterations=500, learning_rate=0.03, depth=4, loss_function="Logloss", eval_metric="AUC",
                                   random_seed=seed + int(k), allow_writing_files=False, verbose=False, auto_class_weights="Balanced",
                                   thread_count=thread_count)
        else:
            m = CatBoostRegressor(iterations=600, learning_rate=0.03, depth=4, loss_function="RMSE", eval_metric="RMSE",
                                  random_seed=seed + int(k), allow_writing_files=False, verbose=False,
                                  thread_count=thread_count)
        trp = Pool(X.iloc[tr], y[tr], cat_features=cat_idx)
        tep = Pool(X.iloc[te], y[te], cat_features=cat_idx)
        m.fit(trp)  # fixed number of iterations, no evaluation set
        oof[te] = m.predict_proba(tep)[:, 1] if task == "classification" else m.predict(tep)
        if importance:
            imps.append(pd.DataFrame({"feature": features, "importance": m.get_feature_importance(trp, type="FeatureImportance"),
                                      "fold": int(k)}))
        if return_models:
            models.append(m)
    out = {"oof": oof, "y": y, "fold_ids": fold_ids,
           "importance": pd.concat(imps, ignore_index=True) if imps else pd.DataFrame()}
    if return_models:
        out["models"] = models
        out["X"] = X
    return out


def fit_predict(df: pd.DataFrame, target: Sequence | np.ndarray, features: list[str], cats: list[str], task: str,
                tr: np.ndarray, te: np.ndarray, seed: int, thread_count: int = 4) -> np.ndarray:
    """Single fit on rows `tr` (fixed iterations, no evaluation set), predictions for rows `te`."""
    X = prepare_X(df, features)
    y = np.asarray(target)
    y = y.astype(int) if task == "classification" else y.astype(float)
    cat_idx = [features.index(c) for c in cats if c in features]
    if task == "classification":
        m = CatBoostClassifier(iterations=500, learning_rate=0.03, depth=4, loss_function="Logloss", eval_metric="AUC", random_seed=seed,
                               allow_writing_files=False, verbose=False, auto_class_weights="Balanced", thread_count=thread_count)
    else:
        m = CatBoostRegressor(iterations=600, learning_rate=0.03, depth=4, loss_function="RMSE", eval_metric="RMSE", random_seed=seed,
                              allow_writing_files=False, verbose=False, thread_count=thread_count)
    m.fit(Pool(X.iloc[tr], y[tr], cat_features=cat_idx))
    tep = Pool(X.iloc[te], y[te], cat_features=cat_idx)
    return m.predict_proba(tep)[:, 1] if task == "classification" else m.predict(tep)

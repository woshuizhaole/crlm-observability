"""Mixed-model variance decomposition of logit observability (patient random intercept, maximum likelihood).

Blocks (entered sequentially in this order): lesion_morphology (geometry) -> appearance (local contrast) -> context
(patient context and location) -> acquisition. R2 is that of the fixed-effect predictions. Missing values are median
imputed with missingness indicators (impute_design); constant, duplicate and near-collinear columns are pruned before
fitting (prune_design).
"""
from __future__ import annotations

import argparse
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from paths import PROJECT_ROOT


BLOCKS: dict[str, list[str]] = {
    "lesion_morphology": [
        "lesion_log10_volume_mm3",
        "lesion_sphericity",
        "lesion_surface_to_volume",
    ],
    "appearance": [
        "lesion_cnr_proxy",
        "lesion_abs_contrast_to_shell",
        "lesion_boundary_gradient_mean",
    ],
    "context": [
        "subcapsular_lt5mm",
        "vessel_adjacent_lt3mm",
        "scan_lesion_count",
        "scan_log10_total_tumor_volume_mm3",
    ],
    "acquisition": [
        "acq_slice_thickness_mm",
        "acq_mean_inplane_spacing_mm",
        "scan_liver_noise_sd",
        "acq_kernel_known",
        "acq_kernel_standard_or_smooth",
        "manufacturer_known",
        "acq_kvp_is_140",
    ],
}


def safe_logit(x: pd.Series, eps: float = 1e-4) -> pd.Series:
    y = x.astype(float).clip(eps, 1.0 - eps)
    return np.log(y / (1.0 - y))


def thickness_bin(value: float) -> str:
    if not math.isfinite(value):
        return "missing"
    if value <= 1.5:
        return "le_1p5mm"
    if value <= 3.0:
        return "gt1p5_to_3mm"
    return "gt_3mm"


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = pd.read_parquet(PROJECT_ROOT / args.features)
    labels = pd.read_parquet(PROJECT_ROOT / args.labels)
    series = pd.read_parquet(PROJECT_ROOT / args.series_metadata)
    scans = pd.read_parquet(PROJECT_ROOT / args.scan_table)
    return features, labels, series, scans


def prepare_analysis_frame(features: pd.DataFrame, labels: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    label_cols = [
        "lesion_id",
        "O_det",
        "low_observability_bottom20",
        "n_detected",
        "n_observers",
    ]
    analysis = features.merge(labels[label_cols], on="lesion_id", how="inner", validate="one_to_one")
    series_cols = [
        "series_uid",
        "manufacturer",
        "manufacturer_model",
        "phase",
        "convolution_kernel",
        "slice_thickness",
    ]
    series_small = series[[c for c in series_cols if c in series.columns]].drop_duplicates("series_uid")
    analysis = analysis.merge(series_small, left_on="ct_series_uid", right_on="series_uid", how="left")
    analysis["O_det_logit"] = safe_logit(analysis["O_det"])
    analysis["acq_thickness_bin"] = analysis["acq_slice_thickness_mm"].astype(float).map(thickness_bin)
    analysis["acq_thick_gt3mm"] = (analysis["acq_slice_thickness_mm"].astype(float) > 3.0).astype(int)
    analysis["acq_thin_le3mm"] = (analysis["acq_slice_thickness_mm"].astype(float) <= 3.0).astype(int)
    analysis["acq_kvp_is_140"] = (analysis["acq_kvp"].astype(float) >= 140.0).astype(int)
    analysis["acq_kernel_group_clean"] = analysis["acq_kernel_group"].fillna("missing").astype(str).replace({"": "missing"})
    analysis["acq_kernel_known"] = (~analysis["acq_kernel_group_clean"].isin(["missing", ""])).astype(int)
    analysis["acq_kernel_standard_or_smooth"] = (
        analysis["acq_kernel_group_clean"].astype(str).str.contains("standard_or_smooth", regex=False)
    ).astype(int)
    analysis["manufacturer_clean"] = analysis.get("manufacturer", "").map(normalize_text)
    analysis["manufacturer_model_clean"] = analysis.get("manufacturer_model", "").map(normalize_text)
    analysis["manufacturer_known"] = (analysis["manufacturer_clean"].str.len() > 0).astype(int)
    phase_raw = analysis.get("phase", "").fillna("").astype(str)
    analysis["phase_group"] = np.where(phase_raw.str.len() > 0, phase_raw, "portal_venous_or_unspecified")
    analysis["equivalent_diameter_mm"] = analysis["lesion_equivalent_diameter_mm"].astype(float)
    analysis["size_bin"] = pd.cut(
        analysis["equivalent_diameter_mm"],
        bins=[-np.inf, 10.0, 20.0, np.inf],
        labels=["lt10mm", "10_to_20mm", "gt20mm"],
    ).astype(str)
    cnr_median = float(analysis["lesion_cnr_proxy"].median(skipna=True))
    analysis["cnr_bin"] = np.where(analysis["lesion_cnr_proxy"].astype(float) <= cnr_median, "low_cnr", "high_cnr")
    analysis["capsule_bin"] = np.where(analysis["subcapsular_lt5mm"].astype(bool), "peripheral_subcapsular", "central")
    for col in ["subcapsular_lt5mm", "vessel_adjacent_lt3mm"]:
        analysis[col] = analysis[col].astype(int)
    return analysis


def impute_design(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = pd.DataFrame(index=frame.index)
    for col in cols:
        if col not in frame.columns:
            continue
        values = pd.to_numeric(frame[col], errors="coerce")
        x[col] = values
        if values.isna().any():
            x[f"{col}_missing"] = values.isna().astype(float)
            median = float(values.median(skipna=True)) if values.notna().any() else 0.0
            x[col] = values.fillna(median)
    return x.astype(float)


def prune_design(x: pd.DataFrame, protected: set[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    protected = protected or set()
    if x.empty:
        return x, []
    dropped: list[str] = []
    x = x.copy()
    for col in list(x.columns):
        values = x[col].astype(float)
        if col not in protected and (values.std(ddof=0) <= 1e-12 or values.nunique(dropna=False) <= 1):
            dropped.append(f"{col}:constant")
            x = x.drop(columns=[col])
    for i, col in enumerate(list(x.columns)):
        if col not in x.columns:
            continue
        for other in list(x.columns)[i + 1 :]:
            if other not in x.columns:
                continue
            if np.allclose(x[col].to_numpy(dtype=float), x[other].to_numpy(dtype=float), atol=1e-12, rtol=1e-12):
                drop = other if other not in protected else col
                if drop in x.columns and drop not in protected:
                    dropped.append(f"{drop}:duplicate_of:{col}")
                    x = x.drop(columns=[drop])
    if x.shape[1] > 1:
        corr = x.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        for col in list(upper.columns):
            if col not in x.columns or col in protected:
                continue
            if (upper[col].dropna() > 0.999).any():
                dropped.append(f"{col}:corr_gt_0.999")
                x = x.drop(columns=[col])
    return x, dropped


def fit_regression(y: pd.Series, x: pd.DataFrame, groups: pd.Series) -> dict:
    """Linear mixed model (patient random intercept, maximum likelihood) on the pruned design.

    Four optimisers (lbfgs, powell, nm, bfgs) are run and the fit with the highest finite log-likelihood is kept (the
    maximum-likelihood estimate; single optimisers can return degenerate fits, e.g. an intercept-only model with
    llf=+inf or a lower local optimum); an OLS fit with patient-clustered errors is used only if all optimisers fail
    (reported via model_type)."""
    x, dropped_columns = prune_design(x)
    x_const = sm.add_constant(x, has_constant="add")
    messages = []
    model = sm.MixedLM(y.astype(float), x_const.astype(float), groups=groups.astype(str))
    best, best_m = None, None

    def attempt(method):
        nonlocal best, best_m
        try:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                res = model.fit(reml=False, method=method, maxiter=500, disp=False)
            if not np.isfinite(res.llf):
                messages.append(f"MixedLM_{method}_nonfinite_llf:{res.llf}")
                return
            messages.append(f"MixedLM_{method}_llf:{res.llf:.4f}")
            if best is None or res.llf > best.llf + 1e-9:
                best, best_m = res, method
        except Exception as exc:  # noqa: BLE001
            messages.append(f"MixedLM_{method}_failed:{type(exc).__name__}:{exc}")
    for m in ["lbfgs", "powell", "nm", "bfgs"]:  # all four; the highest finite llf is the ML estimate
        attempt(m)
    if best is None:
        model_type = "OLS_cluster_patient"
        result = sm.OLS(y.astype(float), x_const.astype(float)).fit(cov_type="cluster", cov_kwds={"groups": groups.astype(str)})
        riv = math.nan
    else:
        result, model_type = best, f"MixedLM_{best_m}_maxllf"
        riv = float(np.asarray(result.cov_re)[0, 0]) if hasattr(result, "cov_re") and result.cov_re.size else math.nan
    pred = np.asarray(result.predict(x_const.astype(float)), dtype=float)
    yy = y.astype(float).to_numpy()
    sse = float(np.sum((yy - pred) ** 2)); sst = float(np.sum((yy - yy.mean()) ** 2))
    return {"model_type": model_type, "result": result, "x_columns": list(x_const.columns), "n_rows": int(len(y)),
            "r2_fixed_prediction": float(1.0 - sse / sst) if sst > 0 else math.nan, "random_intercept_variance": riv,
            "fit_warning": "; ".join(messages), "dropped_columns": dropped_columns}


def coefficients_table(model_info: dict[str, Any]) -> pd.DataFrame:
    result = model_info["result"]
    rows: list[dict[str, Any]] = []
    for name in model_info["x_columns"]:
        estimate = float(result.params.get(name, math.nan))
        se = float(result.bse.get(name, math.nan)) if hasattr(result, "bse") else math.nan
        stat_value = estimate / se if se and math.isfinite(se) and se > 0 else math.nan
        p_value = float(result.pvalues.get(name, math.nan)) if hasattr(result, "pvalues") else math.nan
        rows.append(
            {
                "term": name,
                "estimate": estimate,
                "std_error": se,
                "z_or_t": stat_value,
                "p_value": p_value,
                "ci95_low": estimate - 1.96 * se if math.isfinite(se) else math.nan,
                "ci95_high": estimate + 1.96 * se if math.isfinite(se) else math.nan,
                "model_type": model_info["model_type"],
                "n_rows": model_info["n_rows"],
            }
        )
    return pd.DataFrame(rows)


def variance_partition(frame: pd.DataFrame, y_col: str, groups: pd.Series) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    ordered_blocks = ["lesion_morphology", "appearance", "context", "acquisition"]
    current_cols: list[str] = []
    null_x = pd.DataFrame(index=frame.index)
    null_fit = fit_regression(frame[y_col], null_x, groups)
    prev_r2 = null_fit["r2_fixed_prediction"]
    rows.append(
        {
            "step": "null_patient_random_intercept",
            "added_block": "null",
            "n_features": 0,
            "r2_fixed_prediction": prev_r2,
            "delta_r2_vs_previous": math.nan,
            "model_type": null_fit["model_type"],
            "fit_warning": null_fit["fit_warning"],
            "dropped_columns": "|".join(null_fit.get("dropped_columns", [])),
        }
    )
    fitted["null"] = null_fit
    for block in ordered_blocks:
        current_cols.extend([c for c in BLOCKS[block] if c in frame.columns])
        x = impute_design(frame, current_cols)
        fit = fit_regression(frame[y_col], x, groups)
        rows.append(
            {
                "step": "+".join(ordered_blocks[: ordered_blocks.index(block) + 1]),
                "added_block": block,
                "n_features": int(x.shape[1]),
                "r2_fixed_prediction": fit["r2_fixed_prediction"],
                "delta_r2_vs_previous": float(fit["r2_fixed_prediction"] - prev_r2)
                if math.isfinite(fit["r2_fixed_prediction"]) and math.isfinite(prev_r2)
                else math.nan,
                "model_type": fit["model_type"],
                "fit_warning": fit["fit_warning"],
                "dropped_columns": "|".join(fit.get("dropped_columns", [])),
            }
        )
        prev_r2 = fit["r2_fixed_prediction"]
        fitted[block] = fit
    return pd.DataFrame(rows), fitted

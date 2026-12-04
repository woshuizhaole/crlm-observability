"""Variance decomposition of logit observability (observability/mixed_models.py).

run(labels) fits the sequential-block mixed-model variance partition (blocks morphology -> appearance -> context ->
acquisition, patient random intercept, maximum likelihood, outcome logit(O_det)) for any label table with columns
lesion_id, O_det, low_observability_bottom20, n_detected, n_observers.
fit_blocks(analysis, blocks_subset) refits one model with an arbitrary subset of blocks (for LMG / bootstrap refits).
"""
from __future__ import annotations

import argparse
import warnings

import pandas as pd

import mixed_models as MM
from common import PROJECT

ORDER = ["lesion_morphology", "appearance", "context", "acquisition"]


def inputs():
    a = argparse.Namespace(features=str(PROJECT / "results/features/features_lesion_current.parquet"),
                           labels=str(PROJECT / "results/observability/observability_scores_current.parquet"),
                           series_metadata=str(PROJECT / "metadata/stage2_series_metadata_current.parquet"),
                           scan_table=str(PROJECT / "metadata/stage2_scan_table_current.parquet"))
    return MM.load_inputs(a)


def analysis_frame(labels: pd.DataFrame | None = None, features: pd.DataFrame | None = None) -> pd.DataFrame:
    """features: optional replacement lesion-feature table (same schema as features_lesion_current, e.g. recomputed on
    perturbed masks); default = development-cohort lesion features."""
    ofeatures, olabels, series, scans = inputs()
    lab = olabels if labels is None else labels
    return MM.prepare_analysis_frame(ofeatures if features is None else features, lab, series)


def run(labels: pd.DataFrame | None = None, features: pd.DataFrame | None = None):
    an = analysis_frame(labels, features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vf, fitted = MM.variance_partition(an, "O_det_logit", an["patient_id"])
    return an, vf, fitted, MM.coefficients_table(fitted["acquisition"])


def fit_blocks(an: pd.DataFrame, blocks: list[str], y_col: str = "O_det_logit", groups: pd.Series | None = None) -> float:
    """R2 (fixed-effect prediction) of a model containing the given blocks (in ORDER)."""
    cols = [c for b in ORDER if b in blocks for c in MM.BLOCKS[b] if c in an.columns]
    x = MM.impute_design(an, cols) if cols else pd.DataFrame(index=an.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = MM.fit_regression(an[y_col], x, an["patient_id"] if groups is None else groups)
    return float(f["r2_fixed_prediction"])


def fit_blocks_full(an: pd.DataFrame, blocks: list[str], y_col: str = "O_det_logit", groups: pd.Series | None = None) -> dict:
    cols = [c for b in ORDER if b in blocks for c in MM.BLOCKS[b] if c in an.columns]
    x = MM.impute_design(an, cols) if cols else pd.DataFrame(index=an.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MM.fit_regression(an[y_col], x, an["patient_id"] if groups is None else groups)

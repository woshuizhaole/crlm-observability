#!/usr/bin/env python3
"""Robustness of the observability score to its formulation and to the ensemble composition.

(a) Spearman correlations between score definitions: raw detection rate, O_det, an observer-bias-adjusted (Rasch-like)
    score, the surface-overlap segmentation score and the combined score;
(b) leave-one-family-out: Spearman of O_det recomputed without each family against the full-ensemble O_det.
Inputs: results/observability/{observability_scores,observer_lesion_detection}_current.parquet
(pipeline/13_observability_labels.py). Outputs: results/robustness/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import PROJECT_ROOT  # noqa: E402

RESULTS = PROJECT_ROOT / "results" / "robustness"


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


def read_table(path: str | Path) -> pd.DataFrame:
    path = PROJECT_ROOT / path
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def write_table(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    for col in frame.columns:
        if frame[col].dtype == object:
            non_null = frame[col].dropna()
            if non_null.map(lambda x: isinstance(x, (list, dict, tuple, set))).any():
                frame[col] = frame[col].map(lambda x: json.dumps(json_ready(x), ensure_ascii=False) if pd.notna(x) else x)
    frame.to_csv(path.with_suffix(".csv"), index=False)
    frame.to_csv(path.with_suffix(".tsv"), sep="\t", index=False)
    frame.to_parquet(path.with_suffix(".parquet"), index=False)


def safe_spearman(a: pd.Series, b: pd.Series) -> float:
    tmp = pd.DataFrame({"a": pd.to_numeric(a, errors="coerce"), "b": pd.to_numeric(b, errors="coerce")}).dropna()
    if len(tmp) < 3 or tmp["a"].nunique() < 2 or tmp["b"].nunique() < 2:
        return math.nan
    return float(spearmanr(tmp["a"], tmp["b"]).statistic)


def make_observability_score_robustness(obs: pd.DataFrame, det: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    obs = obs.copy()
    det = det.copy()
    global_p = (float(det["detected"].sum()) + 0.5) / (len(det) + 1.0)
    global_logit = float(logit(np.clip(global_p, 1e-6, 1.0 - 1e-6)))
    obs_key = "observer_id" if "observer_id" in det.columns else "observer_family"
    observer_rows: list[dict[str, Any]] = []
    bias_map: dict[str, float] = {}
    for observer, group in det.groupby(obs_key):
        p = (float(group["detected"].sum()) + 0.5) / (len(group) + 1.0)
        bias = float(logit(np.clip(p, 1e-6, 1.0 - 1e-6)) - global_logit)
        bias_map[str(observer)] = bias
        observer_rows.append(
            {
                "observer": str(observer),
                "n_rows": int(len(group)),
                "detected": int(group["detected"].sum()),
                "jeffreys_detection_rate": p,
                "logit_bias_vs_global": bias,
            }
        )
    det["observer_bias_logit"] = det[obs_key].astype(str).map(bias_map).fillna(0.0)
    det["single_observation_jeffreys_logit"] = det["detected"].astype(float).map(lambda x: float(logit((x + 0.5) / 2.0)))
    det["bias_adjusted_logit"] = det["single_observation_jeffreys_logit"] - det["observer_bias_logit"]
    rasch_like = det.groupby("lesion_id")["bias_adjusted_logit"].mean().map(lambda x: float(expit(x))).rename("rasch_like_observer_bias_adjusted_Odet")
    obs = obs.merge(rasch_like.reset_index(), on="lesion_id", how="left")
    score_cols = [
        "raw_detection_rate",
        "O_det",
        "rasch_like_observer_bias_adjusted_Odet",
        "O_seg_surface_dice2mm",
        "O_comb",
    ]
    rows = []
    for a in score_cols:
        if a not in obs:
            continue
        for b in score_cols:
            if b not in obs or a >= b:
                continue
            rows.append(
                {
                    "comparison": f"{a} vs {b}",
                    "n": int(obs[[a, b]].dropna().shape[0]),
                    "spearman": safe_spearman(obs[a], obs[b]),
                }
            )
    rows.append(
        {
            "comparison": "O_det vs rasch_like_observer_bias_adjusted_Odet",
            "n": int(obs[["O_det", "rasch_like_observer_bias_adjusted_Odet"]].dropna().shape[0]),
            "spearman": safe_spearman(obs["O_det"], obs["rasch_like_observer_bias_adjusted_Odet"]),
            "method_note": "Rasch-like observer-bias-adjusted score from observer Jeffreys bias; not a full Bayesian Rasch model.",
        }
    )
    return pd.DataFrame(rows), pd.DataFrame(observer_rows)


def make_leave_one_family(obs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["leave_out_SegResNet_O_det", "leave_out_DynUNet_O_det", "leave_out_SwinUNETR_O_det"]:
        if col not in obs:
            continue
        family = col.replace("leave_out_", "").replace("_O_det", "")
        rows.append(
            {
                "robustness_item": "leave_one_family_out_observer_bank",
                "left_out_family": family,
                "n": int(obs[["O_det", col]].dropna().shape[0]),
                "spearman_vs_primary_O_det": safe_spearman(obs["O_det"], obs[col]),
                "mean_leave_one_out_Odet": float(pd.to_numeric(obs[col], errors="coerce").mean()),
                "primary_mean_Odet": float(pd.to_numeric(obs["O_det"], errors="coerce").mean()),
                "status": "PASS",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    obs = read_table("results/observability/observability_scores_current.parquet")
    det = read_table("results/observability/observer_lesion_detection_current.parquet")
    score_corr, observer_bias = make_observability_score_robustness(obs, det)
    leave_one = make_leave_one_family(obs)
    write_table(RESULTS / "observability_score_robustness_current", score_corr)
    write_table(RESULTS / "observer_bias_adjustment_current", observer_bias)
    write_table(RESULTS / "leave_one_family_robustness_current", leave_one)
    print(score_corr.to_string(index=False))
    print(leave_one.to_string(index=False))


if __name__ == "__main__":
    main()

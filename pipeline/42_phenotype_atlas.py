#!/usr/bin/env python3
"""Low-observability phenotype map (UMAP embedding, consensus clustering) and exploratory clinical/pathological associations.
"""

from __future__ import annotations

import sys
import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hdbscan
import numpy as np
import pandas as pd
import umap
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
RESULTS = PROJECT_ROOT / "results" / "phenotypes"
ROOT_RESULTS = PROJECT_ROOT / "results"
REPORTS = PROJECT_ROOT / "reports" / "qc"

ID_OR_PATH_PATTERNS = [
    r"_id$",
    r"^id$",
    r"path$",
    r"uid$",
    r"series_description",
    r"source_image_zooms",
    r"ct_series_uid",
    r"feature_extraction_status",
]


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


def write_table(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path.with_suffix(".csv"), index=False)
    frame.to_csv(path.with_suffix(".tsv"), sep="\t", index=False)
    frame.to_parquet(path.with_suffix(".parquet"), index=False)


def write_root_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def write_root_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def parse_numeric(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text:
        return math.nan
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else math.nan


def parse_mct_case_id(lesion_id: Any) -> str:
    parts = str(lesion_id).split(":")
    return parts[1] if len(parts) >= 3 else str(lesion_id)


def is_id_or_path(col: str) -> bool:
    return any(re.search(pattern, col) for pattern in ID_OR_PATH_PATTERNS)


def select_atlas_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    candidate = frame.copy()
    numeric_cols: list[str] = []
    cat_cols: list[str] = []
    for col in candidate.columns:
        if col.startswith("target_") or is_id_or_path(col):
            continue
        if pd.api.types.is_bool_dtype(candidate[col]):
            candidate[col] = candidate[col].astype(int)
            numeric_cols.append(col)
        elif pd.api.types.is_numeric_dtype(candidate[col]):
            numeric_cols.append(col)
        elif candidate[col].dtype == object and candidate[col].nunique(dropna=True) <= 16:
            cat_cols.append(col)
    # Keep lesion/context/acquisition/tumor-burden features only.
    keep_numeric = [
        col
        for col in numeric_cols
        if col.startswith(("lesion_", "shell", "glcm", "glrlm", "scan_", "distance_", "subcapsular", "vessel_adjacent", "acq_"))
    ]
    keep_cat = [col for col in cat_cols if col in {"lesion_liver_half_x", "lesion_liver_level_z", "acq_kernel_group", "acq_manufacturer"}]
    design = candidate[keep_numeric + keep_cat].copy()
    for col in keep_numeric:
        design[col] = pd.to_numeric(design[col], errors="coerce")
        median = float(design[col].median()) if design[col].notna().any() else 0.0
        design[col] = design[col].fillna(median)
    if keep_cat:
        design = pd.get_dummies(design, columns=keep_cat, dummy_na=True, dtype=float)
    return design, keep_numeric, keep_cat


def choose_kmeans_labels(x: np.ndarray, seed: int) -> tuple[np.ndarray, int, float]:
    best_labels: np.ndarray | None = None
    best_k = 3
    best_score = -np.inf
    min_cluster_size = max(5, int(math.ceil(0.05 * x.shape[0])))
    upper = min(6, max(3, x.shape[0] - 1))
    for k in range(3, upper + 1):
        labels = KMeans(n_clusters=k, random_state=seed, n_init=50).fit_predict(x)
        counts = np.bincount(labels, minlength=k)
        if int(counts.min()) < min_cluster_size:
            continue
        try:
            score = float(silhouette_score(x, labels))
        except Exception:
            score = -np.inf
        if score > best_score:
            best_score = score
            best_labels = labels
            best_k = k
    if best_labels is None:
        for k in range(3, upper + 1):
            labels = KMeans(n_clusters=k, random_state=seed, n_init=50).fit_predict(x)
            try:
                score = float(silhouette_score(x, labels))
            except Exception:
                score = -np.inf
            if score > best_score:
                best_score = score
                best_labels = labels
                best_k = k
    assert best_labels is not None
    return best_labels.astype(int), best_k, best_score


def cluster_low_observability(low: pd.DataFrame, design: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    x = StandardScaler().fit_transform(design)
    n_neighbors = max(5, min(15, len(low) - 1))
    embedding = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1, n_components=2, random_state=seed).fit_transform(x)
    min_cluster_size = max(8, int(round(len(low) * 0.08)))
    hdb = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=max(4, min_cluster_size // 2))
    hdb_labels = hdb.fit_predict(embedding)
    non_noise = sorted([lab for lab in set(hdb_labels) if lab >= 0])
    noise_fraction = float(np.mean(hdb_labels < 0))
    if 3 <= len(non_noise) <= 6 and noise_fraction <= 0.35:
        labels = hdb_labels.astype(int)
        method = "UMAP_HDBSCAN"
        score = math.nan
    else:
        labels, k, score = choose_kmeans_labels(x, seed)
        method = "consensus_kmeans_fallback"
        non_noise = list(range(k))
        noise_fraction = 0.0
    metadata = {
        "cluster_method": method,
        "umap_n_neighbors": n_neighbors,
        "hdbscan_min_cluster_size": min_cluster_size,
        "hdbscan_non_noise_clusters": len([lab for lab in set(hdb_labels) if lab >= 0]),
        "hdbscan_noise_fraction": noise_fraction,
        "fallback_silhouette": score,
    }
    return labels, embedding, metadata


def stability_ari(design: pd.DataFrame, labels: np.ndarray, method: str, seed: int, n_boot: int) -> dict[str, float]:
    if n_boot <= 0 or len(labels) < 10:
        return {"bootstrap_n": 0, "ari_mean": math.nan, "ari_median": math.nan, "ari_min": math.nan}
    rng = np.random.default_rng(seed)
    x_all = StandardScaler().fit_transform(design)
    base = np.asarray(labels)
    values: list[float] = []
    for i in range(n_boot):
        size = max(8, int(round(0.8 * len(base))))
        idx = np.sort(rng.choice(np.arange(len(base)), size=size, replace=False))
        x = x_all[idx]
        if method == "UMAP_HDBSCAN":
            emb = umap.UMAP(n_neighbors=max(5, min(15, size - 1)), min_dist=0.1, n_components=2, random_state=seed + i + 1).fit_transform(x)
            pred = hdbscan.HDBSCAN(min_cluster_size=max(5, int(round(size * 0.08))), min_samples=4).fit_predict(emb)
        else:
            k = len([lab for lab in sorted(set(base)) if lab >= 0])
            pred = KMeans(n_clusters=max(2, k), random_state=seed + i + 1, n_init=25).fit_predict(x)
        if len(set(pred)) > 1 and len(set(base[idx])) > 1:
            values.append(float(adjusted_rand_score(base[idx], pred)))
    if not values:
        return {"bootstrap_n": 0, "ari_mean": math.nan, "ari_median": math.nan, "ari_min": math.nan}
    arr = np.asarray(values, dtype=float)
    return {"bootstrap_n": len(values), "ari_mean": float(arr.mean()), "ari_median": float(np.median(arr)), "ari_min": float(arr.min())}


def phenotype_label(cluster: pd.DataFrame, cohort: pd.DataFrame) -> tuple[str, str]:
    tags: list[tuple[str, float]] = []
    def z_delta(col: str, direction: int = 1) -> float:
        vals = pd.to_numeric(cohort[col], errors="coerce")
        sd = float(vals.std())
        if not np.isfinite(sd) or sd <= 1e-9:
            return 0.0
        return direction * float((pd.to_numeric(cluster[col], errors="coerce").mean() - vals.mean()) / sd)

    checks = [
        ("tiny", "lesion_long_axis_bbox_mm", -1),
        ("low_cnr", "lesion_cnr_proxy", -1),
        ("low_contrast", "lesion_abs_contrast_to_shell", -1),
        ("subcapsular", "distance_to_liver_capsule_mm", -1),
        ("vessel_adjacent", "distance_to_vessel_mm", -1),
        ("high_burden", "scan_lesion_count", 1),
        ("noisy_liver", "scan_liver_noise_sd", 1),
        ("irregular_texture", "glcm_entropy", 1),
    ]
    for tag, col, direction in checks:
        if col in cluster and col in cohort:
            tags.append((tag, z_delta(col, direction)))
    tags = [(t, s) for t, s in tags if np.isfinite(s) and s > 0.35]
    tags.sort(key=lambda item: item[1], reverse=True)
    selected = [t for t, _ in tags[:2]]
    if not selected:
        selected = ["mixed_low_observability"]
    return "__".join(selected), ";".join(f"{t}:{s:.2f}" for t, s in tags[:5])


def make_phenotype_clusters(features: pd.DataFrame, seed: int, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    frame = features.copy()
    frame["O_det"] = pd.to_numeric(frame["target_O_det"], errors="coerce")
    cutoff = float(frame["O_det"].quantile(0.20))
    frame["low_observability_bottom20_stage9"] = frame["O_det"] <= cutoff
    low = frame[frame["low_observability_bottom20_stage9"]].copy().reset_index(drop=True)
    design, numeric_cols, cat_cols = select_atlas_features(low)
    labels, embedding, meta = cluster_low_observability(low, design, seed)
    stability = stability_ari(design, labels, meta["cluster_method"], seed, n_boot)
    low["phenotype_cluster"] = labels
    low["umap_1"] = embedding[:, 0]
    low["umap_2"] = embedding[:, 1]
    label_map: dict[int, tuple[str, str]] = {}
    for lab in sorted(set(labels)):
        cluster = low[low["phenotype_cluster"] == lab]
        label_map[int(lab)] = phenotype_label(cluster, low) if lab >= 0 else ("noise_unassigned", "hdbscan_noise")
    low["phenotype_label"] = low["phenotype_cluster"].map(lambda x: label_map[int(x)][0])
    low["phenotype_label_rule"] = low["phenotype_cluster"].map(lambda x: label_map[int(x)][1])
    cols = [
        "lesion_id",
        "patient_id",
        "scan_id",
        "O_det",
        "low_observability_bottom20_stage9",
        "phenotype_cluster",
        "phenotype_label",
        "phenotype_label_rule",
        "umap_1",
        "umap_2",
        "lesion_volume_mm3",
        "lesion_long_axis_bbox_mm",
        "lesion_cnr_proxy",
        "lesion_abs_contrast_to_shell",
        "distance_to_liver_capsule_mm",
        "subcapsular_lt5mm",
        "distance_to_vessel_mm",
        "vessel_adjacent_lt3mm",
        "scan_lesion_count",
        "scan_total_tumor_volume_mm3",
    ]
    out = low[[c for c in cols if c in low.columns]].copy()
    summary_rows: list[dict[str, Any]] = []
    for lab, group in low.groupby("phenotype_cluster"):
        summary_rows.append(
            {
                "phenotype_cluster": int(lab),
                "phenotype_label": label_map[int(lab)][0],
                "n_lesions": int(len(group)),
                "n_patients": int(group["patient_id"].nunique()),
                "mean_O_det": float(group["O_det"].mean()),
                "median_long_axis_mm": float(pd.to_numeric(group["lesion_long_axis_bbox_mm"], errors="coerce").median()),
                "median_cnr_proxy": float(pd.to_numeric(group["lesion_cnr_proxy"], errors="coerce").median()),
                "subcapsular_fraction": float(group["subcapsular_lt5mm"].astype(bool).mean()) if "subcapsular_lt5mm" in group else math.nan,
                "vessel_adjacent_fraction": float(group["vessel_adjacent_lt3mm"].astype(bool).mean()) if "vessel_adjacent_lt3mm" in group else math.nan,
            }
        )
    summary = pd.DataFrame(summary_rows)
    meta = {**meta, **stability, "low_observability_cutoff_O_det": cutoff, "low_lesions": int(len(low)), "atlas_numeric_features": len(numeric_cols), "atlas_categorical_features": len(cat_cols)}
    return out, summary, meta


def bh_fdr(p_values: pd.Series) -> pd.Series:
    p = pd.to_numeric(p_values, errors="coerce")
    out = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna().sort_values()
    m = len(valid)
    if m == 0:
        return out
    adjusted = []
    prev = 1.0
    for rank, (idx, value) in enumerate(valid.iloc[::-1].items(), start=1):
        true_rank = m - rank + 1
        adj = min(prev, float(value) * m / true_rank)
        adjusted.append((idx, adj))
        prev = adj
    for idx, value in adjusted:
        out.loc[idx] = min(value, 1.0)
    return out


def binary_assoc_rows(frame: pd.DataFrame, feature_cols: list[str], outcome_col: str, metric_col: str, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for col in feature_cols:
        if col not in frame:
            continue
        tmp = frame[[col, outcome_col, metric_col]].dropna().copy()
        tmp[col] = tmp[col].astype(str).str.strip()
        tmp = tmp[tmp[col].isin(["Y", "N", "Yes", "No", "True", "False", "1", "0"])]
        if tmp.empty:
            continue
        tmp["feature_positive"] = tmp[col].isin(["Y", "Yes", "True", "1"])
        pos = tmp[tmp["feature_positive"]]
        neg = tmp[~tmp["feature_positive"]]
        if len(pos) < 3 or len(neg) < 3:
            p_mw = math.nan
        else:
            try:
                p_mw = float(mannwhitneyu(pos[metric_col], neg[metric_col], alternative="two-sided").pvalue)
            except Exception:
                p_mw = math.nan
        tab = pd.crosstab(tmp["feature_positive"], tmp[outcome_col].astype(bool))
        p_fisher = math.nan
        if tab.shape == (2, 2):
            try:
                p_fisher = float(fisher_exact(tab.to_numpy())[1])
            except Exception:
                p_fisher = math.nan
        rows.append(
            {
                "analysis": prefix,
                "feature": col,
                "n": int(len(tmp)),
                "n_positive": int(len(pos)),
                "n_negative": int(len(neg)),
                "low_observability_fraction_positive": float(pos[outcome_col].astype(bool).mean()) if len(pos) else math.nan,
                "low_observability_fraction_negative": float(neg[outcome_col].astype(bool).mean()) if len(neg) else math.nan,
                "mean_metric_positive": float(pd.to_numeric(pos[metric_col], errors="coerce").mean()) if len(pos) else math.nan,
                "mean_metric_negative": float(pd.to_numeric(neg[metric_col], errors="coerce").mean()) if len(neg) else math.nan,
                "mean_metric_diff_positive_minus_negative": float(pd.to_numeric(pos[metric_col], errors="coerce").mean() - pd.to_numeric(neg[metric_col], errors="coerce").mean()) if len(pos) and len(neg) else math.nan,
                "fisher_p": p_fisher,
                "mannwhitney_p": p_mw,
                "scope_note": "exploratory_association_not_mechanistic_proof",
            }
        )
    return rows


def clinical_binary_columns(frame: pd.DataFrame) -> list[str]:
    cols: list[str] = []
    for col in frame.columns:
        if col in {"patient_id", "dicom_patient_id", "source_batch", "de_identify_scout_name", "relevant_notes"}:
            continue
        vals = frame[col].dropna().astype(str).str.strip()
        if vals.empty:
            continue
        if vals.nunique() == 2 and vals.isin(["Y", "N", "Yes", "No", "0", "1", "Dead", "Alive", "M", "F"]).mean() > 0.8:
            cols.append(col)
    return cols


def clinical_numeric_columns(frame: pd.DataFrame) -> list[str]:
    preferred = [
        "age",
        "body_mass_index",
        "clinrisk_score",
        "carcinoembryonic_antigen",
        "max_tumor_size",
        "total_response_percent",
        "necrosis_percent",
        "fibrosis_percent",
        "mucin_percent",
        "overall_survival_months",
        "months_to_dfs_progression",
        "months_to_liver_dfs_progression",
    ]
    return [col for col in preferred if col in frame.columns]


def continuous_assoc(frame: pd.DataFrame, metric_cols: list[str], clinical_cols: list[str], analysis: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in metric_cols:
        for clinical in clinical_cols:
            tmp = frame[[metric, clinical]].copy()
            tmp[metric] = pd.to_numeric(tmp[metric], errors="coerce")
            tmp[clinical] = tmp[clinical].map(parse_numeric)
            tmp = tmp.dropna()
            if len(tmp) < 10 or tmp[clinical].nunique() < 3:
                rho = math.nan
                p = math.nan
            else:
                res = spearmanr(tmp[metric], tmp[clinical], nan_policy="omit")
                rho = float(res.statistic)
                p = float(res.pvalue)
            rows.append(
                {
                    "analysis": analysis,
                    "association_type": "spearman_continuous",
                    "observability_metric": metric,
                    "clinical_variable": clinical,
                    "n": int(len(tmp)),
                    "effect": rho,
                    "p_value": p,
                    "scope_note": "exploratory_patient_level_association_not_mechanistic_proof",
                }
            )
    return rows


def binary_clinical_assoc(frame: pd.DataFrame, metric_cols: list[str], clinical_cols: list[str], analysis: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in metric_cols:
        for clinical in clinical_cols:
            tmp = frame[[metric, clinical]].copy()
            tmp[metric] = pd.to_numeric(tmp[metric], errors="coerce")
            tmp[clinical] = tmp[clinical].astype(str).str.strip()
            tmp = tmp.dropna()
            levels = [x for x in tmp[clinical].dropna().unique().tolist() if x not in {"", "nan", "None"}]
            if len(levels) != 2:
                continue
            a = tmp[tmp[clinical] == levels[0]][metric].dropna()
            b = tmp[tmp[clinical] == levels[1]][metric].dropna()
            if len(a) < 5 or len(b) < 5:
                p = math.nan
            else:
                try:
                    p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
                except Exception:
                    p = math.nan
            rows.append(
                {
                    "analysis": analysis,
                    "association_type": "mannwhitney_binary",
                    "observability_metric": metric,
                    "clinical_variable": clinical,
                    "n": int(len(a) + len(b)),
                    "level_a": str(levels[0]),
                    "level_b": str(levels[1]),
                    "n_a": int(len(a)),
                    "n_b": int(len(b)),
                    "mean_metric_a": float(a.mean()) if len(a) else math.nan,
                    "mean_metric_b": float(b.mean()) if len(b) else math.nan,
                    "effect": float(a.mean() - b.mean()) if len(a) and len(b) else math.nan,
                    "p_value": p,
                    "scope_note": "exploratory_patient_level_association_not_mechanistic_proof",
                }
            )
    return rows


def make_tcia_pathology(features: pd.DataFrame, clinical: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    f = features.copy()
    f["O_det"] = pd.to_numeric(f["target_O_det"], errors="coerce")
    f["lesion_volume_mm3"] = pd.to_numeric(f["lesion_volume_mm3"], errors="coerce")
    patient = f.groupby("patient_id").agg(
        lesion_count=("lesion_id", "count"),
        total_tumor_volume_mm3=("lesion_volume_mm3", "sum"),
        largest_lesion_volume_mm3=("lesion_volume_mm3", "max"),
        min_O_det=("O_det", "min"),
        median_O_det=("O_det", "median"),
        mean_O_det=("O_det", "mean"),
    ).reset_index()
    weighted = []
    dominant_rows = []
    for pid, group in f.groupby("patient_id"):
        vol = pd.to_numeric(group["lesion_volume_mm3"], errors="coerce").fillna(0.0)
        obs = pd.to_numeric(group["O_det"], errors="coerce")
        total = float(vol.sum())
        weighted_mean = float(np.average(obs.fillna(obs.mean()), weights=np.maximum(vol, 1e-6))) if total > 0 and obs.notna().any() else math.nan
        largest_idx = vol.idxmax()
        dominant_fraction = float(vol.loc[largest_idx] / total) if total > 0 else math.nan
        row = group.loc[largest_idx].to_dict()
        row["dominant_fraction"] = dominant_fraction
        row["solitary_or_dominant_ge70"] = bool(len(group) == 1 or dominant_fraction >= 0.70)
        dominant_rows.append(row)
        weighted.append({"patient_id": pid, "volume_weighted_mean_O_det": weighted_mean, "dominant_fraction": dominant_fraction})
    patient = patient.merge(pd.DataFrame(weighted), on="patient_id", how="left")
    patient["solitary_or_dominant_ge70"] = (patient["lesion_count"] == 1) | (patient["dominant_fraction"] >= 0.70)
    clinical = clinical.copy()
    merged_patient = patient.merge(clinical, on="patient_id", how="left")
    dominant = pd.DataFrame(dominant_rows)
    dominant = dominant[dominant["solitary_or_dominant_ge70"]].copy()
    dominant = dominant.merge(clinical, on="patient_id", how="left", suffixes=("", "_clinical"))
    numeric_cols = clinical_numeric_columns(clinical)
    binary_cols = clinical_binary_columns(clinical)
    rows: list[dict[str, Any]] = []
    rows.extend(continuous_assoc(merged_patient, ["min_O_det", "median_O_det", "volume_weighted_mean_O_det"], numeric_cols, "TCIA_patient_aggregate_secondary"))
    rows.extend(binary_clinical_assoc(merged_patient, ["min_O_det", "median_O_det", "volume_weighted_mean_O_det"], binary_cols, "TCIA_patient_aggregate_secondary"))
    rows.extend(continuous_assoc(dominant, ["O_det"], numeric_cols, "TCIA_solitary_or_dominant_lesion_primary_exploratory"))
    rows.extend(binary_clinical_assoc(dominant, ["O_det"], binary_cols, "TCIA_solitary_or_dominant_lesion_primary_exploratory"))
    out = pd.DataFrame(rows)
    if not out.empty and "p_value" in out:
        out["bh_fdr_p_value"] = bh_fdr(out["p_value"])
    meta = {
        "tcia_patients": int(patient["patient_id"].nunique()),
        "clinical_rows": int(len(clinical)),
        "patients_with_clinical_match": int(merged_patient["source_batch"].notna().sum()) if "source_batch" in merged_patient else int(merged_patient["age"].notna().sum()) if "age" in merged_patient else 0,
        "solitary_or_dominant_patients": int(patient["solitary_or_dominant_ge70"].sum()),
        "dominant_analysis_rows": int(len(dominant)),
        "numeric_clinical_variables": numeric_cols,
        "binary_clinical_variables": binary_cols,
        "pathology_scope": "Primary exploratory lesion-clinical associations restricted to solitary or dominant-lesion patients; patient aggregate associations are secondary.",
    }
    return out, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="results/features/features_lesion_current.parquet")
    parser.add_argument("--tcia-clinical", default="data_raw/IDC_clinical_tables/relevant/colorectal_liver_metastases_clinical.parquet")
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260613)
    parser.add_argument("--tag", default=datetime.now().strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--write-current", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    features = pd.read_parquet(PROJECT_ROOT / args.features).fillna(np.nan)
    clinical_path = PROJECT_ROOT / args.tcia_clinical
    clinical = pd.read_parquet(clinical_path) if clinical_path.suffix == ".parquet" else pd.read_csv(clinical_path)

    clusters, cluster_summary, cluster_meta = make_phenotype_clusters(features, args.seed, args.bootstrap)
    tcia_pathology, tcia_meta = make_tcia_pathology(features, clinical)

    prefix = f"stage9_phenotype_{args.tag}"
    write_table(RESULTS / f"{prefix}_phenotype_clusters", clusters)
    write_table(RESULTS / f"{prefix}_phenotype_cluster_summary", cluster_summary)
    write_table(RESULTS / f"{prefix}_tcia_exploratory_pathology", tcia_pathology)

    if args.write_current:
        write_table(RESULTS / "phenotype_clusters_current", clusters)
        write_table(RESULTS / "phenotype_cluster_summary_current", cluster_summary)
        write_table(RESULTS / "tcia_exploratory_pathology_current", tcia_pathology)
        write_root_parquet(ROOT_RESULTS / "phenotype_clusters.parquet", clusters)
        write_root_csv(ROOT_RESULTS / "tcia_exploratory_pathology.csv", tcia_pathology)

    checks = {
        "features_nonempty": len(features) > 0,
        "low_observability_clusters_nonempty": len(clusters) > 0,
        "cluster_count_between_3_and_6_or_noise_recorded": 3 <= len([c for c in clusters["phenotype_cluster"].unique() if int(c) >= 0]) <= 6,
        "cluster_stability_computed": int(cluster_meta.get("bootstrap_n", 0)) > 0,
        "tcia_pathology_nonempty": len(tcia_pathology) > 0,
        "dominant_subset_nonempty": int(tcia_meta.get("dominant_analysis_rows", 0)) > 0,
        "proposal_aliases_written": all(
            (ROOT_RESULTS / name).exists()
            for name in ["phenotype_clusters.parquet", "tcia_exploratory_pathology.csv"]
        )
        if args.write_current
        else True,
    }
    warnings = [
        "TCIA pathology/clinical variables are patient-level; primary lesion-pathology exploratory associations are restricted to solitary or dominant-lesion patients and are not mechanistic proof.",
        "MCT tumor metadata is joined at case/patient level to CRLM lesion aggregates; it is not treated as lesion-specific ground truth.",
    ]
    status = "PASS_WITH_WARNINGS" if all(checks.values()) else "FAILED"
    summary = {
        "created_at": utc_now(),
        "stage": "Stage 9",
        "stage_name": "low-observability phenotype atlas and exploratory biology link",
        "tag": args.tag,
        "status": status,
        "checks": checks,
        "cluster_meta": cluster_meta,
        "tcia_meta": tcia_meta,
        "outputs": {
            "phenotype_clusters": rel(ROOT_RESULTS / "phenotype_clusters.parquet") if args.write_current else rel(RESULTS / f"{prefix}_phenotype_clusters.parquet"),
            "phenotype_cluster_summary": rel(RESULTS / "phenotype_cluster_summary_current.parquet") if args.write_current else rel(RESULTS / f"{prefix}_phenotype_cluster_summary.parquet"),
            "tcia_exploratory_pathology": rel(ROOT_RESULTS / "tcia_exploratory_pathology.csv") if args.write_current else rel(RESULTS / f"{prefix}_tcia_exploratory_pathology.csv"),
        },
        "warnings": warnings,
    }
    qc_path = REPORTS / f"stage9_phenotype_{args.tag}.json"
    qc_path.write_text(json.dumps(json_ready(summary), indent=2, ensure_ascii=False) + "\n")
    if args.write_current:
        (REPORTS / "stage9_phenotype_current.json").write_text(json.dumps(json_ready(summary), indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(json_ready(summary), indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Detection-performance evaluation shared by the development, nested, external and multiphase analyses.

Per scan and per system: GT components (26-conn) on the observer grid; prediction = prob >= t (or a given binary);
components < min_mm3 removed; matching rule hungarian (primary) or any_overlap.
Outputs per-lesion detection and per-scan accounting (strict FP = unassigned components; disjoint FP = components
touching no dilated GT; merge/split events).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from labels import gt_components, match_prediction_to_gt, overlap_matrix, physical_structure, remove_small_components
from stats import ClusterBootstrap, ci, froc_cpm

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]


def eval_scan(gt: np.ndarray, spacing_zyx, preds: dict[str, np.ndarray], thresholds: list[float] | None,
              rules=("hungarian", "any_overlap"), dilation_mm=2.0, min_mm3=10.0) -> tuple[list[dict], list[dict]]:
    """preds: system -> probability map (float) if thresholds given, else binary map. Returns (lesion_rows, scan_rows)."""
    gl, ng = gt_components(gt)
    structure = physical_structure(spacing_zyx, dilation_mm)
    vox = float(np.prod(spacing_zyx))
    min_vox = max(1, int(np.ceil(min_mm3 / vox))) if min_mm3 > 0 else 1
    lrows, srows = [], []
    for sysname, arr in preds.items():
        ts = thresholds if thresholds is not None else [None]
        for t in ts:
            b = (arr >= t) if t is not None else (arr > 0)
            pl, npred, pc = remove_small_components(b, min_vox)
            ov, raw = overlap_matrix(gl, ng, pl, npred, structure)
            for rule in rules:
                res, acc = match_prediction_to_gt(gl, ng, pl, npred, pc, structure, spacing_zyx, rule=rule,
                                                  compute_seg=False, overlap=ov, raw=raw)
                srows.append({"system": sysname, "threshold": str(t) if t is not None else "binary", "rule": rule,
                              "n_tp": int(sum(res[g]["detected"] for g in res)), **acc})
                for g in range(1, ng + 1):
                    lrows.append({"system": sysname, "threshold": str(t) if t is not None else "binary", "rule": rule,
                                  "gt_index": g, "gt_voxels": int((gl == g).sum()), "detected": int(res[g]["detected"])})
    return lrows, srows


def summarize(scan_df: pd.DataFrame, lesion_df: pd.DataFrame, patient_of_scan: dict[str, str], cb: ClusterBootstrap | None,
              patients_order: list[str]) -> dict[str, Any]:
    """Operating-point metrics for one system/threshold/rule. scan_df/lesion_df are already filtered.
    cb resamples PATIENTS (indices into patients_order)."""
    sd = scan_df.copy(); sd["patient_id"] = sd["scan_id"].map(patient_of_scan)
    ld = lesion_df.copy(); ld["patient_id"] = ld["scan_id"].map(patient_of_scan)
    per_pat = sd.groupby("patient_id").agg(n_gt=("n_gt", "sum"), n_tp=("n_tp", "sum"), n_pred=("n_pred", "sum"),
                                           fp_strict=("n_unmatched_pred", "sum"), fp_disjoint=("n_pred_touching_no_gt", "sum"),
                                           n_scan=("scan_id", "nunique"), merges=("n_merge_pred", "sum"), splits=("n_split_gt", "sum"))
    lp = ld.groupby("patient_id")["detected"].agg(["sum", "count"])
    per_pat = per_pat.join(lp, how="left")
    per_pat = per_pat.reindex(patients_order)

    def metrics(pp: pd.DataFrame) -> dict[str, float]:
        tp, gtn, npred = pp["n_tp"].sum(), pp["n_gt"].sum(), pp["n_pred"].sum()
        fps, fpd, ns = pp["fp_strict"].sum(), pp["fp_disjoint"].sum(), pp["n_scan"].sum()
        has_gt = pp["n_gt"] > 0
        return {"lesion_recall": tp / gtn if gtn else np.nan, "n_fn": float(gtn - tp),
                "precision_strict": tp / (tp + fps) if (tp + fps) else np.nan,
                "precision_component_touching": (npred - fpd) / npred if npred else np.nan,
                "fp_per_exam_strict": fps / ns if ns else np.nan, "fp_per_exam_disjoint": fpd / ns if ns else np.nan,
                "patient_sens_ge1": float((pp.loc[has_gt, "sum"] >= 1).mean()) if has_gt.any() else np.nan,
                "patient_sens_all": float((pp.loc[has_gt, "sum"] == pp.loc[has_gt, "count"]).mean()) if has_gt.any() else np.nan,
                "frac_patients_ge1_fp_strict": float((pp["fp_strict"] > 0).mean()),
                "merge_events": float(pp["merges"].sum()), "split_events": float(pp["splits"].sum())}
    point = metrics(per_pat)
    out = {k: {"estimate": v} for k, v in point.items()}
    out["n_lesions"] = int(per_pat["n_gt"].sum()); out["n_patients"] = int(len(per_pat)); out["n_exams"] = int(per_pat["n_scan"].sum())
    if cb is not None:
        arr = per_pat.reset_index(drop=True)
        boots = {k: [] for k in point}
        for b in range(cb.B):
            m = metrics(arr.iloc[cb.draws[b]])
            for k in point:
                boots[k].append(m[k])
        for k in point:
            lo, hi, nb = ci(np.asarray(boots[k], float))
            out[k].update({"ci_low": lo, "ci_high": hi, "n_boot_valid": nb})
    return out


def froc_table(scan_df: pd.DataFrame, patient_of_scan: dict[str, str], patients_order: list[str], cb: ClusterBootstrap | None,
               fp_col: str = "n_unmatched_pred") -> tuple[pd.DataFrame, dict[str, Any]]:
    """scan_df rows for ONE system & rule over all thresholds. Returns curve and CPM (+ bootstrap CI)."""
    sd = scan_df.copy(); sd["patient_id"] = sd["scan_id"].map(patient_of_scan)
    piv_tp = sd.pivot_table(index="patient_id", columns="threshold", values="n_tp", aggfunc="sum").reindex(patients_order)
    piv_fp = sd.pivot_table(index="patient_id", columns="threshold", values=fp_col, aggfunc="sum").reindex(patients_order)
    gt = sd[sd["threshold"] == sd["threshold"].iloc[0]].groupby("patient_id")["n_gt"].sum().reindex(patients_order)
    ns = sd[sd["threshold"] == sd["threshold"].iloc[0]].groupby("patient_id")["scan_id"].nunique().reindex(patients_order)
    ths = list(piv_tp.columns)  # threshold labels are strings; numeric order is irrelevant (froc_cpm sorts by FP)

    def curve(rows: np.ndarray):
        tp = piv_tp.to_numpy()[rows].sum(0); fp = piv_fp.to_numpy()[rows].sum(0)
        return fp / ns.to_numpy()[rows].sum(), tp / gt.to_numpy()[rows].sum()
    allr = np.arange(len(patients_order))
    fpe, rec = curve(allr)
    cur = pd.DataFrame({"threshold": ths, "fp_per_exam": fpe, "recall": rec})
    cpm = froc_cpm(fpe, rec)
    res = {k: {"estimate": v} for k, v in cpm.items()}
    if cb is not None:
        bs = {k: [] for k in cpm}
        for b in range(cb.B):
            f, r = curve(cb.draws[b])
            c = froc_cpm(f, r)
            for k in cpm:
                bs[k].append(c[k])
        for k in cpm:
            lo, hi, nb = ci(np.asarray(bs[k], float))
            res[k].update({"ci_low": lo, "ci_high": hi, "n_boot_valid": nb})
    for k in res:  # a CI of an undefined (not_reached) point estimate is undefined
        res[k]["refit"] = False
        if not np.isfinite(res[k]["estimate"]):
            res[k].update({"ci_low": np.nan, "ci_high": np.nan, "status": "not_reached"})
        elif cb is not None and res[k].get("n_boot_valid", cb.B) < cb.B:
            # CI computed only on the resamples whose curve reaches this FP level (conditional, possibly biased)
            res[k]["status"] = "estimated_partial_bootstrap"
        else:
            res[k]["status"] = "estimated"
    return cur, res

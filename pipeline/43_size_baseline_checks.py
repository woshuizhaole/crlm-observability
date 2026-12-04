#!/usr/bin/env python3
"""Size-only logistic baseline, Barts composition and mask-pathology discordance.

  size     size-only baseline: logistic regression on log10 lesion volume (patient-grouped cohort folds), development OOF
           and transferred to the external cohorts; paired differences with the lesion-feature model (patient-clustered
           bootstrap with the resample streams of 20_lesion_model.py / 36_external_analysis.py; DeLong).
  disc     mask-pathology discordance: lesions outside the largest component in patients whose mask has several lesions
           but pathology reports one, versus the same in patients with several metastases by both.
  ext      composition checks (run within size): Barts without the examination with the most lesions and with patient
           weighting.
Outputs: outputs/additional_analyses/.
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "observability"))
from common import BOOT_B, FAMILIES3, PROJECT, load_step, now_utc, seed_stream, write_json, write_tsv  # noqa: E402
from infer import load_prob  # noqa: E402
from labels import gt_components, overlap_matrix, physical_structure, remove_small_components  # noqa: E402
from stats import ClusterBootstrap, auroc, boot_p_two_sided, ci, delong_two, wkappa  # noqa: E402
import predictor as PR  # noqa: E402

OUT = PROJECT / "outputs/additional_analyses"
QC: dict = {}


def logistic_oof(df: pd.DataFrame, y: np.ndarray, fid: np.ndarray, col: str = "lesion_log10_volume_mm3") -> np.ndarray:
    oof = np.full(len(df), np.nan)
    X = df[[col]].to_numpy(float)
    for k in sorted(np.unique(fid)):
        tr, te = fid != k, fid == k
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def dev_inputs():
    df = PR.load_features()
    obs = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet").set_index("lesion_id").loc[df.lesion_id]
    cl = pd.read_csv(PROJECT / "outputs/lesion_model/lesion_model_oof.tsv", sep="\t")
    assert (cl.lesion_id.to_numpy() == df.lesion_id.to_numpy()).all()
    return df, obs, cl


# ------------------------------------------------------------------ size
def part_size() -> None:
    df, obs, cl = dev_inputs()
    y = obs["low_observability_bottom20"].astype(bool).astype(int).to_numpy()
    fid = PR.group_folds(df)
    lo_ = logistic_oof(df, y, fid)
    QC["logistic_size_auroc_dev"] = auroc(y, lo_)
    pf, ps = cl.full_cls.to_numpy(), cl.size_cls.to_numpy()
    cb = ClusterBootstrap(df["patient_id"].astype(str).to_numpy(), seed_stream("stage6_patient_bootstrap"), B=BOOT_B)
    rows = []
    for nm, p in [("logistic_size", lo_), ("catboost_size", ps), ("lesion_features", pf)]:
        lo, hi, nb = ci(cb.run(lambda i, p=p: auroc(y[i], p[i])))
        rows.append({"cohort": "development (OOF)", "model": nm, "metric": "auroc", "estimate": auroc(y, p), "ci_low": lo, "ci_high": hi, "n_lesions": len(y)})
    vals = cb.run(lambda i: auroc(y[i], pf[i]) - auroc(y[i], lo_[i])); lo, hi, nb = ci(vals)
    rows.append({"cohort": "development (OOF)", "model": "lesion_features_minus_logistic_size", "metric": "auroc", "estimate": auroc(y, pf) - auroc(y, lo_),
                 "ci_low": lo, "ci_high": hi, "boot_p": boot_p_two_sided(vals), "delong_p": delong_two(y, pf, lo_)[2], "n_lesions": len(y)})
    pd.DataFrame({"lesion_id": df.lesion_id, "logistic_size_cls": lo_}).to_csv(OUT / "logistic_size_oof.tsv", sep="\t", index=False)
    # external transfer (as 36_external_analysis.py: development features with TotalSegmentator liver masks; 5 fold models averaged)
    s07 = load_step("36_external_analysis.py")
    v9 = pd.read_csv(PROJECT / "outputs/external/tcia_tsliver_features.tsv", sep="\t", dtype={"patient_id": str})
    v9 = v9[v9.feature_extraction_status == "OK"].reset_index(drop=True)
    ob9 = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet").set_index("lesion_id").loc[v9.lesion_id]
    yc = ob9["low_observability_bottom20"].astype(bool).astype(int).to_numpy()
    fF, cF = PR.feature_sets()["full"]
    tf = [f for f in fF if re.match(s07.TRANSPORT_RX, f)]; tc = [c for c in cF if c in tf]
    fid9 = PR.fold_of(v9.lesion_id)
    ocf = PR.fit_cv(v9, yc, tf, tc, "classification", fold_ids=fid9, importance=False, return_models=True)
    lo9 = logistic_oof(v9, yc, fid9)
    cbt = ClusterBootstrap(v9.patient_id.astype(str).to_numpy(), seed_stream("stage7_transport_tcia"), B=BOOT_B)
    for nm, p in [("logistic_size", lo9)]:
        lo, hi, nb = ci(cbt.run(lambda i, p=p: auroc(yc[i], p[i])))
        rows.append({"cohort": "development (OOF, TotalSegmentator-liver features)", "model": nm, "metric": "auroc", "estimate": auroc(yc, p), "ci_low": lo, "ci_high": hi, "n_lesions": len(yc)})
    vals = cbt.run(lambda i: auroc(yc[i], ocf["oof"][i]) - auroc(yc[i], lo9[i])); lo, hi, nb = ci(vals)
    rows.append({"cohort": "development (OOF, TotalSegmentator-liver features)", "model": "lesion_features_minus_logistic_size", "metric": "auroc",
                 "estimate": auroc(yc, ocf["oof"]) - auroc(yc, lo9), "ci_low": lo, "ci_high": hi, "boot_p": boot_p_two_sided(vals),
                 "delong_p": delong_two(yc, ocf["oof"], lo9)[2], "n_lesions": len(yc)})
    lfull = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(v9[["lesion_log10_volume_mm3"]].to_numpy(float), yc)
    det = pd.read_csv(PROJECT / "outputs/external/ext_observability.tsv", sep="\t", dtype={"patient_id": str})
    feats = pd.read_csv(PROJECT / "outputs/external/ext_features.tsv", sep="\t", dtype={"patient_id": str}); feats = feats[feats.feature_extraction_status == "OK"]
    D = det.merge(feats.drop(columns=[c for c in ["cohort", "patient_id", "scan_id"] if c in feats]), on="lesion_id", how="left")
    for coh in s07.COHORTS:
        Dc = D[D.cohort == coh].reset_index(drop=True)
        Dc = Dc[Dc[tf].notna().any(axis=1).to_numpy()].reset_index(drop=True)
        ye = Dc.low_obs_k_le1.to_numpy()
        Xe = PR.prepare_X(Dc, tf)
        pfe = np.mean([m.predict_proba(Xe)[:, 1] for m in ocf["models"]], axis=0)
        ple = lfull.predict_proba(Dc[["lesion_log10_volume_mm3"]].to_numpy(float))[:, 1]
        cbx = ClusterBootstrap(Dc.patient_id.astype(str).to_numpy(), seed_stream(f"stage7_transport_{coh}"), B=BOOT_B)
        lo, hi, nb = ci(cbx.run(lambda i: auroc(ye[i], ple[i])))
        rows.append({"cohort": coh, "model": "logistic_size", "metric": "auroc", "estimate": auroc(ye, ple), "ci_low": lo, "ci_high": hi, "n_lesions": len(ye)})
        vals = cbx.run(lambda i: auroc(ye[i], pfe[i]) - auroc(ye[i], ple[i])); lo, hi, nb = ci(vals)
        rows.append({"cohort": coh, "model": "lesion_features_minus_logistic_size", "metric": "auroc", "estimate": auroc(ye, pfe) - auroc(ye, ple),
                     "ci_low": lo, "ci_high": hi, "boot_p": boot_p_two_sided(vals), "delong_p": delong_two(ye, pfe, ple)[2], "n_lesions": len(ye)})
        if coh == "BARTS_CRL":
            ext_composition(Dc, ye, pfe, ple, Dc.lesion_id.str.split(":").str[2].to_numpy())
    write_tsv(OUT / "size_baseline_logistic.tsv", rows)
    print("size done")


# ------------------------------------------------------------------ ext composition (Barts)
def ext_composition(Dc, ye, pfe, ple, scans) -> None:
    rows = []
    cnt = pd.Series(scans).value_counts()
    top = cnt.index[0]
    keep = scans != top
    pats = Dc.patient_id.astype(str).to_numpy()
    w = 1.0 / pd.Series(pats).map(pd.Series(pats).value_counts()).to_numpy()
    cbk = ClusterBootstrap(pats[keep], seed_stream("stage11_barts_excl_top"), B=BOOT_B)
    for nm, p in [("lesion_features", pfe), ("logistic_size", ple)]:
        lo, hi, nb = ci(cbk.run(lambda i, p=p[keep]: auroc(ye[keep][i], p[i])))
        rows.append({"analysis": "excluding examination with most lesions", "excluded_scan": top, "excluded_lesions": int(cnt.iloc[0]), "model": nm,
                     "auroc": auroc(ye[keep], p[keep]), "ci_low": lo, "ci_high": hi, "n_lesions": int(keep.sum()), "n_low_obs": int(ye[keep].sum())})
    vals = cbk.run(lambda i: auroc(ye[keep][i], pfe[keep][i]) - auroc(ye[keep][i], ple[keep][i])); lo, hi, nb = ci(vals)
    rows.append({"analysis": "excluding examination with most lesions", "model": "difference", "auroc": auroc(ye[keep], pfe[keep]) - auroc(ye[keep], ple[keep]),
                 "ci_low": lo, "ci_high": hi, "boot_p": boot_p_two_sided(vals)})
    cbw = ClusterBootstrap(pats, seed_stream("stage11_barts_weighted"), B=BOOT_B)
    def wauc(i, p):
        yy, pp, ww = ye[i], p[i], w[i]
        return float(roc_auc_score(yy, pp, sample_weight=ww)) if 0 < yy.sum() < len(yy) else np.nan
    for nm, p in [("lesion_features", pfe), ("logistic_size", ple)]:
        lo, hi, nb = ci(cbw.run(lambda i, p=p: wauc(i, p)))
        rows.append({"analysis": "patient-weighted (weight 1/lesions per patient)", "model": nm, "auroc": wauc(np.arange(len(ye)), p), "ci_low": lo, "ci_high": hi,
                     "n_lesions": len(ye)})
    vals = cbw.run(lambda i: wauc(i, pfe) - wauc(i, ple)); lo, hi, nb = ci(vals)
    rows.append({"analysis": "patient-weighted (weight 1/lesions per patient)", "model": "difference", "auroc": wauc(np.arange(len(ye)), pfe) - wauc(np.arange(len(ye)), ple),
                 "ci_low": lo, "ci_high": hi, "boot_p": boot_p_two_sided(vals)})
    rows.append({"analysis": "lesions per examination", "model": "max / median / n examinations", "auroc": np.nan,
                 "note": f"{int(cnt.iloc[0])} / {float(cnt.median()):.0f} / {len(cnt)}"})
    write_tsv(OUT / "barts_composition_sensitivity.tsv", rows)


# ------------------------------------------------------------------ disc
def part_disc() -> None:
    pt = pd.read_csv(PROJECT / "outputs/cohorts/tcia_mask_pathology_patient_table.tsv", sep="\t", dtype={"patient_id": str})
    obs = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet")
    df = PR.load_features().set_index("lesion_id")
    obs = obs[obs.lesion_id.isin(df.index)].copy()
    obs["vol"] = df.loc[obs.lesion_id, "lesion_volume_mm3"].to_numpy(float)
    obs["patient_id"] = obs["patient_id"].astype(str)
    obs["rank"] = obs.groupby("patient_id")["vol"].rank(ascending=False, method="first")
    # mask "multiple" as in 29_mask_pathology_concordance.py (native-grid components, all 26-connected components)
    for col in ["n_components_all", "n_components_ge10mm3"]:
        mm = pt[col] > 1; pm = pt.multiple_metastases == 1
        QC[f"disc_counts_{col}"] = {"both": int((mm & pm).sum()), "mask_only": int((mm & ~pm).sum()), "path_only": int((~mm & pm).sum()), "neither": int((~mm & ~pm).sum())}
    col = "n_components_all"
    mask_only = set(pt[(pt[col] > 1) & (pt.multiple_metastases == 0)].patient_id); both = set(pt[(pt[col] > 1) & (pt.multiple_metastases == 1)].patient_id)
    nd = obs[obs["rank"] > 1].copy()
    nd["group"] = np.where(nd.patient_id.isin(mask_only), "mask_only", np.where(nd.patient_id.isin(both), "both", "other"))
    rows = []
    for gname in ["mask_only", "both"]:
        g = nd[nd.group == gname]
        cbg = ClusterBootstrap(g.patient_id.to_numpy(), seed_stream(f"stage11_disc_{gname}"), B=BOOT_B)
        k = g.n_detected.to_numpy()
        for stat, fn in [("frac_k0", lambda i: (k[i] == 0).mean()), ("frac_k_le1", lambda i: (k[i] <= 1).mean()), ("mean_O", lambda i: g.O_det.to_numpy()[i].mean())]:
            lo, hi, nb = ci(cbg.run(fn))
            rows.append({"group": gname, "statistic": stat, "estimate": float(fn(np.arange(len(g)))), "ci_low": lo, "ci_high": hi,
                         "n_lesions": len(g), "n_patients": g.patient_id.nunique(), "median_volume_mm3": float(g.vol.median())})
    # difference mask_only - both in the fraction k = 0 (patient bootstrap over the union of the two groups)
    u = nd[nd.group.isin(["mask_only", "both"])].reset_index(drop=True)
    cbu = ClusterBootstrap(u.patient_id.to_numpy(), seed_stream("stage11_disc_diff"), B=BOOT_B)
    k = u.n_detected.to_numpy(); gm = (u.group == "mask_only").to_numpy()
    def dfn(i):
        a, b = gm[i], ~gm[i]
        return (k[i][a] == 0).mean() - (k[i][b] == 0).mean() if a.any() and b.any() else np.nan
    vals = cbu.run(dfn); lo, hi, nb = ci(vals)
    rows.append({"group": "mask_only_minus_both", "statistic": "frac_k0_difference", "estimate": float(dfn(np.arange(len(u)))), "ci_low": lo, "ci_high": hi,
                 "boot_p": boot_p_two_sided(vals)})
    QC["disc_patient_count_column"] = col
    write_tsv(OUT / "mask_pathology_discordance_k.tsv", rows)
    print("disc done")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", default="size,disc"); ap.add_argument("--jobs", type=int, default=30)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    parts = set(a.parts.split(","))
    if "size" in parts:
        part_size()
    if "disc" in parts:
        part_disc()
    import json
    qp = OUT / "additional_analyses_checks.json"
    old = json.loads(qp.read_text())["checks"] if qp.exists() else {}
    old.update(QC)
    write_json(qp, {"created_at": now_utc(), "checks": old})
    print("QC", QC)


if __name__ == "__main__":
    main()

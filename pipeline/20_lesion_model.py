#!/usr/bin/env python3
"""Lesion-feature model in the development cohort: out-of-fold predictions, repeated grouped CV, collinearity, importance
stability, training-fold pruning, acquisition-stratified performance and mask dependence of feature sets.

Parts (--parts):
  oof            out-of-fold predictions of the full, size and metadata/context models (classification and regression)
                 -> lesion_model_oof.tsv
  repeated_cv    20 repeats x 5 patient-grouped folds (seed 20261125 + repeat) per model and task
  collinearity   Spearman matrix, exact aliasing (pivoted QR), VIF, correlation clusters
  importance     PredictionValuesChange distribution over 100 refits, rank stability, held-out permutation importance,
                 grouped permutation, direction of association (marginal Spearman) with bootstrap CI
  pruning        correlated-feature pruning within training folds
  acq_strata     performance by acquisition stratum
  mask_dependence  feature sets grouped by dependence on the reference lesion mask (needs feature_provenance.tsv)
Model (observability/predictor.py): 70 features, CatBoost with fixed iterations (500 classification / 600 regression),
GroupKFold(5) by patient on the feature-table row order, seed 20260612+fold.
Targets: low_observability_bottom20 (classification) and O_det (regression).
CIs: patient-clustered percentile bootstrap B=2000 on fixed OOF predictions (refit=FALSE) unless stated.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import BOOT_B, PROJECT, now_utc, seed_stream, write_json, write_tsv  # noqa: E402
import predictor as PR  # noqa: E402
from stats import ClusterBootstrap, auroc, boot_p_two_sided, ci, delong_two, kendall_w, kendall_w_ties  # noqa: E402

OUT = PROJECT / "outputs/lesion_model"
MODELS = ["full", "size", "metadata_context"]
# 6-block grouping for block-level permutation (fixed a priori by feature-name family)
BLOCK6 = [("geometry", r"^lesion_(voxels|volume_mm3|log10_volume_mm3|equivalent_diameter_mm|long_axis_bbox_mm|bbox_extent_.*|surface_area_mm2|sphericity|surface_to_volume)$"),
          ("contrast_appearance", r"^(lesion_mean_minus_shell_mean|lesion_abs_contrast_to_shell|lesion_shell_noise_sd|lesion_cnr_proxy|lesion_shell_js_divergence|lesion_boundary_gradient_.*|lesion_intensity_.*|shell5mm_intensity_.*)$"),
          ("texture", r"^(glcm_.*|glrlm_.*)$"),
          ("location", r"^(lesion_center_liver_rel_.*|lesion_liver_half_x|lesion_liver_level_z|distance_to_liver_capsule_mm|subcapsular_lt5mm|distance_to_vessel_mm|vessel_adjacent_lt3mm)$"),
          ("context", r"^scan_(lesion_count|total_tumor_volume_mm3|largest_lesion_volume_mm3|log10_total_tumor_volume_mm3)$"),
          ("acquisition", r"^(acq_.*|scan_liver_median_intensity|scan_liver_noise_sd)$")]


def block_of(f: str) -> str:
    for b, rx in BLOCK6:
        if re.match(rx, f):
            return b
    raise ValueError(f"no block for {f}")


def numeric_design(df: pd.DataFrame, feats: list[str], cats: list[str], drop_first: bool = False) -> pd.DataFrame:
    X = df[[f for f in feats if f not in cats]].apply(pd.to_numeric, errors="coerce").astype(float)
    for c in cats:
        d = pd.get_dummies(df[c].astype(str), prefix=c, drop_first=drop_first).astype(float)
        X = pd.concat([X, d], axis=1)
    return X


def rep_fit(args):
    df, y, feats, cats, task, seed_r = args
    fid = PR.shuffled_group_folds(df, seed_r)
    out = PR.fit_cv(df, y, feats, cats, task, fold_ids=fid, importance=True, thread_count=2)
    return out["oof"], out["importance"], fid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--parts", default="oof,repeated_cv,collinearity,importance,pruning,acq_strata,mask_dependence")
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    df = PR.load_features()
    obs = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet").set_index("lesion_id").loc[df.lesion_id]
    y_cls = obs["low_observability_bottom20"].astype(bool).astype(int).to_numpy()
    y_reg = obs["O_det"].to_numpy(float)
    pats = df["patient_id"].astype(str).to_numpy()
    fs = PR.feature_sets()
    assert "gt_component_index" not in fs["full"][0] and len(fs["full"][0]) == 70
    cb = ClusterBootstrap(pats, seed_stream("stage6_patient_bootstrap"), B=BOOT_B)
    fid0 = PR.group_folds(df)
    # ---------------- out-of-fold predictions ----------------
    oofs, imps = {}, {}
    for mn in MODELS:
        f, c = fs[mn]
        rc = PR.fit_cv(df, y_cls, f, c, "classification", fold_ids=fid0, importance=True)
        rr = PR.fit_cv(df, y_reg, f, c, "regression", fold_ids=fid0, importance=True)
        oofs[mn] = {"cls": rc["oof"], "reg": rr["oof"]}; imps[mn] = (rc["importance"], rr["importance"])
    oof_table = pd.DataFrame({"lesion_id": df.lesion_id, "patient_id": pats, "fold": fid0, "y_low_obs_b20": y_cls, "y_O_det": y_reg,
                          **{f"{mn}_{t}": oofs[mn][t] for mn in MODELS for t in ["cls", "reg"]}})
    oof_table.to_csv(OUT / "lesion_model_oof.tsv", sep="\t", index=False)
    # ---------------- repeated grouped CV ----------------
    rep_imp = []
    if "repeated_cv" in parts or "importance" in parts:
        perf = []
        tasks = [(df, (y_cls if t == "classification" else y_reg), fs[mn][0], fs[mn][1], t, 20261125 + r)
                 for r in range(20) for mn in MODELS for t in ["classification", "regression"]]
        keys = [(r, mn, t) for r in range(20) for mn in MODELS for t in ["classification", "regression"]]
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(rep_fit, tasks))
        for (r, mn, t), (oof, imp, fid) in zip(keys, res):
            for k in range(5):
                te = fid == k
                yv = (y_cls if t == "classification" else y_reg)[te]
                perf.append({"repeat": r, "seed": 20261125 + r, "fold": k, "model": mn, "task": t, "n_test": int(te.sum()),
                             "auroc": auroc(yv, oof[te]) if t == "classification" else np.nan,
                             "r2": r2_score(yv, oof[te]) if t == "regression" else np.nan, "refit": True})
            perf.append({"repeat": r, "seed": 20261125 + r, "fold": "pooled_oof", "model": mn, "task": t, "n_test": len(oof),
                         "auroc": auroc(y_cls, oof) if t == "classification" else np.nan,
                         "r2": r2_score(y_reg, oof) if t == "regression" else np.nan,
                         "spearman": spearmanr(y_reg, oof).statistic if t == "regression" else np.nan, "refit": True})
            if mn == "full":
                imp = imp.assign(repeat=r, task=t); rep_imp.append(imp)
        write_tsv(OUT / "repeated_cv_performance.tsv", perf)
        pd.concat(rep_imp).to_csv(OUT / "repeated_cv_importance_full.tsv", sep="\t", index=False)
    # ---------------- collinearity ----------------
    fF, cF = fs["full"]
    X = numeric_design(df, fF, cF)
    X = X.loc[:, X.nunique(dropna=True) > 1]
    rho = X.corr(method="spearman")
    rho.to_csv(OUT / "feature_spearman_matrix.tsv", sep="\t")
    iu = np.triu_indices(len(rho), 1); av = np.abs(rho.to_numpy()[iu])
    cnt = {f"n_pairs_abs_rho_ge_{t}": int(np.nansum(av >= t)) for t in (0.7, 0.8, 0.9)}
    Xv = numeric_design(df, fF, cF, drop_first=True)  # VIF/QR design: reference level dropped (no trivial dummy trap)
    Xv = Xv.loc[:, Xv.nunique(dropna=True) > 1]
    Z = Xv.fillna(Xv.median()); Z = (Z - Z.mean()) / Z.std(ddof=0)
    Zm = Z.to_numpy()
    q, rr_, piv = __import__("scipy.linalg", fromlist=["qr"]).qr(Zm, pivoting=True, mode="economic")
    diag = np.abs(np.diag(rr_)); rank = int((diag > diag[0] * 1e-10).sum())
    dep_cols = [Z.columns[j] for j in piv[rank:]]
    alias = []
    basis = [Z.columns[j] for j in piv[:rank]]
    for c in dep_cols:  # express each dependent column in the basis -> exact collinear group
        coef, *_ = np.linalg.lstsq(Z[basis].to_numpy(), Z[c].to_numpy(), rcond=None)
        resid = float(np.abs(Z[basis].to_numpy() @ coef - Z[c].to_numpy()).max())
        members = [basis[j] for j in np.where(np.abs(coef) > 1e-6)[0]]
        alias.append({"dependent_column": c, "exact_combination_of": "; ".join(members), "max_abs_residual": resid})
    write_tsv(OUT / "feature_aliasing_groups.tsv", alias if alias else [{"dependent_column": "", "exact_combination_of": "none", "max_abs_residual": np.nan}])
    vif = []
    for c in Z.columns:
        if c in dep_cols:
            vif.append({"feature": c, "vif": np.inf, "note": "exact linear combination of other columns (see feature_aliasing_groups.tsv)"}); continue
        others = [o for o in Z.columns if o != c and o not in dep_cols]
        coef, *_ = np.linalg.lstsq(Z[others].to_numpy(), Z[c].to_numpy(), rcond=None)
        r2 = 1 - np.var(Z[c].to_numpy() - Z[others].to_numpy() @ coef) / np.var(Z[c].to_numpy())
        vif.append({"feature": c, "vif": float(1 / (1 - r2)) if r2 < 1 - 1e-12 else np.inf, "note": ""})
    write_tsv(OUT / "feature_vif.tsv", vif)
    D = 1 - np.abs(rho.fillna(0).to_numpy()); np.fill_diagonal(D, 0); D = (D + D.T) / 2
    L = linkage(squareform(D, checks=False), method="average")
    clusters = {}
    for t, nm in [(0.7, "07"), (0.8, "08"), (0.9, "09")]:
        lab = fcluster(L, t=1 - t, criterion="distance")
        clusters[nm] = dict(zip(rho.columns, lab))
        write_tsv(OUT / f"feature_clusters_c{nm}.tsv", [{"feature": f, "cluster": int(c)} for f, c in clusters[nm].items()])
    write_json(OUT / "collinearity_summary.json", {"created_at": now_utc(), "n_columns_numeric_design": int(X.shape[1]), **cnt,
                                                    "rank": rank, "n_exactly_dependent": len(dep_cols),
                                                    "n_clusters": {k: int(len(set(v.values()))) for k, v in clusters.items()}})
    # ---------------- importance and stability ----------------
    if "importance" in parts:
        ri = pd.concat(rep_imp)
        dist = []
        for t in ["classification", "regression"]:
            g = ri[ri.task == t].groupby("feature")["importance"]
            for f_, v in g:
                dist.append({"task": t, "feature": f_, "median": float(v.median()), "q2_5": float(v.quantile(.025)), "q97_5": float(v.quantile(.975)),
                             "n_fits": int(len(v)), "metric": "CatBoost PredictionValuesChange", "refit": True})
        write_tsv(OUT / "importance_pvc_distribution.tsv", dist)
        # rank stability across the 100 classification fits
        piv = ri[ri.task == "classification"].assign(fit=lambda d: d["repeat"] * 5 + d["fold"]).pivot_table(index="fit", columns="feature", values="importance")
        ranks = piv.rank(axis=1, ascending=False).to_numpy()
        W = kendall_w(ranks)
        # features whose importance is 0 in all 100 fits tie for the last rank in every fit and inflate W -> also report W on the
        # informative features with the standard tie correction
        inf_cols = [c for c in piv.columns if (piv[c] != 0).any()]
        W_inf = kendall_w_ties(piv[inf_cols].rank(axis=1, ascending=False, method="average").to_numpy())
        tops = [set(piv.columns[np.argsort(-row)[:12]]) for row in piv.to_numpy()]
        jac = [len(a_ & b_) / len(a_ | b_) for a_, b_ in itertools.combinations(tops, 2)]
        write_json(OUT / "importance_rank_stability.json", {"kendall_w_100_fits": float(W),
                                                             "kendall_w_informative_features_tie_corrected": float(W_inf),
                                                             "n_features_informative": len(inf_cols),
                                                             "features_zero_importance_in_all_fits": [c for c in piv.columns if c not in inf_cols],
                                                             "top12_pairwise_jaccard_median": float(np.median(jac)),
                                                             "top12_pairwise_jaccard_q2_5": float(np.quantile(jac, .025)),
                                                             "top12_pairwise_jaccard_q97_5": float(np.quantile(jac, .975)), "n_fits": int(len(piv))})
        # permutation importance on held-out folds (cohort folds, full classifier), 10 permutations
        rng = seed_stream("stage6_permutation_importance")
        perm, grp = [], []
        X0 = df.copy()
        groups_c08 = {}
        for f_ in fF:
            key = clusters["08"].get(f_, None)
            if key is None:  # categorical: one-hot columns share the source feature
                key = clusters["08"].get(next((c for c in rho.columns if c.startswith(f_ + "_")), ""), f"cat:{f_}")
            groups_c08.setdefault(f"c08_{key}", []).append(f_)
        groups_blk = {}
        for f_ in fF:
            groups_blk.setdefault(f"block_{block_of(f_)}", []).append(f_)
        models_ = PR.fit_cv(df, y_cls, fF, cF, "classification", fold_ids=fid0, importance=False, return_models=True)
        for k, m in enumerate(models_["models"]):
            te = np.where(fid0 == k)[0]
            Xt = PR.prepare_X(df.iloc[te], fF)
            base = auroc(y_cls[te], m.predict_proba(Xt)[:, 1])
            def drop_for(cols):
                ds = []
                for _ in range(10):
                    Xp = Xt.copy(); perm_idx = rng.permutation(len(te))
                    for c in cols:
                        Xp[c] = Xt[c].to_numpy()[perm_idx]
                    ds.append(base - auroc(y_cls[te], m.predict_proba(Xp)[:, 1]))
                return ds
            for f_ in fF:
                ds = drop_for([f_]); perm.append({"fold": k, "feature": f_, "auroc_drop_mean": float(np.mean(ds)), "auroc_drop_sd": float(np.std(ds)), "n_perm": 10})
            for gname, cols in {**groups_c08, **groups_blk}.items():
                ds = drop_for(cols); grp.append({"fold": k, "group": gname, "members": ";".join(cols), "auroc_drop_mean": float(np.mean(ds)), "n_perm": 10})
        write_tsv(OUT / "importance_permutation.tsv", perm)
        write_tsv(OUT / "importance_grouped.tsv", grp)
        # direction stability: marginal Spearman (feature vs O_det) for top-12 by median PVC (classification)
        med = pd.DataFrame(dist).query("task == 'classification'").sort_values("median", ascending=False)
        top12 = list(med.feature.head(12))
        dirs = []
        for f_ in top12:
            v = df[f_]
            x = pd.to_numeric(v, errors="coerce") if f_ not in cF else pd.Series(pd.factorize(v.astype(str))[0], index=v.index).astype(float)
            x = x.to_numpy(float)
            est = spearmanr(x, y_reg, nan_policy="omit").statistic
            lo, hi, nb = ci(cb.run(lambda i, x=x: spearmanr(x[i], y_reg[i], nan_policy="omit").statistic))
            dirs.append({"feature": f_, "marginal_spearman_vs_O": float(est), "ci_low": lo, "ci_high": hi, "ci_crosses_0": bool(lo <= 0 <= hi),
                         "in_top12": f_ in top12,
                         "categorical_coded_by_factorize": f_ in cF, "refit": False})
        write_tsv(OUT / "importance_direction_ci.tsv", dirs)
    # ---------------- training-fold pruning ----------------
    if "pruning" in parts:
        pr_rows = []
        for t, y in [("classification", y_cls), ("regression", y_reg)]:
            for cthr in (0.7, 0.8, 0.9):
                oof = np.full(len(df), np.nan); kept_sets = []
                for k in range(5):
                    tr, te = np.where(fid0 != k)[0], np.where(fid0 == k)[0]
                    assert len(set(pats[tr]) & set(pats[te])) == 0
                    Xtr = numeric_design(df.iloc[tr], fF, cF); Xtr = Xtr.loc[:, Xtr.nunique() > 1]
                    # pruning uses training-fold data only (clustering design rows = training-fold rows exactly)
                    assert list(Xtr.index) == list(df.index[tr]) and not set(Xtr.index) & set(df.index[te])
                    rtr = Xtr.corr(method="spearman").fillna(0)
                    Dk = 1 - np.abs(rtr.to_numpy()); np.fill_diagonal(Dk, 0); Dk = (Dk + Dk.T) / 2
                    labk = fcluster(linkage(squareform(Dk, checks=False), method="average"), t=1 - cthr, criterion="distance")
                    col2feat = {c: next((f_ for f_ in fF if c == f_ or (f_ in cF and c.startswith(f_ + "_"))), c) for c in Xtr.columns}
                    ytr = y[tr]
                    assert len(ytr) == len(Xtr)  # selection scores use the training-fold target only
                    keep = []
                    for cl in np.unique(labk):
                        cols = [c for c, l_ in zip(Xtr.columns, labk) if l_ == cl]
                        sc = [abs(spearmanr(Xtr[c], ytr, nan_policy="omit").statistic) for c in cols]
                        best = cols[int(np.nanargmax(sc))] if np.isfinite(sc).any() else cols[0]
                        keep.append(col2feat[best])
                    keep = list(dict.fromkeys(keep)); kept_sets.append(keep)
                    oof[te] = PR.fit_predict(df, y, keep, [c for c in cF if c in keep], t, tr, te, seed=PR.SEED + k)
                full = oofs["full"]["cls" if t == "classification" else "reg"]
                if t == "classification":
                    est = auroc(y, oof) - auroc(y, full); vals = cb.run(lambda i: auroc(y[i], oof[i]) - auroc(y[i], full[i])); m_ = "auroc"
                    pe = auroc(y, oof); dl = delong_two(y, oof, full)[2]
                else:
                    est = r2_score(y, oof) - r2_score(y, full); vals = cb.run(lambda i: r2_score(y[i], oof[i]) - r2_score(y[i], full[i])); m_ = "r2"
                    pe = r2_score(y, oof); dl = np.nan
                lo, hi, nb = ci(vals)
                pr_rows.append({"task": t, "cluster_cut_abs_rho": cthr, "metric": m_, "pruned_estimate": pe, "pruned_minus_full": est,
                                "ci_low": lo, "ci_high": hi, "boot_p": boot_p_two_sided(vals), "delong_p": dl,
                                "n_features_kept_per_fold": ";".join(str(len(s)) for s in kept_sets),
                                "features_kept_fold0": ";".join(kept_sets[0]), "selection": "training-fold Spearman clustering; max |Spearman| with target in training fold",
                                "model_fit": "pruned model refit in each outer training fold (fixed-iteration protocol)",
                                "refit": False})  # CI resamples the fixed OOF predictions
        write_tsv(OUT / "pruned_refit.tsv", pr_rows)
    # ---------------- acquisition strata ----------------
    if "acq_strata" in parts:
        pf = oofs["full"]["cls"]
        th = pd.to_numeric(df["acq_slice_thickness_mm"], errors="coerce")
        strata = {"slice_thickness": np.where(th <= 2.5, "<=2.5", np.where(th == 5.0, "5", np.where(th == 7.5, "7.5", "other"))),
                  "scanner_model": np.where(df["acq_model"].astype(str) == "LightSpeed16", "LightSpeed16", "other"),
                  "kernel_recorded": np.where(df["acq_kernel_group"].astype(str) == "missing", "not_recorded", "recorded")}
        rng7 = seed_stream("stage6_acq_strata")
        acq = []
        for sname, lev in strata.items():
            levels = sorted(set(lev))
            boots = {}
            for L_ in levels:
                m = lev == L_
                cbs = ClusterBootstrap(pats[m], rng7, B=BOOT_B)
                ys, ps_ = y_cls[m], pf[m]
                row = {"stratifier": sname, "level": L_, "n_lesions": int(m.sum()), "n_patients": len(set(pats[m])), "n_low_obs": int(ys.sum()),
                       "analysis_type": "exploratory", "refit": False}
                for key, fn in [("auroc", lambda i: auroc(ys[i], ps_[i])), ("auprc", lambda i: average_precision_score(ys[i], ps_[i]) if ys[i].sum() else np.nan),
                                ("citl_observed_minus_mean_pred", lambda i: ys[i].mean() - ps_[i].mean())]:
                    allr = np.arange(m.sum())
                    try:
                        est = fn(allr)
                    except Exception:  # noqa: BLE001
                        est = np.nan
                    lo, hi, nb = ci(cbs.run(fn)); row.update({key: est, f"{key}_ci_low": lo, f"{key}_ci_high": hi, f"{key}_n_boot_valid": nb})
                acq.append(row)
            # between-stratum differences on the same cohort-level resamples
            for L1, L2 in itertools.combinations(levels, 2):
                m1, m2 = lev == L1, lev == L2
                def dfn(i, m1=m1, m2=m2):
                    a1, a2 = i[m1[i]], i[m2[i]]
                    return auroc(y_cls[a1], pf[a1]) - auroc(y_cls[a2], pf[a2])
                vals = cb.run(dfn); lo, hi, nb = ci(vals)
                try:
                    est = auroc(y_cls[m1], pf[m1]) - auroc(y_cls[m2], pf[m2])
                except Exception:  # noqa: BLE001
                    est = np.nan
                acq.append({"stratifier": sname, "level": f"{L1} minus {L2}", "auroc": est, "auroc_ci_low": lo, "auroc_ci_high": hi,
                            "auroc_n_boot_valid": nb, "analysis_type": "exploratory difference", "refit": False})
        write_tsv(OUT / "acq_stratified_oof.tsv", acq)
    # ---------------- feature sets by reference-mask dependence (feature_provenance.tsv must exist) ----------------
    if "mask_dependence" in parts and (OUT / "feature_provenance.tsv").exists():
        prov = pd.read_csv(OUT / "feature_provenance.tsv", sep="\t").set_index("feature")["gt_dependence"]
        sets = {"(i) GT-independent (acquisition + scan liver intensity)": [f_ for f_ in fF if prov[f_] == "gt_independent"],
                "(ii) (i) + lesion centroid location": [f_ for f_ in fF if prov[f_] in ("gt_independent", "centroid_only")],
                "(iii) size only": fs["size"][0], "(iv) all 70 features": fF,
                "metadata/context model (contains GT-derived burden and capsule/vessel distances)": fs["metadata_context"][0]}
        res_ = {}
        rows = []
        for nm, feats in sets.items():
            cats = [c for c in cF if c in feats]
            pc = PR.fit_cv(df, y_cls, feats, cats, "classification", fold_ids=fid0, importance=False)["oof"]
            pr = PR.fit_cv(df, y_reg, feats, cats, "regression", fold_ids=fid0, importance=False)["oof"]
            res_[nm] = (pc, pr)
            for key, fn in [("auroc", lambda i, pc=pc: auroc(y_cls[i], pc[i])), ("r2", lambda i, pr=pr: r2_score(y_reg[i], pr[i]))]:
                lo, hi, nb = ci(cb.run(fn))
                rows.append({"feature_set": nm, "n_features": len(feats), "metric": key, "estimate": fn(np.arange(len(df))), "ci_low": lo, "ci_high": hi,
                             "gt_dependence_note": "; ".join(sorted(set(prov[f_] for f_ in feats))),
                             "model_fit": "CV refit (fixed-iteration protocol)", "refit": False})  # CI on fixed OOF predictions
        names = list(sets)[:4]
        for n1, n2 in itertools.combinations(names, 2):
            for key in ["auroc", "r2"]:
                j = 0 if key == "auroc" else 1
                p1, p2 = res_[n1][j], res_[n2][j]
                fn = (lambda i, p1=p1, p2=p2: auroc(y_cls[i], p1[i]) - auroc(y_cls[i], p2[i])) if key == "auroc" else \
                     (lambda i, p1=p1, p2=p2: r2_score(y_reg[i], p1[i]) - r2_score(y_reg[i], p2[i]))
                vals = cb.run(fn); lo, hi, nb = ci(vals)
                rows.append({"feature_set": f"{n2} minus {n1}", "metric": f"diff_{key}", "estimate": -fn(np.arange(len(df))), "ci_low": -hi, "ci_high": -lo,
                             "boot_p": boot_p_two_sided(vals), "delong_p": delong_two(y_cls, p2, p1)[2] if key == "auroc" else np.nan,
                             "model_fit": "CV refit (fixed-iteration protocol)", "refit": False})
        write_tsv(OUT / "featureset_by_provenance.tsv", rows)
    print("done")


if __name__ == "__main__":
    main()

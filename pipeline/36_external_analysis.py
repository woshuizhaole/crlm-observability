#!/usr/bin/env python3
"""External colorectal-metastasis cohorts: detection, observability, determinants and transfer of the lesion-feature model.

Cohorts: COALA (20 scans / 10 patients), BARTS_CRL (220; GT = malignant lesions, class 3; benign class 2 = hard negatives),
MCT_CRLM_PVP (102). The 15 development-cohort models unchanged (34_external_inference.py), observer-grid inputs with the
TotalSegmentator liver.
--compute : per scan detection (primary rule: 2 mm dilation, >=10 mm3, Hungarian) for the 15 models (-> O_ext) and for the
            Table-A systems: per-family 5-fold mean-probability ensembles @0.5, ensemble union/majority/intersection of the 3
            family ensembles, 15-model soft ensemble @0.5; FROC thresholds 0.05..0.95; Barts benign coverage and
            patient-level positivity.
--analyze : detection performance, observability, determinants, leave-one-family-out, transfer of the lesion-feature
            model trained on the development cohort (TotalSegmentator-liver features), Barts acquisition exploration.
--varpart : variance partition with bootstrap refit CIs.
O_ext (primary): d_f = mean over the 5 fold models of the detection indicator; k_ext = sum_f d_f in [0,3];
O_ext = (k_ext+0.5)/4; low observability = k_ext <= 1. Sensitivity: integer k from the family ensembles.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import BOOT_B, FAMILIES3, PROJECT, now_utc, seed_stream, write_json, write_tsv  # noqa: E402
from detection_eval import THRESHOLDS, eval_scan, froc_table, summarize  # noqa: E402
from infer import load_prob  # noqa: E402
from labels import detect_scan, physical_structure, remove_small_components  # noqa: E402
from stats import ClusterBootstrap, auroc, bh_fdr, boot_p_two_sided, ci, delong_two  # noqa: E402

EXT_BLOCKS = {"lesion_morphology": ["lesion_log10_volume_mm3", "lesion_sphericity", "lesion_surface_to_volume"],  # blocks of mixed_models.py
              "appearance": ["lesion_cnr_proxy", "lesion_abs_contrast_to_shell", "lesion_boundary_gradient_mean"],  # (context without the
              "context_no_vessel": ["subcapsular_lt5mm", "scan_lesion_count", "scan_log10_total_tumor_volume_mm3"]}  # vessel term; no acquisition)
FIT_NOTE = "CV refit (fixed-iteration lesion-feature model, cohort folds)"

OUT = PROJECT / "outputs/external"
COHORTS = ["COALA", "BARTS_CRL", "MCT_CRLM_PVP"]
MODELS = [(f, k) for f in FAMILIES3 for k in range(5)]
TRANSPORT_RX = r"^(lesion_(voxels|volume_mm3|log10_volume_mm3|equivalent_diameter_mm|long_axis_bbox_mm|bbox_extent_.*|surface_area_mm2|sphericity|surface_to_volume|" \
               r"mean_minus_shell_mean|abs_contrast_to_shell|shell_noise_sd|cnr_proxy|shell_js_divergence|boundary_gradient_.*|intensity_.*|center_liver_rel_.*|liver_half_x|liver_level_z)|" \
               r"shell5mm_intensity_.*|glcm_.*|glrlm_.*|distance_to_liver_capsule_mm|subcapsular_lt5mm)$"


def scan_task(rec: dict) -> dict:
    d = Path(rec["image_path_grid"]).parent
    timg = sitk.ReadImage(str(d / "tumor_mask.nii.gz"))
    sx = timg.GetSpacing(); sp = (sx[2], sx[1], sx[0])
    if rec["cohort"] == "BARTS_CRL":
        carr = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "class_mask.nii.gz")))
        gt, benign = carr == 3, carr == 2
    else:
        gt, benign = sitk.GetArrayFromImage(timg) > 0, None
    cls_tag = "c3" if rec["cohort"] == "BARTS_CRL" else "c1"
    base = PROJECT / "raw_outputs/external/primary"
    probs = {(f, k): load_prob(base / f"{f}/fold_{k}/{rec['cohort']}/{rec['scan_id']}.npz") for f, k in MODELS}
    bins = {(f, k): sitk.GetArrayFromImage(sitk.ReadImage(str(base / f"{f}/fold_{k}/{rec['cohort']}/{rec['scan_id']}.nii.gz"))) > 0 for f, k in MODELS}
    fam_prob = {f: np.mean([probs[(f, k)] for k in range(5)], axis=0) for f in FAMILIES3}
    soft15 = np.mean([fam_prob[f] for f in FAMILIES3], axis=0)
    out = {"lesions": [], "scan_sys": [], "les_sys": [], "benign": [], "patient": {}}
    gl, ng = cc3d.connected_components(gt.astype(np.uint8), connectivity=26, return_N=True)
    lid = lambda g: f"{rec['cohort']}:{rec['patient_id']}:{rec['scan_id']}:{cls_tag}:gcc{g:03d}"
    if ng:
        _, _, res, _ = detect_scan(gt, sp, {f"{f}|{k}": bins[(f, k)] for f, k in MODELS}, compute_seg=False)
        for g in range(1, ng + 1):
            out["lesions"].append({"lesion_id": lid(g), "cohort": rec["cohort"], "patient_id": rec["patient_id"], "scan_id": rec["scan_id"],
                                   "grid_voxels": int((gl == g).sum()), **{f"{f}|{k}": int(res[f"{f}|{k}"][g]["detected"]) for f, k in MODELS}})
    # Table-A systems
    fam_bin = {f: fam_prob[f] >= 0.5 for f in FAMILIES3}
    stack = np.stack([fam_bin[f] for f in FAMILIES3])
    bin_sys = {**{f"{f}_ens5@0.5": fam_bin[f] for f in FAMILIES3}, "bank_union": stack.any(0), "bank_majority": stack.sum(0) >= 2,
               "bank_intersection": stack.all(0), "soft_ensemble15@0.5": soft15 >= 0.5,
               **{f"model:{f}|{k}": bins[(f, k)] for f, k in MODELS}}
    l1, s1 = eval_scan(gt, sp, bin_sys, None, rules=("hungarian",))
    l2, s2 = eval_scan(gt, sp, {**{f"{f}_ens5": fam_prob[f] for f in FAMILIES3}, "soft_ensemble15": soft15}, THRESHOLDS, rules=("hungarian",))
    for r in s1 + s2:
        r.update({"scan_id": rec["scan_id"], "cohort": rec["cohort"]})
    for r in l1 + l2:
        r.update({"scan_id": rec["scan_id"], "cohort": rec["cohort"], "lesion_id": lid(r["gt_index"])})
    out["scan_sys"] = s1 + s2; out["les_sys"] = [r for r in l1 if not r["system"].startswith("model:")] + l2
    if rec["cohort"] == "BARTS_CRL":
        st = physical_structure(sp, 2.0)
        from scipy.ndimage import binary_dilation
        bdil = binary_dilation(benign, structure=st) if benign.any() else np.zeros_like(benign)
        min_vox = max(1, int(np.ceil(10.0 / float(np.prod(sp)))))
        bl, nb = cc3d.connected_components(benign.astype(np.uint8), connectivity=26, return_N=True)
        prow = {"patient_id": rec["patient_id"], "scan_id": rec["scan_id"], "n_malignant_grid": int(ng), "n_benign_grid": int(nb)}
        bres = detect_scan(benign, sp, {k: v for k, v in bin_sys.items() if not k.startswith("model:")}, compute_seg=False)[2] if nb else {}
        for sname, b in bin_sys.items():
            if sname.startswith("model:"):
                continue
            pl, npred, _ = remove_small_components(b, min_vox)
            touching_benign = set(np.unique(pl[bdil & (pl > 0)])) - {0}
            prow[f"pos_any__{sname}"] = bool(npred > 0)
            prow[f"pos_nonbenign__{sname}"] = bool(npred - len(touching_benign) > 0)
            prow[f"n_benign_covered__{sname}"] = int(sum(bres[sname][g]["detected"] for g in range(1, nb + 1))) if nb else 0
        out["patient"] = prow
    return out


def compute(jobs: int) -> None:
    st = pd.read_csv(PROJECT / "outputs/cohorts/ext_scan_table.tsv", sep="\t", dtype=str)
    st = st[st.cohort.isin(COHORTS) & (st.status == "OK")].sort_values(["cohort", "scan_id"])
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(scan_task, st.to_dict("records"), chunksize=1))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([x for r in res for x in r["lesions"]]).to_csv(OUT / "ext_detection_matrix.tsv", sep="\t", index=False)
    pd.DataFrame([x for r in res for x in r["scan_sys"]]).to_parquet(OUT / "ext_scan_level_all.parquet", index=False)
    pd.DataFrame([x for r in res for x in r["les_sys"]]).to_parquet(OUT / "ext_lesion_level_all.parquet", index=False)
    pd.DataFrame([r["patient"] for r in res if r["patient"]]).to_csv(OUT / "barts_patient_level_raw.tsv", sep="\t", index=False)
    print("compute done", len(res))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def logit(o):
    return np.log(o / (1 - o))


def fit_mixed(form: str, d: pd.DataFrame):
    """MixedLM (ML) with lbfgs if converged, else powell if converged, else GLM with patient-clustered SE. All four optimisers
    are fitted; if that fit is not the maximum finite log-likelihood, the maximum-llf fit is used and flagged."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    fits = {}
    for meth in ["lbfgs", "powell", "nm", "bfgs"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                f = smf.mixedlm(form, d, groups=d["patient_id"]).fit(reml=False, method=meth)
                if np.isfinite(f.llf):
                    fits[meth] = f
            except Exception:  # noqa: BLE001
                pass
    plan = next((m for m in ["lbfgs", "powell"] if m in fits and fits[m].converged), None)
    if not fits:
        g = smf.glm(form, d, family=sm.families.Gaussian()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["patient_id"])[0]})
        return g, {"model": "GLM_cluster", "plan_rule_choice": "GLM_cluster", "plan_choice_is_max_llf": np.nan}
    best = max(fits, key=lambda m: fits[m].llf)
    if plan is None:  # neither lbfgs nor powell converged -> GLM; report the ML fit and flag it
        g = smf.glm(form, d, family=sm.families.Gaussian()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["patient_id"])[0]})
        return g, {"model": "GLM_cluster", "plan_rule_choice": "GLM_cluster", "plan_choice_is_max_llf": np.nan, "llf_max_mixedlm": float(fits[best].llf)}
    ok = bool(fits[plan].llf >= fits[best].llf - 1e-4)
    use = plan if ok else best
    return fits[use], {"model": f"MixedLM_{use}" + ("" if ok else "_maxllf"), "plan_rule_choice": f"MixedLM_{plan}", "plan_choice_is_max_llf": ok,
                       "llf_plan_choice": float(fits[plan].llf), "llf_max": float(fits[best].llf), "argmax_optimizer": best}


def _mm_boot(args):
    d, form, terms, draw = args
    pid = d["patient_id"].astype(str).to_numpy()
    idx = np.concatenate([np.where(pid == u)[0] for u in draw])
    copy = np.repeat(np.arange(len(draw)), [int((pid == u).sum()) for u in draw])
    b = d.iloc[idx].reset_index(drop=True)
    b["patient_id"] = [f"{c}_{p}" for c, p in zip(copy, pid[idx])]  # a patient drawn twice = two clusters
    try:
        f, _ = fit_mixed(form, b)
        return {t: float(f.params[t]) for t in terms}
    except Exception:  # noqa: BLE001
        return None


def boot_mixed(form: str, d: pd.DataFrame, terms: list[str], stream: str, jobs: int) -> dict:
    """Patient-bootstrap refit CIs (B=2000: refitted quantities are refitted inside each resample)."""
    rng = seed_stream(stream); ups = np.unique(d["patient_id"].astype(str))
    draws = [ups[rng.integers(0, len(ups), len(ups))] for _ in range(BOOT_B)]
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(_mm_boot, [(d, form, terms, dr) for dr in draws], chunksize=8))
    ok = [r for r in res if r is not None]
    out = {}
    for t in terms:
        lo, hi, nb = ci(np.array([r[t] for r in ok], dtype=float))
        out[t] = {"boot_ci_low": lo, "boot_ci_high": hi, "n_boot_ok": nb, "n_boot_failed": BOOT_B - len(ok)}
    return out


def mixed_coefs(df: pd.DataFrame, y: str, xs: list[str], stream: str, jobs: int) -> list[dict]:
    d = df.dropna(subset=[y] + xs).copy()
    for x in xs:
        d[x] = (d[x] - d[x].mean()) / d[x].std(ddof=0)
    form = f"{y} ~ " + " + ".join(xs)
    f, meta = fit_mixed(form, d)
    ci_ = f.conf_int()
    bt = boot_mixed(form, d[["patient_id", y] + xs], xs, stream, jobs)
    return [{"term": x, "std_coef": float(f.params[x]), "ci_low": float(ci_.loc[x, 0]), "ci_high": float(ci_.loc[x, 1]),
             "interval_type": "ci_low/ci_high: Wald (model-based); boot_ci: patient-bootstrap refit (B=2000)", **bt[x], "refit": True,
             "p_value": float(f.pvalues[x]), "n": len(d), "n_patients": d.patient_id.nunique(), **meta} for x in xs]


def ext_design(Dc: pd.DataFrame) -> pd.DataFrame:
    Xb = Dc[[c for v in EXT_BLOCKS.values() for c in v]].copy()
    Xb["subcapsular_lt5mm"] = Xb["subcapsular_lt5mm"].astype(str).str.lower().isin(["true", "1", "1.0"]).astype(float)
    Xb = Xb.apply(pd.to_numeric, errors="coerce")
    return Xb.fillna(Xb.median())


def ext_decompose(y: pd.Series, Xb: pd.DataFrame, groups: pd.Series) -> dict:
    """Sequential (fixed block order) and LMG decomposition over the 8 block subsets; fits via mixed_models.fit_regression
    (max finite llf over 4 optimisers, OLS-cluster fallback)."""
    import varpart as VP  # noqa: E402
    order = list(EXT_BLOCKS); r2s, mtypes = {}, {}
    for m_ in range(0, 4):
        for s_ in itertools.combinations(order, m_):
            cols = [c for b in s_ for c in EXT_BLOCKS[b]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fr_ = VP.MM.fit_regression(y, Xb[cols] if cols else pd.DataFrame(index=Xb.index), groups)
            r2s[s_], mtypes[s_] = fr_["r2_fixed_prediction"], fr_["model_type"]
    seq, prev = {}, r2s[()]
    for i, b in enumerate(order):
        cur = r2s[tuple(order[: i + 1])]; seq[b] = cur - prev; prev = cur
    lm = {b: 0.0 for b in order}; perms = list(itertools.permutations(order))
    for p in perms:
        acc = []
        for b in p:
            bef = tuple(x for x in order if x in acc); aft = tuple(x for x in order if x in acc + [b])
            lm[b] += (r2s[aft] - r2s[bef]) / len(perms); acc.append(b)
    return {"seq": seq, "lmg": lm, "full": r2s[tuple(order)], "null": r2s[()],
            "n_ols": sum(1 for v in mtypes.values() if str(v).startswith("OLS"))}


def _vp_boot(args):
    y, Xb, pats, draw = args
    idx = np.concatenate([np.where(pats == u)[0] for u in draw])
    copy = np.repeat(np.arange(len(draw)), [int((pats == u).sum()) for u in draw])
    g = pd.Series([f"{c}_{p}" for c, p in zip(copy, pats[idx])])  # a patient drawn twice = two clusters
    try:
        d = ext_decompose(y.iloc[idx].reset_index(drop=True), Xb.iloc[idx].reset_index(drop=True), g)
        return {**{f"seq_{k}": v for k, v in d["seq"].items()}, **{f"lmg_{k}": v for k, v in d["lmg"].items()}, "full": d["full"], "null": d["null"],
                "n_submodels_ols_fallback": d["n_ols"], "ok": True}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}:{str(e)[:100]}"}


def varpart(jobs: int) -> None:
    """Variance partition of logit(O_ext) per cohort with patient-bootstrap refit CIs (B=2000, refit=TRUE)."""
    det = pd.read_csv(OUT / "ext_observability.tsv", sep="\t", dtype={"patient_id": str})
    feats = pd.read_csv(OUT / "ext_features.tsv", sep="\t", dtype={"patient_id": str})
    feats = feats[feats.feature_extraction_status == "OK"]
    D = det.merge(feats.drop(columns=[c for c in ["cohort", "patient_id", "scan_id"] if c in feats]), on="lesion_id", how="left")
    rows, draws_all = [], []
    order = list(EXT_BLOCKS)
    for coh in COHORTS:
        Dc = D[D.cohort == coh].reset_index(drop=True)
        y = pd.Series(logit(Dc.O_ext.clip(1e-6, 1 - 1e-6).to_numpy())); Xb = ext_design(Dc); pats = Dc.patient_id.astype(str).to_numpy()
        pt = ext_decompose(y, Xb, pd.Series(pats))
        rng = seed_stream(f"stage7_varpart_boot_{coh}"); ups = np.unique(pats)
        draws = [ups[rng.integers(0, len(ups), len(ups))] for _ in range(BOOT_B)]
        with ProcessPoolExecutor(jobs) as ex:
            bd = pd.DataFrame(list(ex.map(_vp_boot, [(y, Xb, pats, dr) for dr in draws], chunksize=8)))
        bd["cohort"] = coh; draws_all.append(bd)
        okb = bd[bd.ok == True]  # noqa: E712
        nfail = int((bd.ok != True).sum())  # noqa: E712
        base = {"cohort": coh, "n_lesions": len(Dc), "n_patients": len(ups), "n_boot_ok": len(okb), "n_boot_failed": nfail,
                "n_draws_with_ols_fallback_submodel": int((okb.n_submodels_ols_fallback > 0).sum()), "refit": True}
        for b in order:
            lo, hi, _ = ci(okb[f"seq_{b}"].to_numpy(float))
            rows.append({**base, "block": b, "kind": "sequential (fixed order)", "estimate": pt["seq"][b], "ci_low": lo, "ci_high": hi})
            lo, hi, _ = ci(okb[f"lmg_{b}"].to_numpy(float))
            rows.append({**base, "block": b, "kind": "LMG", "estimate": pt["lmg"][b], "ci_low": lo, "ci_high": hi})
        for b1, b2 in itertools.combinations(order, 2):  # all block pairs (adjacent pairs keep their label)
            lab = "adjacent_difference" if order.index(b2) == order.index(b1) + 1 else "pairwise_difference"
            lo, hi, _ = ci((okb[f"seq_{b1}"] - okb[f"seq_{b2}"]).to_numpy(float))
            rows.append({**base, "block": f"{lab}:{b1}-{b2}", "kind": "sequential (fixed order)", "estimate": pt["seq"][b1] - pt["seq"][b2],
                         "ci_low": lo, "ci_high": hi})
            lo, hi, _ = ci((okb[f"lmg_{b1}"] - okb[f"lmg_{b2}"]).to_numpy(float))
            rows.append({**base, "block": f"{lab}:{b1}-{b2}", "kind": "LMG", "estimate": pt["lmg"][b1] - pt["lmg"][b2],
                         "ci_low": lo, "ci_high": hi})
        lo, hi, _ = ci(okb["full"].to_numpy(float))
        rows.append({**base, "block": "full_R2", "kind": "full", "estimate": pt["full"], "ci_low": lo, "ci_high": hi})
        rows.append({**base, "block": "null_R2", "kind": "null_model", "estimate": pt["null"], "refit": False,
                     "note": "R2 of the intercept-only MixedLM (fixed-effect prediction); block sums equal full_R2 - null_R2"})
        rows.append({**base, "block": "lmg_sum_minus_(full-null)_max_abs_over_draws", "kind": "check",
                     "estimate": float((okb[[f"lmg_{b}" for b in order]].sum(1) - (okb.full - okb.null)).abs().max()), "refit": False})
    write_tsv(OUT / "ext_variance_partition.tsv", rows)
    pd.concat(draws_all).to_csv(OUT / "ext_variance_partition_bootstrap_draws.tsv", sep="\t", index=False)
    print("varpart done")


def analyze(jobs: int = 16) -> None:
    import re
    import predictor as PR  # noqa: E402
    import varpart as VP  # noqa: E402
    det = pd.read_csv(OUT / "ext_detection_matrix.tsv", sep="\t")
    scn = pd.read_parquet(OUT / "ext_scan_level_all.parquet"); les = pd.read_parquet(OUT / "ext_lesion_level_all.parquet")
    st = pd.read_csv(PROJECT / "outputs/cohorts/ext_scan_table.tsv", sep="\t", dtype=str)
    st = st[st.cohort.isin(COHORTS) & (st.status == "OK")]
    pos = dict(zip(st.scan_id, st.patient_id))
    # ---------------- O_ext ----------------
    for f in FAMILIES3:
        det[f"d_{f}"] = det[[f"{f}|{k}" for k in range(5)]].sum(axis=1) / 5
    # exact multiples of 1/5 (integer count of detecting models / 5): no floating-point pseudo-ties
    det["k_ext"] = det[[f"{f}|{k}" for f, k in MODELS]].sum(axis=1) / 5; det["O_ext"] = (det["k_ext"] + 0.5) / 4
    ens = les[(les.rule == "hungarian") & les.system.isin([f"{f}_ens5@0.5" for f in FAMILIES3])].pivot_table(index="lesion_id", columns="system", values="detected")
    det["k_ext_sens_ensemble"] = det["lesion_id"].map(ens.sum(axis=1)); det["O_ext_sens_ensemble"] = (det["k_ext_sens_ensemble"] + 0.5) / 4
    det["low_obs_k_le1"] = (det["k_ext"] <= 1).astype(int)
    det.to_csv(OUT / "ext_observability.tsv", sep="\t", index=False)
    # ---------------- Table A ----------------
    perf, frocs, curves = [], [], []
    for coh in COHORTS:
        sids = set(st[st.cohort == coh].scan_id); pats = sorted(set(st[st.cohort == coh].patient_id))
        cb = ClusterBootstrap(pats, seed_stream(f"stage7_tableA_{coh}"), B=BOOT_B)
        sc = scn[scn.scan_id.isin(sids)]; lc = les[les.scan_id.isin(sids)]
        for sname in sorted(set(sc[sc.threshold == "binary"].system)):
            sd = sc[(sc.system == sname) & (sc.threshold == "binary")]
            ld = lc[(lc.system == sname) & (lc.threshold == "binary")] if not sname.startswith("model:") else None
            if ld is None:  # single models: point estimates only (from scan accounting)
                gtn, tp = sd.n_gt.sum(), sd.n_tp.sum()
                perf.append({"cohort": coh, "system": sname, "metric": "lesion_recall", "estimate": tp / gtn if gtn else np.nan, "n_lesions": int(gtn),
                             "table": "A_disease_specific (single model, point estimate only)"})
                perf.append({"cohort": coh, "system": sname, "metric": "fp_per_exam_strict", "estimate": sd.n_unmatched_pred.sum() / len(sd), "n_lesions": int(gtn),
                             "table": "A_disease_specific (single model, point estimate only)"})
                continue
            m = summarize(sd, ld, pos, cb, pats)
            for k, v in m.items():
                if isinstance(v, dict):
                    perf.append({"cohort": coh, "system": sname, "metric": k, **v, "n_lesions": m["n_lesions"], "n_patients": m["n_patients"],
                                 "n_exams": m["n_exams"], "refit": False, "table": "A_disease_specific"})
        for sname in [f"{f}_ens5" for f in FAMILIES3] + ["soft_ensemble15"]:
            sd = sc[(sc.system == sname) & (sc.threshold != "binary")]
            cur, cp = froc_table(sd, pos, pats, cb)
            cur["cohort"], cur["system"] = coh, sname; curves.append(cur)
            for k, v in cp.items():
                frocs.append({"cohort": coh, "system": sname, "metric": k, **v})
    # native-lesion-unit sensitivity: a native lesion is detected if any of its grid components
    # is detected; native lesions that vanish on the observer grid count as missed (ext_lesion_table mapping)
    el = pd.read_csv(PROJECT / "outputs/cohorts/ext_lesion_table.tsv", sep="\t", dtype=str)
    for coh in COHORTS:
        e = el[(el.cohort == coh) & ((coh != "BARTS_CRL") | (el.class_value == "3"))].reset_index(drop=True)
        cbn = ClusterBootstrap(e.patient_id.to_numpy(), seed_stream(f"stage7_native_unit_{coh}"), B=BOOT_B)
        for sname in ["bank_majority", "bank_union", "bank_intersection", "soft_ensemble15@0.5"] + [f"{f}_ens5@0.5" for f in FAMILIES3]:
            lv = les[(les.system == sname) & (les.threshold == "binary")].set_index(["scan_id", "gt_index"]).detected
            det_n = np.array([0 if s_ == "vanished" else int(any(lv.get((sc_, int(g)), 0) for g in str(gc).split(";") if g))
                              for s_, sc_, gc in zip(e.status, e.scan_id, e.grid_components)], dtype=float)
            lo, hi, nb = ci(cbn.run(lambda i, d_=det_n: d_[i].mean()))
            perf.append({"cohort": coh, "system": sname, "metric": "lesion_recall_native_unit_sensitivity", "estimate": float(det_n.mean()), "ci_low": lo,
                         "ci_high": hi, "n_boot_valid": nb, "n_lesions": len(e), "n_vanished_on_grid": int((e.status == "vanished").sum()),
                         "n_patients": e.patient_id.nunique(), "refit": False, "table": "A_disease_specific",
                         "note": "native 26-connected lesions; detected if any grid component detected; vanished on grid = missed"})
    write_tsv(OUT / "ext_detection_performance.tsv", perf)
    write_tsv(OUT / "ext_froc_curves.tsv", pd.concat(curves).to_dict("records")); write_tsv(OUT / "ext_froc_cpm.tsv", frocs)
    # Barts specificity / NPV / benign coverage
    bp = pd.read_csv(OUT / "barts_patient_level_raw.tsv", sep="\t", dtype={"patient_id": str})
    bst = pd.read_csv(PROJECT / "outputs/cohorts/barts_patient_status.tsv", sep="\t", dtype=str).set_index("patient_id")
    bp["malignant_present"] = bp.patient_id.map(bst["status"]).eq("malignant_present")
    flags = pd.read_csv(PROJECT / "outputs/cohorts/ext_scan_flags.tsv", sep="\t", dtype=str)
    outlier = set(flags[(flags.cohort == "BARTS_CRL") & (flags.outlier_spacing.str.lower() == "true")].patient_id)
    sys_names = [c.split("__")[1] for c in bp.columns if c.startswith("pos_any__")]
    spec_rows, ben_rows = [], []
    for subset, frame in [("all_220", bp), ("excluding_outlier_spacing", bp[~bp.patient_id.isin(outlier)])]:
        fr = frame.reset_index(drop=True)
        cbb = ClusterBootstrap(fr.patient_id.to_numpy(), seed_stream(f"stage7_barts_spec_{subset}"), B=BOOT_B)
        y = fr.malignant_present.to_numpy()
        for sname in sys_names:
            for rule in ["pos_nonbenign", "pos_any"]:
                p = fr[f"{rule}__{sname}"].astype(str).str.lower().eq("true").to_numpy()
                def spec(i): return float((~p[i] & ~y[i]).sum() / max(1, (~y[i]).sum()))
                def npv(i): return float((~p[i] & ~y[i]).sum() / (~p[i]).sum()) if (~p[i]).sum() else np.nan
                def sens(i): return float((p[i] & y[i]).sum() / max(1, y[i].sum()))
                row = {"subset": subset, "system": sname, "positivity_rule": rule, "n_patients": len(fr), "n_no_malignant": int((~y).sum()),
                       "n_malignant": int(y.sum()), "n_test_negative": int((~p).sum()), "refit": False}
                for nm, fn in [("specificity", spec), ("npv", npv), ("patient_sensitivity", sens)]:
                    lo, hi, nb = ci(cbb.run(fn)); row.update({nm: fn(np.arange(len(fr))), f"{nm}_ci_low": lo, f"{nm}_ci_high": hi})
                spec_rows.append(row)
        if subset == "all_220":
            for sname in sys_names:
                cov = fr[f"n_benign_covered__{sname}"].astype(int).to_numpy(); nbn = fr["n_benign_grid"].astype(int).to_numpy()
                lo, hi, nb = ci(cbb.run(lambda i: cov[i].sum() / max(1, nbn[i].sum())))
                ben_rows.append({"system": sname, "n_benign_grid_lesions": int(nbn.sum()), "n_benign_covered": int(cov.sum()),
                                 "fraction_benign_covered": cov.sum() / max(1, nbn.sum()), "ci_low": lo, "ci_high": hi,
                                 "definition": "benign lesion overlapped by a predicted component under the primary rule (2 mm dilation, >=10 mm3, Hungarian)",
                                 "refit": False})
    write_tsv(OUT / "barts_specificity_npv.tsv", spec_rows); write_tsv(OUT / "barts_benign_fp.tsv", ben_rows)
    # ---------------- Table B ----------------
    feats = pd.read_csv(OUT / "ext_features.tsv", sep="\t", dtype={"patient_id": str})
    feats = feats[feats.feature_extraction_status == "OK"]
    D = det.merge(feats.drop(columns=[c for c in ["cohort", "patient_id", "scan_id"] if c in feats]), on="lesion_id", how="left")
    tb, dets, lofo = [], [], []
    for coh in COHORTS:
        Dc = D[D.cohort == coh].reset_index(drop=True)
        cb = ClusterBootstrap(Dc.patient_id.astype(str).to_numpy(), seed_stream(f"stage7_tableB_{coh}"), B=BOOT_B)
        O, k = Dc.O_ext.to_numpy(), Dc.k_ext.to_numpy()
        for nm, est, fn in [("mean_O_ext", O.mean(), lambda i: O[i].mean()), ("frac_k_ext_eq0", (k == 0).mean(), lambda i: (k[i] == 0).mean()),
                            ("frac_k_ext_lt3", (k < 3).mean(), lambda i: (k[i] < 3).mean()), ("frac_low_obs_k_le1", (k <= 1).mean(), lambda i: (k[i] <= 1).mean())]:
            lo, hi, nb = ci(cb.run(fn))
            tb.append({"cohort": coh, "statistic": nm, "estimate": float(est), "ci_low": lo, "ci_high": hi, "n_lesions": len(Dc), "n_patients": Dc.patient_id.nunique(),
                       "table": "B_concept_transport", "refit": False})
        Os = Dc.O_ext_sens_ensemble.to_numpy()
        lo, hi, nb = ci(cb.run(lambda i: spearmanr(O[i], Os[i]).statistic))
        tb.append({"cohort": coh, "statistic": "spearman_O_ext_main_vs_ensemble_sensitivity", "estimate": float(spearmanr(O, Os).statistic), "ci_low": lo, "ci_high": hi,
                   "n_lesions": len(Dc), "table": "B_concept_transport", "refit": False})
        for fx in ["lesion_log10_volume_mm3", "lesion_cnr_proxy", "distance_to_liver_capsule_mm", "lesion_surface_to_volume"]:
            x = Dc[fx].to_numpy(float)
            lo, hi, nb = ci(cb.run(lambda i, x=x: spearmanr(x[i], O[i], nan_policy="omit").statistic))
            dets.append({"cohort": coh, "feature": fx, "spearman_vs_O_ext": float(spearmanr(x, O, nan_policy="omit").statistic), "ci_low": lo, "ci_high": hi,
                         "n": int(np.isfinite(x).sum()), "refit": False})
        Dc["y"] = logit(Dc.O_ext.clip(1e-6, 1 - 1e-6))
        for r in mixed_coefs(Dc, "y", ["lesion_log10_volume_mm3", "lesion_cnr_proxy", "distance_to_liver_capsule_mm", "lesion_surface_to_volume"],
                             f"stage7_mixed_boot_{coh}", jobs):
            dets.append({"cohort": coh, "feature": r["term"], "analysis": "mixed model logit(O_ext), standardised predictors, (1|patient)", **r})
        # variance partition (with bootstrap refit CIs): see varpart() / --varpart
        # LOFO
        for f in FAMILIES3:
            Ol = ((Dc[[f"{g}|{k}" for g in FAMILIES3 if g != f for k in range(5)]].sum(axis=1) / 5 + 0.5) / 3).to_numpy()
            lo, hi, nb = ci(cb.run(lambda i, Ol=Ol: spearmanr(O[i], Ol[i]).statistic))
            lofo.append({"cohort": coh, "left_out_family": f, "spearman_O_ext_vs_lofo": float(spearmanr(O, Ol).statistic), "ci_low": lo, "ci_high": hi,
                         "note": "development cohort uses one model per family and integer k; external uses the 5-fold expectation", "refit": False})
    write_tsv(OUT / "ext_concept_transport.tsv", tb); write_tsv(OUT / "ext_determinants.tsv", dets)
    write_tsv(OUT / "ext_lofo.tsv", lofo)
    # transport model
    v9 = pd.read_csv(OUT / "tcia_tsliver_features.tsv", sep="\t", dtype={"patient_id": str})
    v9 = v9[v9.feature_extraction_status == "OK"].reset_index(drop=True)
    from common import PROJECT  # noqa: E402
    obs = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet").set_index("lesion_id").loc[v9.lesion_id]
    fF, cF = PR.feature_sets()["full"]
    tf = [f for f in fF if re.match(TRANSPORT_RX, f)]
    assert not any(re.search(r"vessel|acq_|scan_|gt_component", f) for f in tf), tf
    tc = [c for c in cF if c in tf]
    size_f = PR.feature_sets()["size"][0]
    yc = obs["low_observability_bottom20"].astype(bool).astype(int).to_numpy(); yr = obs["O_det"].to_numpy(float)
    fid = PR.fold_of(v9.lesion_id)  # each lesion keeps its cohort fold (508 of the 510 lesions have TotalSegmentator-liver features)
    res = {}
    for nm, ff, cc in [("transport_full", tf, tc), ("transport_size_only", size_f, [])]:
        oc = PR.fit_cv(v9, yc, ff, cc, "classification", fold_ids=fid, importance=False, return_models=True)
        orr = PR.fit_cv(v9, yr, ff, cc, "regression", fold_ids=fid, importance=False, return_models=True)
        res[nm] = (oc, orr, ff, cc)
    tp = []
    cbt = ClusterBootstrap(v9.patient_id.astype(str).to_numpy(), seed_stream("stage7_transport_tcia"), B=BOOT_B)
    for nm, (oc, orr, ff, cc) in res.items():
        for key, est, fn in [("auroc", auroc(yc, oc["oof"]), lambda i, p=oc["oof"]: auroc(yc[i], p[i])),
                             ("auprc", average_precision_score(yc, oc["oof"]), lambda i, p=oc["oof"]: average_precision_score(yc[i], p[i]) if yc[i].sum() else np.nan),
                             ("r2", r2_score(yr, orr["oof"]), lambda i, p=orr["oof"]: r2_score(yr[i], p[i])),
                             ("spearman", spearmanr(yr, orr["oof"]).statistic, lambda i, p=orr["oof"]: spearmanr(yr[i], p[i]).statistic),
                             ("rmse", rmse(yr, orr["oof"]), lambda i, p=orr["oof"]: rmse(yr[i], p[i])),
                             ("citl_observed_minus_mean_pred", yc.mean() - oc["oof"].mean(), lambda i, p=oc["oof"]: yc[i].mean() - p[i].mean()),
                             ("regression_mean_pred_minus_observed", orr["oof"].mean() - yr.mean(), lambda i, p=orr["oof"]: p[i].mean() - yr[i].mean())]:
            lo, hi, nb = ci(cbt.run(fn))
            tp.append({"cohort": "TCIA_CRLM (OOF, TotalSegmentator-liver features)", "model": nm, "metric": key, "estimate": est, "ci_low": lo, "ci_high": hi,
                       "n_lesions": len(v9), "n_features": len(ff), "refit": False, "model_fit": FIT_NOTE})
    (ocf, orf, _, _), (ocs, ors, _, _) = res["transport_full"], res["transport_size_only"]
    for key, est, fn, dl in [("auroc", auroc(yc, ocf["oof"]) - auroc(yc, ocs["oof"]), lambda i: auroc(yc[i], ocf["oof"][i]) - auroc(yc[i], ocs["oof"][i]),
                              delong_two(yc, ocf["oof"], ocs["oof"])[2]),
                             ("spearman", spearmanr(yr, orf["oof"]).statistic - spearmanr(yr, ors["oof"]).statistic,
                              lambda i: spearmanr(yr[i], orf["oof"][i]).statistic - spearmanr(yr[i], ors["oof"][i]).statistic, np.nan),
                             ("r2", r2_score(yr, orf["oof"]) - r2_score(yr, ors["oof"]), lambda i: r2_score(yr[i], orf["oof"][i]) - r2_score(yr[i], ors["oof"][i]), np.nan),
                             ("rmse", rmse(yr, orf["oof"]) - rmse(yr, ors["oof"]), lambda i: rmse(yr[i], orf["oof"][i]) - rmse(yr[i], ors["oof"][i]), np.nan)]:
        vals = cbt.run(fn); lo, hi, nb = ci(vals)
        tp.append({"cohort": "TCIA_CRLM (OOF, TotalSegmentator-liver features)", "model": "full_minus_size_only", "metric": key, "estimate": float(est),
                   "ci_low": lo, "ci_high": hi, "boot_p": boot_p_two_sided(vals), "delong_p": dl, "n_lesions": len(v9), "refit": False, "model_fit": FIT_NOTE})
    for coh in COHORTS:
        Dc = D[(D.cohort == coh)].reset_index(drop=True)
        ok = Dc[tf].notna().any(axis=1).to_numpy()
        Dc = Dc[ok].reset_index(drop=True)
        cbx = ClusterBootstrap(Dc.patient_id.astype(str).to_numpy(), seed_stream(f"stage7_transport_{coh}"), B=BOOT_B)
        ye, Oe = Dc.low_obs_k_le1.to_numpy(), Dc.O_ext.to_numpy()
        preds = {}
        for nm, (oc, orr, ff, cc) in res.items():
            Xe = PR.prepare_X(Dc, ff)
            pc = np.mean([m.predict_proba(Xe)[:, 1] for m in oc["models"]], axis=0); pr = np.mean([m.predict(Xe) for m in orr["models"]], axis=0)
            preds[nm] = (pc, pr)
            for key, est, fn in [("auroc", auroc(ye, pc), lambda i, p=pc: auroc(ye[i], p[i])),
                                 ("auprc", average_precision_score(ye, pc), lambda i, p=pc: average_precision_score(ye[i], p[i]) if ye[i].sum() else np.nan),
                                 ("r2", r2_score(Oe, pr), lambda i, p=pr: r2_score(Oe[i], p[i])),
                                 ("spearman", spearmanr(Oe, pr).statistic, lambda i, p=pr: spearmanr(Oe[i], p[i]).statistic),
                                 ("rmse", rmse(Oe, pr), lambda i, p=pr: rmse(Oe[i], p[i])),
                                 ("citl_observed_minus_mean_pred", ye.mean() - pc.mean(), lambda i, p=pc: ye[i].mean() - p[i].mean()),
                                 ("regression_mean_pred_minus_observed", pr.mean() - Oe.mean(), lambda i, p=pr: p[i].mean() - Oe[i].mean())]:
                lo, hi, nb = ci(cbx.run(fn))
                tp.append({"cohort": coh, "model": nm, "metric": key, "estimate": float(est), "ci_low": lo, "ci_high": hi, "n_lesions": len(Dc),
                           "n_low_obs": int(ye.sum()), "refit": False, "note": "TCIA-fitted 5 fold models averaged; external labels from O_ext (k_ext<=1)"})
        (pf, rf), (ps, rs) = preds["transport_full"], preds["transport_size_only"]
        for key, fn in [("auroc", lambda i: auroc(ye[i], pf[i]) - auroc(ye[i], ps[i])), ("spearman", lambda i: spearmanr(Oe[i], rf[i]).statistic - spearmanr(Oe[i], rs[i]).statistic),
                        ("r2", lambda i: r2_score(Oe[i], rf[i]) - r2_score(Oe[i], rs[i])), ("rmse", lambda i: rmse(Oe[i], rf[i]) - rmse(Oe[i], rs[i]))]:
            vals = cbx.run(fn); lo, hi, nb = ci(vals)
            tp.append({"cohort": coh, "model": "full_minus_size_only", "metric": key, "estimate": float(fn(np.arange(len(Dc)))), "ci_low": lo, "ci_high": hi,
                       "boot_p": boot_p_two_sided(vals), "delong_p": delong_two(ye, pf, ps)[2] if key == "auroc" else np.nan, "n_lesions": len(Dc), "refit": False})
        if coh == "BARTS_CRL":  # by hospital
            acq = pd.read_csv(PROJECT / "outputs/cohorts/acquisition_per_scan_barts.tsv", sep="\t", dtype=str).set_index("patient_id")
            hos = Dc.patient_id.map(acq["hospital"]).to_numpy()
            for h in sorted(set(hos)):
                m = hos == h
                if 0 < ye[m].sum() < m.sum():
                    cbh = ClusterBootstrap(Dc.patient_id.to_numpy()[m], seed_stream(f"stage7_barts_hosp_{h}"), B=BOOT_B)
                    lo, hi, nb = ci(cbh.run(lambda i, m=m: auroc(ye[m][i], pf[m][i])))
                    est = auroc(ye[m], pf[m])
                else:
                    lo = hi = est = np.nan
                tp.append({"cohort": f"BARTS_CRL[{h}]", "model": "transport_full", "metric": "auroc", "estimate": est, "ci_low": lo, "ci_high": hi,
                           "n_lesions": int(m.sum()), "n_patients": int(len(set(Dc.patient_id.to_numpy()[m]))), "n_low_obs": int(ye[m].sum()), "refit": False,
                           "analysis_type": "exploratory (cross-centre)"})
    write_tsv(OUT / "ext_transport_model_perf.tsv", tp)
    write_tsv(OUT / "ext_transport_features.tsv", [{"feature": f, "categorical": f in tc} for f in tf])
    # ---------------- Barts acquisition ----------------
    acq = pd.read_csv(PROJECT / "outputs/cohorts/acquisition_per_scan_barts.tsv", sep="\t", dtype=str)
    acq["ir_class"] = np.where(acq.ir_inferred_from_kernel.str.startswith("IR_yes"), "IR", np.where(acq.ir_inferred_from_kernel.str.contains("FBP"), "FBP", "not_determinable"))
    ct = acq.groupby(["hospital", "vendor", "kernel", "ir_class", "thickness"]).size().reset_index(name="n_scans")
    write_tsv(OUT / "barts_acq_crosstab.tsv", ct.to_dict("records"))
    Db = D[D.cohort == "BARTS_CRL"].merge(acq[["patient_id", "hospital", "vendor", "kernel", "ir_class", "thickness"]], on="patient_id", how="left")
    Db["y"] = logit(Db.O_ext.clip(1e-6, 1 - 1e-6))
    Db["subcap"] = Db["subcapsular_lt5mm"].astype(str).str.lower().isin(["true", "1", "1.0"]).astype(float)
    ident, assoc = [], []
    contrasts = [("IR_vs_FBP_within_SIEMENS", Db[(Db.vendor == "SIEMENS") & Db.ir_class.isin(["IR", "FBP"])], "ir_class", "IR")]
    for vend in sorted(Db.vendor.dropna().unique()):
        sub = Db[Db.vendor == vend]
        th = sorted(sub.thickness.dropna().unique())
        if len(th) >= 2:
            ref = th[0]
            for t_ in th[1:]:
                contrasts.append((f"thickness_{t_}_vs_{ref}_within_{vend}", sub[sub.thickness.isin([ref, t_])], "thickness", t_))
    for nm, sub, var, lvl in contrasts:
        sub = sub.dropna(subset=["y", "lesion_log10_volume_mm3", "lesion_cnr_proxy"]).copy()
        sub["x"] = (sub[var] == lvl).astype(float)
        within_h = sub.groupby("hospital")["x"].nunique()
        identifiable = bool((within_h > 1).any()) or sub.hospital.nunique() == 1
        kern_alias = bool(sub.groupby("kernel")["x"].nunique().max() == 1 and sub.groupby("x")["kernel"].nunique().max() == 1)
        # estimability of the fixed effects (mathematical): full column rank of the fixed-effect design, residual df >= 1,
        # and >= 2 patients for the random-intercept variance
        Xd = np.column_stack([np.ones(len(sub)), sub.x, sub.lesion_log10_volume_mm3.astype(float), sub.lesion_cnr_proxy.astype(float), sub.subcap])
        rank_x = int(np.linalg.matrix_rank(Xd)) if len(sub) else 0
        estimable = bool(sub.x.nunique() == 2 and rank_x == Xd.shape[1] and len(sub) - Xd.shape[1] >= 1 and sub.patient_id.nunique() >= 2)
        ident.append({"contrast": nm, "n_lesions": len(sub), "n_patients": sub.patient_id.nunique(), "levels": f"{var}={lvl} vs other",
                      "n_patients_level": int(sub[sub.x == 1].patient_id.nunique()), "n_patients_reference": int(sub[sub.x == 0].patient_id.nunique()),
                      "hospitals": "; ".join(f"{h}:{int(g.x.sum())}/{len(g)}" for h, g in sub.groupby("hospital")),
                      "identifiable_given_hospital": identifiable, "aliased_with_kernel": kern_alias,
                      "design_rank": rank_x, "n_fixed_effects": int(Xd.shape[1]), "estimable_fixed_effects": estimable,
                      "rule": "identifiable if the contrast varies within at least one hospital (not completely aliased with hospital); "
                              "estimable if the fixed-effect design (intercept, contrast, log volume, CNR, subcapsular) has full column rank, "
                              "n_lesions - n_fixed_effects >= 1 and >= 2 patients; fitted only if identifiable and estimable"})
        if identifiable and estimable:
            try:
                form = "y ~ x + lesion_log10_volume_mm3 + lesion_cnr_proxy + subcap"
                f, meta = fit_mixed(form, sub)
                ci_ = f.conf_int()
                npl, npr = int(sub[sub.x == 1].patient_id.nunique()), int(sub[sub.x == 0].patient_id.nunique())
                if min(npl, npr) >= 2:
                    bt = boot_mixed(form, sub[["patient_id", "y", "x", "lesion_log10_volume_mm3", "lesion_cnr_proxy", "subcap"]].reset_index(drop=True),
                                    ["x"], f"stage7_acq_boot_{nm}", jobs)["x"]
                else:  # one patient in a level: a single cluster carries no between-patient information; the patient bootstrap is degenerate
                    bt = {"boot_ci_low": np.nan, "boot_ci_high": np.nan, "n_boot_ok": 0, "n_boot_failed": np.nan,
                          "boot_note": f"not estimable: a contrast level has a single patient (level {npl}, reference {npr})"}
                bt.setdefault("boot_note", "conditional on resamples containing both levels (resamples without one level are unfittable and dropped)")
                row = {"contrast": nm, "coef": float(f.params["x"]), "ci_low": float(ci_.loc["x", 0]), "ci_high": float(ci_.loc["x", 1]),
                       "interval_type": "ci_low/ci_high: Wald (model-based); boot_ci: patient-bootstrap refit (B=2000)", **bt, "refit": bool(min(npl, npr) >= 2),
                       "p_value": float(f.pvalues["x"]), "n_lesions": len(sub), "n_patients": sub.patient_id.nunique(),
                       "n_patients_level": int(sub[sub.x == 1].patient_id.nunique()), "n_patients_reference": int(sub[sub.x == 0].patient_id.nunique()),
                       **meta, "analysis_type": "exploratory"}
                if sub.hospital.nunique() > 1:  # sensitivity: hospital fixed effect
                    fh, mh = fit_mixed(form + " + C(hospital)", sub)
                    ch = fh.conf_int()
                    row.update({"coef_hospital_fe": float(fh.params["x"]), "ci_low_hospital_fe": float(ch.loc["x", 0]),
                                "ci_high_hospital_fe": float(ch.loc["x", 1]), "model_hospital_fe": mh["model"]})
                assoc.append(row)
            except Exception as e:  # noqa: BLE001
                assoc.append({"contrast": nm, "model": f"failed:{type(e).__name__}", "analysis_type": "exploratory"})
    if assoc:
        q = bh_fdr([a.get("p_value", np.nan) for a in assoc])
        for a, qq in zip(assoc, q):
            a["bh_fdr_q"] = float(qq) if np.isfinite(qq) else np.nan
    write_tsv(OUT / "barts_acq_identifiability.tsv", ident); write_tsv(OUT / "barts_acq_association.tsv", assoc if assoc else [{"contrast": "none identifiable"}])
    write_tsv(OUT / "barts_by_hospital.tsv", [r for r in tp if str(r["cohort"]).startswith("BARTS_CRL[")])
    write_json(OUT / "external_summary.json", {"created_at": now_utc(), "n_lesions": det.groupby("cohort").size().to_dict(),
                                              "n_scans": st.groupby("cohort").size().to_dict(), "transport_features": len(tf)})
    print("analyze done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--varpart", action="store_true", help="variance partition with bootstrap refit CIs")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    if a.compute:
        compute(a.jobs)
    if a.analyze:
        analyze(a.jobs)
    if a.varpart:
        varpart(a.jobs)


if __name__ == "__main__":
    main()

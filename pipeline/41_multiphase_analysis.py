#!/usr/bin/env python3
"""Multiphase analysis (four-phase cohort MCT-LTDiag, CRLM, 102 cases x 4 phases NC, AP, PVP, DP; PVP-anchored registered
masks) under condition A (lesion features scored with the lesion-feature model, 40_multiphase_scoring.py), B (the 15
portal-venous ensemble models unchanged, 38_multiphase_inference.py), C1 (phase-specific observers initialised from the
development-cohort weights) and C2 (phase-specific, random initialisation; both 32_train_observer_nested.py).

--compute : per case: map the 265 lesions (native PVP components >=5 voxels and >=50 mm3) to the observer grid;
            per phase and condition: detection by each observer (primary rule) -> k, O=(k+0.5)/4 (B: fold-expectation as in
            the external cohorts; C: each case's OOF fold model per family), continuous score = mean over families of the
            maximum probability inside the lesion (B: averaged over the 5 fold models); per-phase detection performance.
--analyze : within-lesion differences from the PVP phase, best phase with ties, gain at the best phase against a
            within-lesion permutation null, subgroups, registration-quality strata and mixed models.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import BOOT_B, FAMILIES3, PROJECT, now_utc, seed_stream, write_json, write_tsv  # noqa: E402
from detection_eval import THRESHOLDS, eval_scan, froc_table, summarize  # noqa: E402
from infer import load_prob  # noqa: E402
from labels import detect_scan  # noqa: E402
from lesion_map import id_map_to_grid, map_lesions, native_components  # noqa: E402
from preprocess import PreprocParams  # noqa: E402
from stats import ClusterBootstrap, bh_fdr, boot_p_two_sided, ci  # noqa: E402

OUT = PROJECT / "outputs/multiphase"
SRC = OUT  # B/C inputs of --analyze
A_FILE = None  # condition A source (default: outputs/multiphase/condition_A_phase_observability.parquet)
PHASES = ["nc", "art", "pvp", "delay"]
NONPVP = ["nc", "art", "delay"]


def case_task(args):
    case, fold = args
    nat = PROJECT / f"data_processed/master_native/MCT_LTDiag/{case}"
    img = sitk.ReadImage(str(nat / "pvp.nii.gz")); tum = sitk.ReadImage(str(nat / "tumor_mask_pvp.nii.gz")); liv = sitk.ReadImage(str(nat / "liver_mask_pvp.nii.gz"))
    nid, nn = native_components(tum)
    vox = float(np.prod(tum.GetSpacing()))
    # reference geometry = the tumour mask itself (exactly as preprocess.process_case resamples it in
    # 37_prepare_multiphase_inputs.py; the PVP image header differs by a tiny spacing amount in some cases)
    gid = sitk.GetArrayFromImage(id_map_to_grid(nid, tum, liv, PreprocParams())).astype(np.int32)
    gt = gid > 0
    gl, ng = cc3d.connected_components(gt.astype(np.uint8), connectivity=26, return_N=True)
    nvox = np.bincount(nid.reshape(-1), minlength=nn + 1)
    lmap = []
    for i in range(1, nn + 1):
        if nvox[i] < 5 or nvox[i] * vox < 50:
            continue
        labs = gl[gid == i]; labs = labs[labs > 0]
        u, c = np.unique(labs, return_counts=True)
        main = int(u[np.argmax(c)]) if len(u) else 0
        lmap.append({"lesion_id": f"MCT_LTDiag:{case}:cc{i:04d}", "patient_id": case, "native_index": i, "native_voxels": int(nvox[i]),
                     "grid_components": ";".join(map(str, u)), "main_component": main,
                     "status": "vanished" if main == 0 else ("split" if len(u) > 1 else "mapped")})
    mains = pd.Series([m["main_component"] for m in lmap if m["main_component"]]).value_counts()
    for m in lmap:
        if m["main_component"] and mains.get(m["main_component"], 0) > 1:
            m["status"] = "merged"
    rows, srows, lrows = [], [], []
    for ph in PHASES:
        pin = PROJECT / f"data_processed/mct_phase_input/{case}/{ph}/tumor_mask.nii.gz"
        timg = sitk.ReadImage(str(pin))
        assert np.array_equal(sitk.GetArrayFromImage(timg) > 0, gt), f"phase mask differs {case} {ph}"
        sx = timg.GetSpacing(); sp = (sx[2], sx[1], sx[0])
        # condition B
        bp = {(f, k): load_prob(PROJECT / f"raw_outputs/multiphase/B/{f}/fold_{k}/{ph}/{case}.npz") for f in FAMILIES3 for k in range(5)}
        bb = {(f, k): sitk.GetArrayFromImage(sitk.ReadImage(str(PROJECT / f"raw_outputs/multiphase/B/{f}/fold_{k}/{ph}/{case}.nii.gz"))) > 0 for f in FAMILIES3 for k in range(5)}
        # conditions C1/C2 (OOF fold of this case)
        cp, cbn = {}, {}
        for C in ["C1", "C2"]:
            for f in FAMILIES3:
                d = PROJECT / f"raw_outputs/multiphase/{C}/{ph}/{f}/fold_{fold}"
                cp[(C, f)] = load_prob(d / f"prob/{case}_{ph}.npz")
                cbn[(C, f)] = sitk.GetArrayFromImage(sitk.ReadImage(str(d / f"bin/{case}_{ph}.nii.gz"))) > 0
        preds = {**{f"B|{f}|{k}": bb[(f, k)] for f in FAMILIES3 for k in range(5)}, **{f"{C}|{f}": cbn[(C, f)] for C in ["C1", "C2"] for f in FAMILIES3}}
        _, _, res, _ = detect_scan(gt, sp, preds, compute_seg=False, gt_labels=gl.astype(np.int32), n_gt=int(ng)) if ng else (None, 0, {}, {})
        for m in lmap:
            g = m["main_component"]
            base = {"lesion_id": m["lesion_id"], "patient_id": case, "phase": ph, "map_status": m["status"]}
            if not g:
                for cond in ["B", "C1", "C2"]:
                    rows.append({**base, "condition": cond, "k": 0.0, "O": 0.125, "cont_score": np.nan, "note": "vanished on grid: not detectable"})
                continue
            msk = gl == g
            dB = {f: np.mean([res[f"B|{f}|{k}"][g]["detected"] for k in range(5)]) for f in FAMILIES3}
            kB = float(sum(dB.values()))
            contB = float(np.mean([np.mean([bp[(f, k)][msk].max() for k in range(5)]) for f in FAMILIES3]))
            rows.append({**base, "condition": "B", "k": kB, "O": (kB + 0.5) / 4, "cont_score": contB, **{f"d_{f}": dB[f] for f in FAMILIES3}})
            for C in ["C1", "C2"]:
                kc = float(sum(res[f"{C}|{f}"][g]["detected"] for f in FAMILIES3))
                rows.append({**base, "condition": C, "k": kc, "O": (kc + 0.5) / 4, "cont_score": float(np.mean([cp[(C, f)][msk].max() for f in FAMILIES3])),
                             **{f"d_{f}": float(res[f"{C}|{f}"][g]["detected"]) for f in FAMILIES3}})
        # per-phase detection systems (all grid GT components)
        sysb = {**{f"B:{f}_ens5@0.5": np.mean([bp[(f, k)] for k in range(5)], axis=0) >= 0.5 for f in FAMILIES3},
                **{f"{C}:{f}@0.5": cbn[(C, f)] for C in ["C1", "C2"] for f in FAMILIES3}}
        sysp = {**{f"B:{f}_ens5": np.mean([bp[(f, k)] for k in range(5)], axis=0) for f in FAMILIES3},
                **{f"{C}:{f}": cp[(C, f)] for C in ["C1", "C2"] for f in FAMILIES3}}
        l1, s1 = eval_scan(gt, sp, sysb, None, rules=("hungarian",))
        l2, s2 = eval_scan(gt, sp, sysp, THRESHOLDS, rules=("hungarian",))
        for r in s1 + s2:
            r.update({"scan_id": f"{case}_{ph}", "patient_id": case, "phase": ph})
        for r in l1 + l2:
            r.update({"scan_id": f"{case}_{ph}", "patient_id": case, "phase": ph})
        srows += s1 + s2; lrows += l1 + l2
    return lmap, rows, srows, lrows


def compute(jobs: int) -> None:
    folds = pd.read_csv(PROJECT / "data_processed/mct_phase_input/mct_phase_5fold.tsv", sep="\t", dtype={"patient_id": str})
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(case_task, list(zip(folds.patient_id, folds.fold.astype(int))), chunksize=1))
    OUT.mkdir(parents=True, exist_ok=True)
    write_tsv(OUT / "mct_lesion_map.tsv", [x for a, _, _, _ in res for x in a])
    pd.DataFrame([x for _, b, _, _ in res for x in b]).to_csv(OUT / "phase_observability_long_BC.tsv", sep="\t", index=False)
    pd.DataFrame([x for _, _, c, _ in res for x in c]).to_parquet(OUT / "phase_scan_level_all.parquet", index=False)
    pd.DataFrame([x for _, _, _, d in res for x in d]).to_parquet(OUT / "phase_lesion_level_all.parquet", index=False)
    print("compute done")


def fit_mixed(form: str, d: pd.DataFrame):
    """MixedLM (ML) with lbfgs if converged, else powell if converged, else GLM with patient-clustered SE; all four optimisers
    are fitted and, if that fit is not the maximum finite log-likelihood, the maximum-llf fit is used and flagged.
    Same logic as 36_external_analysis.fit_mixed. Returns (result, meta)."""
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
    if plan is None:
        g = smf.glm(form, d, family=sm.families.Gaussian()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["patient_id"])[0]})
        return g, {"model": "GLM_cluster", "plan_rule_choice": "GLM_cluster", "plan_choice_is_max_llf": np.nan}
    best = max(fits, key=lambda m: fits[m].llf)
    ok = bool(fits[plan].llf >= fits[best].llf - 1e-4)
    use = plan if ok else best
    return fits[use], {"model": f"MixedLM_{use}" + ("" if ok else "_maxllf"), "plan_rule_choice": f"MixedLM_{plan}", "plan_choice_is_max_llf": ok,
                       "llf_plan_choice": float(fits[plan].llf), "llf_max": float(fits[best].llf), "argmax_optimizer": best}


def _slope_boot(args):
    """One patient-bootstrap refit of a registration-quality model (a patient drawn twice = two clusters)."""
    d, form, draw = args
    pid = d["patient_id"].astype(str).to_numpy()
    idx = np.concatenate([np.where(pid == u)[0] for u in draw])
    copy = np.repeat(np.arange(len(draw)), [int((pid == u).sum()) for u in draw])
    b = d.iloc[idx].reset_index(drop=True)
    b["patient_id"] = [f"{c}_{p}" for c, p in zip(copy, pid[idx])]
    try:
        f, meta = fit_mixed(form, b)
        return float(f.params["dice"]), meta["model"]
    except Exception:  # noqa: BLE001
        return None


def slope_boot(form: str, d: pd.DataFrame, stream: str, jobs: int) -> dict:
    """Patient-cluster percentile bootstrap with the model refitted in each resample (B=2000, refit=TRUE)."""
    rng = seed_stream(stream); ups = np.unique(d["patient_id"].astype(str))
    draws = [ups[rng.integers(0, len(ups), len(ups))] for _ in range(BOOT_B)]
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(_slope_boot, [(d, form, dr) for dr in draws], chunksize=8))
    ok = [r for r in res if r is not None]
    lo, hi, nb = ci(np.array([r[0] for r in ok], dtype=float))
    return {"boot_ci_low": lo, "boot_ci_high": hi, "n_boot_ok": nb, "n_boot_failed": BOOT_B - len(ok),
            "n_boot_glm_fallback": int(sum(r[1] == "GLM_cluster" for r in ok)), "boot_seed_stream": stream}


def best_stats(W: pd.DataFrame) -> dict:
    """W: lesions x phases O matrix."""
    A = W[PHASES].to_numpy(float)
    mx = A.max(1, keepdims=True); is_max = np.isclose(A, mx)
    n_max = is_max.sum(1)
    out = {}
    for j, ph in enumerate(PHASES):
        out[f"strict_best_{ph}"] = float(((n_max == 1) & is_max[:, j]).mean())
        out[f"tie_inclusive_best_{ph}"] = float(is_max[:, j].mean())
    out["all_four_tied"] = float((n_max == 4).mean())
    jp = PHASES.index("pvp")
    out["pvp_strict_best"] = float(((n_max == 1) & is_max[:, jp]).mean())
    out["pvp_tied_best"] = float(((n_max > 1) & is_max[:, jp]).mean())
    out["pvp_not_best"] = float((~is_max[:, jp]).mean())
    out["mean_lift_max_minus_pvp"] = float((A.max(1) - A[:, jp]).mean())
    return out


def analyze(jobs: int = 12) -> None:
    L = pd.read_csv(SRC / "phase_observability_long_BC.tsv", sep="\t", dtype={"patient_id": str})
    A = pd.read_parquet(A_FILE or PROJECT / "outputs/multiphase/condition_A_phase_observability.parquet")
    A = A[A.diagnosis_type == "CRLM"].copy()
    A["patient_id"] = A["lesion_id"].str.split(":").str[1]  # the stored patient_id column is a float-mangled id
    LA = pd.DataFrame({"condition": "A", "lesion_id": A.lesion_id, "patient_id": A.patient_id, "phase": A.phase, "k": np.nan,
                       "O": A.predicted_observability.astype(float), "cont_score": np.nan, "map_status": "lesion_feature_model"})
    long = pd.concat([LA, L[["condition", "lesion_id", "patient_id", "phase", "k", "O", "cont_score", "map_status"]]], ignore_index=True)
    long.to_csv(OUT / "phase_observability_long.tsv", sep="\t", index=False)
    pv = A[A.phase == "pvp"].drop_duplicates("lesion_id").set_index("lesion_id")
    low_cnr = set(pv.index[pd.to_numeric(pv.lesion_cnr_proxy, errors="coerce") <= pd.to_numeric(pv.lesion_cnr_proxy, errors="coerce").quantile(0.33)])
    ge10 = set(pv.index[pd.to_numeric(pv.lesion_long_axis_bbox_mm, errors="coerce") >= 10.0])
    regq = pd.read_csv(PROJECT / "outputs/cohorts/mct_registration_qc.tsv", sep="\t", dtype={"patient_id": str})
    contrasts, bests, conts, nulls, regs, doms, subs = [], [], [], [], [], [], []
    for cond in ["A", "B", "C1", "C2"]:
        W = long[long.condition == cond].pivot_table(index=["lesion_id", "patient_id"], columns="phase", values="O").reset_index()
        Wc = long[long.condition == cond].pivot_table(index=["lesion_id", "patient_id"], columns="phase", values="cont_score", dropna=False)
        Wc = Wc.reindex(W.set_index(["lesion_id", "patient_id"]).index).reset_index()  # keep lesions with all-NaN scores (vanished on grid)
        for ph in PHASES:
            if ph not in Wc:
                Wc[ph] = np.nan
        pats = W.patient_id.to_numpy()
        cb = ClusterBootstrap(pats, seed_stream(f"stage8_{cond}"), B=BOOT_B)
        ps = []
        for ph in NONPVP:
            dlt = (W[ph] - W["pvp"]).to_numpy(float)
            vals = cb.run(lambda i, dlt=dlt: dlt[i].mean()); lo, hi, nb = ci(vals); p = boot_p_two_sided(vals); ps.append(p)
            contrasts.append({"condition": cond, "contrast": f"{ph}_minus_pvp", "mean_delta_O": float(dlt.mean()), "ci_low": lo, "ci_high": hi, "boot_p": p,
                              "n_lesions": len(W), "n_patients": len(set(pats))})
        for row, q in zip(contrasts[-3:], bh_fdr(ps)):
            row["bh_fdr_q_family_3"] = float(q)
        pt = best_stats(W)
        bs = {k: [] for k in pt}
        for b in range(cb.B):
            s_ = best_stats(W.iloc[cb.indices(b)])
            for k in pt:
                bs[k].append(s_[k])
        for k, v in pt.items():
            lo, hi, nb = ci(np.asarray(bs[k]))
            bests.append({"condition": cond, "statistic": k, "estimate": v, "ci_low": lo, "ci_high": hi, "n_lesions": len(W)})
        if cond != "A":
            # (c) continuous score = mean over families of the maximum probability inside the lesion.
            # Probabilities are stored as float16, so the score saturates at 1.0 and exact ties remain; ties are
            # reported as ties (no column-order tie-break). Two readings: score over the 4 phases, and
            # lexicographic (phases of maximal O first, then the score).
            Ao = W[PHASES].to_numpy(float); Ac = Wc[PHASES].to_numpy(float)
            has_c = np.isfinite(Ac).any(1)
            Ao, Ac = Ao[has_c], Ac[has_c]
            pats_c = W.patient_id.to_numpy()[has_c]
            jp = PHASES.index("pvp")
            o_max = np.isclose(Ao, Ao.max(1, keepdims=True))
            Acf = np.where(np.isnan(Ac), -np.inf, Ac)

            def states(S):
                is_max = np.isclose(S, S.max(1, keepdims=True), rtol=0, atol=1e-12) & np.isfinite(S)
                n_max = is_max.sum(1)
                return {"pvp_unique_best": (n_max == 1) & is_max[:, jp], "pvp_tied_best": (n_max > 1) & is_max[:, jp],
                        "pvp_not_best": ~is_max[:, jp], "residual_tie_any_phase": n_max > 1}, is_max
            st_score, ismax_score = states(Acf)
            st_lex, _ = states(np.where(o_max, Acf, -np.inf))
            cbc = ClusterBootstrap(pats_c, seed_stream(f"stage8_cont_{cond}"), B=BOOT_B)
            strict = o_max.sum(1) == 1
            agree = (ismax_score.sum(1) == 1) & ismax_score[np.arange(len(Ao)), Ao.argmax(1)]
            for reading, st in [("score_over_4_phases", st_score), ("lexicographic_O_then_score", st_lex)]:
                for k_, ind in st.items():
                    ind = ind.astype(float)
                    lo, hi, nb = ci(cbc.run(lambda i, ind=ind: ind[i].mean()))
                    conts.append({"condition": cond, "reading": reading, "statistic": k_, "estimate": float(ind.mean()), "ci_low": lo, "ci_high": hi,
                                  "n_lesions": int(has_c.sum()), "n_excluded_no_score": int((~has_c).sum()), "refit": False})
            conts.append({"condition": cond, "reading": "score_over_4_phases", "statistic": "agreement_with_O_strict_best_among_O_strict",
                          "estimate": float(agree[strict].mean()), "n_lesions": int(strict.sum()), "refit": False,
                          "note": "score has a unique maximum at the O strict-best phase"})
            conts.append({"condition": cond, "reading": "score", "statistic": "fraction_of_pvp_scores_equal_1",
                          "estimate": float((Ac[:, jp] >= 1.0).mean()), "n_lesions": int(has_c.sum()), "refit": False,
                          "note": "float16 saturation of the maximum probability"})
        # (d) permutation null of lift and PVP-best proportion
        rng = seed_stream(f"stage8_perm_{cond}")
        Ao = W[PHASES].to_numpy(float)
        obs_lift = float((Ao.max(1) - Ao[:, 2]).mean()); obs_pvp = best_stats(W)["pvp_strict_best"]
        nl, npv = [], []
        for _ in range(2000):
            Pm = np.array([r_[rng.permutation(4)] for r_ in Ao])
            nl.append(float((Pm.max(1) - Pm[:, 2]).mean()))
            mxx = Pm.max(1, keepdims=True); ism = np.isclose(Pm, mxx)
            npv.append(float(((ism.sum(1) == 1) & ism[:, 2]).mean()))
        nl, npv = np.asarray(nl), np.asarray(npv)
        nulls.append({"condition": cond, "observed_mean_lift": obs_lift, "null_mean_lift": float(nl.mean()), "null_lift_q2_5": float(np.quantile(nl, .025)),
                      "null_lift_q97_5": float(np.quantile(nl, .975)), "perm_p_lift_le_observed": float((np.sum(nl <= obs_lift) + 1) / (len(nl) + 1)),
                      "observed_pvp_strict_best": obs_pvp, "null_pvp_strict_best_mean": float(npv.mean()),
                      "perm_p_pvp_best_ge_observed": float((np.sum(npv >= obs_pvp) + 1) / (len(npv) + 1)), "n_perm": 2000,
                      "note": "phase labels permuted within lesion (no phase effect); lift >= 0 by construction"})
        # (e) registration quality
        Lc = W.melt(id_vars=["lesion_id", "patient_id"], value_vars=NONPVP, var_name="phase", value_name="O_p").merge(
            W[["lesion_id", "pvp"]], on="lesion_id")
        Lc["delta"] = Lc.O_p - Lc.pvp
        Lc = Lc.merge(regq[["patient_id", "phase", "liver_dice_vs_pvp_ts"]], on=["patient_id", "phase"], how="left")
        Lc["dice"] = pd.to_numeric(Lc.liver_dice_vs_pvp_ts, errors="coerce")
        Lc["dice_q"] = pd.qcut(Lc.dice, 4, labels=["Q1", "Q2", "Q3", "Q4"])
        for (ph, q), g in Lc.groupby(["phase", "dice_q"], observed=True):
            cbq = ClusterBootstrap(g.patient_id.to_numpy(), rng, B=BOOT_B)
            dd = g.delta.to_numpy()
            lo, hi, nb = ci(cbq.run(lambda i, dd=dd: dd[i].mean()))
            regs.append({"condition": cond, "phase": ph, "dice_quartile": str(q), "dice_range": f"{g.dice.min():.3f}-{g.dice.max():.3f}", "n": len(g),
                         "mean_delta_O": float(dd.mean()), "ci_low": lo, "ci_high": hi, "refit": False,
                         "boot_seed_stream": f"stage8_perm_{cond} (continued after the 2000 permutations)"})
        # mixed models: per phase delta_p ~ Dice + (1|patient), and pooled with phase fixed effects; fitting rule of fit_mixed
        for ph, form, dd_ in [*[(p_, "delta ~ dice", Lc[(Lc.phase == p_)].dropna(subset=["dice"])) for p_ in NONPVP],
                              ("pooled (phase fixed effects)", "delta ~ dice + C(phase)", Lc.dropna(subset=["dice"]))]:
            try:
                f, meta = fit_mixed(form, dd_)
                cw = f.conf_int()
                tag = "pooled" if ph.startswith("pooled") else ph
                bt = slope_boot(form, dd_[["patient_id", "delta", "dice", "phase"]].reset_index(drop=True), f"stage8_regslope_boot_{cond}_{tag}", jobs)
                regs.append({"condition": cond, "phase": ph, "dice_quartile": "slope per unit liver Dice", "n": len(dd_), "n_patients": dd_.patient_id.nunique(),
                             "mean_delta_O": float(f.params["dice"]), "ci_low": float(cw.loc["dice", 0]), "ci_high": float(cw.loc["dice", 1]),
                             "interval_type": "ci_low/ci_high: Wald (model-based); boot_ci: patient-bootstrap refit (B=2000)", **bt, "refit": True,
                             "p_value": float(f.pvalues["dice"]), "formula": form + " + (1|patient)", **meta})
            except Exception as e:  # noqa: BLE001
                regs.append({"condition": cond, "phase": ph, "model": f"failed:{type(e).__name__}"})
        # (h) subgroups
        for sname, ids in [("low_cnr_bottom_tertile_pvp", low_cnr), ("long_axis_ge10mm_pvp", ge10)]:
            Ws = W[W.lesion_id.isin(ids)].reset_index(drop=True)
            cbs_ = ClusterBootstrap(Ws.patient_id.to_numpy(), seed_stream(f"stage8_sub_{cond}_{sname}"), B=BOOT_B)
            pts = best_stats(Ws)
            for k in ["pvp_strict_best", "pvp_tied_best", "pvp_not_best", "mean_lift_max_minus_pvp"]:
                lo, hi, nb = ci(np.asarray([best_stats(Ws.iloc[cbs_.indices(b)])[k] for b in range(cbs_.B)]))
                subs.append({"condition": cond, "subgroup": sname, "statistic": k, "estimate": pts[k], "ci_low": lo, "ci_high": hi, "n_lesions": len(Ws),
                             "analysis_type": "exploratory"})
            for ph in NONPVP:
                dd = (Ws[ph] - Ws.pvp).to_numpy(float)
                lo, hi, nb = ci(cbs_.run(lambda i, dd=dd: dd[i].mean()))
                subs.append({"condition": cond, "subgroup": sname, "statistic": f"mean_delta_{ph}_minus_pvp", "estimate": float(dd.mean()), "ci_low": lo,
                             "ci_high": hi, "n_lesions": len(Ws), "analysis_type": "exploratory"})
    # (f) domain shift
    WB = long[long.condition == "B"].pivot_table(index=["lesion_id", "patient_id", "phase"], values="O").rename(columns={"O": "B"})
    for C in ["C1", "C2"]:
        WC = long[long.condition == C].pivot_table(index=["lesion_id", "patient_id", "phase"], values="O").rename(columns={"O": C})
        J = WB.join(WC).reset_index()
        for ph in PHASES:
            g = J[J.phase == ph].reset_index(drop=True)
            cbd = ClusterBootstrap(g.patient_id.to_numpy(), seed_stream(f"stage8_dom_{C}_{ph}"), B=BOOT_B)
            dd = (g.B - g[C]).to_numpy()
            vals = cbd.run(lambda i, dd=dd: dd[i].mean()); lo, hi, nb = ci(vals)
            kB = long[(long.condition == "B") & (long.phase == ph)].set_index("lesion_id").loc[g.lesion_id, "k"].to_numpy() / 3
            kC = long[(long.condition == C) & (long.phase == ph)].set_index("lesion_id").loc[g.lesion_id, "k"].to_numpy() / 3
            vr = cbd.run(lambda i: kB[i].mean() - kC[i].mean()); lo2, hi2, _ = ci(vr)
            doms.append({"comparison": f"B_minus_{C}", "phase": ph, "mean_delta_O": float(dd.mean()), "ci_low": lo, "ci_high": hi, "boot_p": boot_p_two_sided(vals),
                         "mean_family_recall_B": float(kB.mean()), f"mean_family_recall_C": float(kC.mean()), "recall_diff": float(kB.mean() - kC.mean()),
                         "recall_diff_ci_low": lo2, "recall_diff_ci_high": hi2, "n_lesions": len(g)})
        # difference in differences: does the phase contrast itself depend on the training condition?
        # Delta_p(B) - Delta_p(C) with Delta_p = O_p - O_PVP, paired on the same patient resamples
        WBw = long[long.condition == "B"].pivot_table(index=["lesion_id", "patient_id"], columns="phase", values="O")
        WCw = long[long.condition == C].pivot_table(index=["lesion_id", "patient_id"], columns="phase", values="O").reindex(WBw.index)
        pats_d = WBw.index.get_level_values("patient_id").to_numpy()
        cbdd = ClusterBootstrap(pats_d, seed_stream(f"stage8_dom_did_{C}"), B=BOOT_B)
        for ph in NONPVP:
            did = ((WBw[ph] - WBw["pvp"]) - (WCw[ph] - WCw["pvp"])).to_numpy(float)
            vals = cbdd.run(lambda i, did=did: did[i].mean()); lo, hi, nb = ci(vals)
            doms.append({"comparison": f"diff_in_diff_B_minus_{C}", "phase": f"{ph}_minus_pvp", "mean_delta_O": float(did.mean()), "ci_low": lo, "ci_high": hi,
                         "boot_p": boot_p_two_sided(vals), "n_lesions": len(did),
                         "note": "(O_p - O_pvp) under B minus the same under " + C + "; isolates the phase-dependent part of the B - C difference"})
    write_tsv(OUT / "phase_contrasts.tsv", contrasts); write_tsv(OUT / "phase_best_strict_tie.tsv", bests)
    write_tsv(OUT / "phase_best_continuous.tsv", conts); write_tsv(OUT / "phase_lift_null.tsv", nulls)
    write_tsv(OUT / "phase_by_registration_quality.tsv", regs); write_tsv(OUT / "phase_domain_shift.tsv", doms); write_tsv(OUT / "phase_subgroups.tsv", subs)
    # (g) per-phase detection performance
    scn = pd.read_parquet(SRC / "phase_scan_level_all.parquet"); les = pd.read_parquet(SRC / "phase_lesion_level_all.parquet")
    perf = []
    for ph in PHASES:
        sc, lc = scn[scn.phase == ph], les[les.phase == ph]
        pos = dict(zip(sc.scan_id, sc.patient_id)); pats = sorted(set(sc.patient_id))
        cbp = ClusterBootstrap(pats, seed_stream(f"stage8_det_{ph}"), B=BOOT_B)
        for sname in sorted(set(sc[sc.threshold == "binary"].system)):
            m = summarize(sc[(sc.system == sname) & (sc.threshold == "binary")], lc[(lc.system == sname) & (lc.threshold == "binary")], pos, cbp, pats)
            for k, v in m.items():
                if isinstance(v, dict):
                    perf.append({"phase": ph, "system": sname, "metric": k, **v, "n_lesions": m["n_lesions"], "n_patients": m["n_patients"],
                                 "note": "non-PVP: unmatched components counted but not adjudicated (PVP-anchored mask cannot tell FP from phase-only lesions)"})
        for sname in sorted(set(sc[sc.threshold != "binary"].system)):
            cur, cp = froc_table(sc[(sc.system == sname) & (sc.threshold != "binary")], pos, pats, cbp)
            for k, v in cp.items():
                perf.append({"phase": ph, "system": sname, "metric": f"froc_{k}", **v})
    write_tsv(OUT / "phase_detection_perf.tsv", perf)
    # (i) positive control
    pcs = []
    tr = PROJECT / "outputs/multiphase/train_runs.tsv"
    if tr.exists():
        t = pd.read_csv(tr, sep="\t")
        for (g_, ph), gg in t.assign(ph=t.group.str.split("_").str[1]).groupby([t.group.str.split("_").str[0], "ph"]):
            pcs.append({"check": "runs_with_all_background_outer_oof", "condition": g_, "phase": ph, "n_runs": len(gg),
                        "n_collapsed": int((gg.outer_oof_mean_case_dice.fillna(0) == 0).sum()),
                        "median_outer_oof_dice": float(gg.outer_oof_mean_case_dice.median())})
    for C in ["C1", "C2"]:
        for stat in ["mean_O", "frac_k0"]:
            gB = long[(long.condition == "B") & (long.phase == "pvp")].set_index("lesion_id"); gC = long[(long.condition == C) & (long.phase == "pvp")].set_index("lesion_id")
            gC = gC.loc[gB.index]
            fn = (lambda d: d.O.mean()) if stat == "mean_O" else (lambda d: (d.k == 0).mean())
            pcs.append({"check": f"PVP {stat}: B vs {C}", "condition": f"B={fn(gB):.3f}; {C}={fn(gC):.3f}", "phase": "pvp", "n_runs": len(gB)})
    write_tsv(OUT / "phase_positive_control.tsv", pcs)
    write_json(OUT / "multiphase_summary.json", {"created_at": now_utc(), "n_lesions_by_condition": long.groupby("condition").lesion_id.nunique().to_dict(),
                                              "rows_by_condition": long.groupby("condition").size().to_dict(), "n_low_cnr": len(low_cnr), "n_ge10": len(ge10)})
    print("analyze done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--a-file", default="", help="condition A table (default: outputs/multiphase/condition_A_phase_observability.parquet)")
    ap.add_argument("--out", default="", help="output directory for --analyze (default outputs/multiphase)")
    a = ap.parse_args()
    global OUT, A_FILE
    if a.a_file:
        A_FILE = Path(a.a_file)
    if a.out:
        OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    if a.compute:
        compute(a.jobs)
    if a.analyze:
        analyze(a.jobs)


if __name__ == "__main__":
    main()

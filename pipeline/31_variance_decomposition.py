#!/usr/bin/env python3
"""Variance decomposition of logit observability in the development cohort (510 lesions).

Sequential block Delta-R2 (order morphology -> appearance -> context -> acquisition; observability/mixed_models.py) with
B=2000 patient-bootstrap refits; LMG over the 16 block subsets / 24 orders with the same refits; likelihood-ratio test
per added block (ML fits, df = increase in design rank); fixed-effect coefficients of the full model with Wald and
bootstrap-refit CIs. Outputs: outputs/lesion_model/variance_partition_*.tsv, block_lrt.tsv,
mixed_model_coefficients_boot.tsv.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import BOOT_B, PROJECT, now_utc, seed_stream, write_json, write_tsv  # noqa: E402
import predictor as PR  # noqa: E402
import varpart as VP  # noqa: E402
from stats import ClusterBootstrap, auroc, boot_p_two_sided, ci, delong_two, icc_1_1  # noqa: E402

OUT = PROJECT / "outputs/lesion_model"
BLOCKS = VP.ORDER
SUBSETS = [tuple(s) for m in range(0, 5) for s in itertools.combinations(BLOCKS, m)]


def koo_li(v: float) -> str:
    if not np.isfinite(v):
        return "NA"
    return "poor(<0.5)" if v < 0.5 else ("moderate(0.5-0.75)" if v < 0.75 else ("good(0.75-0.9)" if v <= 0.9 else "excellent(>0.9)"))


COEF_TERMS = ["lesion_cnr_proxy", "lesion_abs_contrast_to_shell", "lesion_surface_to_volume", "lesion_sphericity",
            "lesion_boundary_gradient_mean", "subcapsular_lt5mm", "lesion_log10_volume_mm3"]


def subset_r2(an: pd.DataFrame, groups: pd.Series) -> dict:
    out = {}
    for s in SUBSETS:
        f = VP.fit_blocks_full(an, list(s), groups=groups)
        rank = int(np.linalg.matrix_rank(np.asarray(f["result"].model.exog, dtype=float)))  # identifiable fixed-effect parameters
        out[s] = (float(f["r2_fixed_prediction"]), float(getattr(f["result"], "llf", np.nan)), rank, f["model_type"], len(f["x_columns"]))
        if len(s) == len(BLOCKS):  # full model: keep fixed-effect coefficients  for refit-bootstrap CIs (+ Wald CIs of the fit)
            params = getattr(f["result"], "params", pd.Series(dtype=float))
            out["coef"] = {t: float(params.get(t, np.nan)) for t in COEF_TERMS}
            try:
                cw, pw = f["result"].conf_int(), f["result"].pvalues
                out["wald"] = {t: (float(cw.loc[t, 0]), float(cw.loc[t, 1]), float(pw[t])) if t in cw.index else (np.nan, np.nan, np.nan) for t in COEF_TERMS}
            except Exception:  # noqa: BLE001
                out["wald"] = {t: (np.nan, np.nan, np.nan) for t in COEF_TERMS}
    return out


def decompose(r2: dict) -> dict:
    seq, prev = {}, r2[()][0]
    for i, b in enumerate(BLOCKS):
        cur = r2[tuple(BLOCKS[: i + 1])][0]; seq[b] = cur - prev; prev = cur
    lmg = {b: 0.0 for b in BLOCKS}
    perms = list(itertools.permutations(BLOCKS))
    for p in perms:
        acc = []
        for b in p:
            before = tuple(x for x in BLOCKS if x in acc)
            after = tuple(x for x in BLOCKS if x in acc + [b])
            lmg[b] += (r2[after][0] - r2[before][0]) / len(perms)
            acc.append(b)
    return {"seq": seq, "lmg": lmg, "full": r2[tuple(BLOCKS)][0], "null": r2[()][0]}


def boot_task(args):
    an, draw = args
    idx = np.concatenate([np.where(an["patient_id"].astype(str).to_numpy() == u)[0] for u in draw[0]])
    copy = np.repeat(np.arange(len(draw[0])), [int((an["patient_id"].astype(str) == u).sum()) for u in draw[0]])
    ab = an.iloc[idx].reset_index(drop=True)
    g = pd.Series([f"{c}_{p}" for c, p in zip(copy, ab["patient_id"].astype(str))])
    try:
        r2 = subset_r2(ab, g)
        d = decompose(r2)
        n_ols = sum(1 for k, v in r2.items() if isinstance(k, tuple) and str(v[3]).startswith("OLS"))
        return {**{f"seq_{k}": v for k, v in d["seq"].items()}, **{f"lmg_{k}": v for k, v in d["lmg"].items()}, "full": d["full"], "null": d["null"],
                **{f"coef_{t}": v for t, v in r2.get("coef", {}).items()}, "n_submodels_ols_fallback": n_ols, "ok": True}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}:{str(e)[:100]}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = PR.load_features()
    obs = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet").set_index("lesion_id").loc[df.lesion_id]
    y_cls = obs["low_observability_bottom20"].astype(bool).astype(int).to_numpy(); y_reg = obs["O_det"].to_numpy(float)
    pats = df["patient_id"].astype(str).to_numpy()
    cb = ClusterBootstrap(pats, seed_stream("stage6_patient_bootstrap"), B=BOOT_B)
    fs = PR.feature_sets(); fF, cF = fs["full"]
    num = [f for f in fF if f not in cF]
    if True:
        an = VP.analysis_frame()
        r2pt = subset_r2(an, an["patient_id"].astype(str))
        dpt = decompose(r2pt)
        rng = seed_stream("stage6_fig2a_refit_bootstrap")
        ups = np.unique(an["patient_id"].astype(str))
        draws = [(ups[rng.integers(0, len(ups), len(ups))],) for _ in range(BOOT_B)]
        with ProcessPoolExecutor(a.jobs) as ex:
            boots = list(ex.map(boot_task, [(an, d) for d in draws], chunksize=4))
        bdf = pd.DataFrame(boots)
        bdf.to_csv(OUT / "variance_partition_bootstrap_draws.tsv", sep="\t", index=False)
        okb = bdf[bdf.ok == True]  # noqa: E712
        seq, lmg = [], []
        for b in BLOCKS:
            lo, hi, nb = ci(okb[f"seq_{b}"].to_numpy(float))
            seq.append({"block": b, "delta_r2_sequential": dpt["seq"][b], "ci_low": lo, "ci_high": hi, "n_boot_ok": nb, "n_boot_failed": int((~bdf.ok.astype(bool)).sum()),
                        "refit": True, "fit_mode": "maximum likelihood (best of four optimisers)"})
            lo, hi, nb = ci(okb[f"lmg_{b}"].to_numpy(float))
            lmg.append({"block": b, "lmg_r2_share": dpt["lmg"][b], "ci_low": lo, "ci_high": hi, "n_boot_ok": nb, "refit": True})
        for b1, b2 in [("lesion_morphology", "appearance"), ("appearance", "context"), ("context", "acquisition")]:
            lo, hi, nb = ci((okb[f"lmg_{b1}"] - okb[f"lmg_{b2}"]).to_numpy(float))
            lmg.append({"block": f"adjacent_difference:{b1}-{b2}", "lmg_r2_share": dpt["lmg"][b1] - dpt["lmg"][b2], "ci_low": lo, "ci_high": hi,
                        "n_boot_ok": nb, "refit": True})
        lo, hi, nb = ci(okb["full"].to_numpy(float))
        seq.append({"block": "full_model_R2", "delta_r2_sequential": dpt["full"], "ci_low": lo, "ci_high": hi, "n_boot_ok": nb, "refit": True})
        seq.append({"block": "null_model_R2", "delta_r2_sequential": dpt["null"], "refit": False})
        lmg_sum_err = float(np.max(np.abs(okb[[f"lmg_{b}" for b in BLOCKS]].sum(1) - (okb["full"] - okb["null"]))))
        for b1, b2 in [("lesion_morphology", "appearance"), ("appearance", "context"), ("context", "acquisition")]:
            lo, hi, nb = ci((okb[f"seq_{b1}"] - okb[f"seq_{b2}"]).to_numpy(float))
            seq.append({"block": f"adjacent_difference:{b1}-{b2}", "delta_r2_sequential": dpt["seq"][b1] - dpt["seq"][b2], "ci_low": lo, "ci_high": hi,
                        "n_boot_ok": nb, "refit": True})
        coefs = []
        for t in COEF_TERMS:
            if f"coef_{t}" in okb:
                lo, hi, nb = ci(okb[f"coef_{t}"].to_numpy(float))
                wl, wh, wp = r2pt["wald"][t]
                coefs.append({"term": t, "estimate": r2pt["coef"][t], "boot_ci_low": lo, "boot_ci_high": hi, "n_boot_ok": nb, "refit": True,
                              "wald_ci_low": wl, "wald_ci_high": wh, "wald_p": wp,
                              "note": "full sequential model (all four blocks); boot = patient-bootstrap refits, wald = model-based CI of the full-sample fit"})
        write_tsv(OUT / "mixed_model_coefficients_boot.tsv", coefs)
        write_tsv(OUT / "variance_partition_sequential_boot.tsv", seq)
        write_tsv(OUT / "variance_partition_lmg.tsv", lmg)
        lrt = []
        for i, b in enumerate(BLOCKS):
            s0, s1 = tuple(BLOCKS[:i]), tuple(BLOCKS[: i + 1])
            l0, l1 = r2pt[s0][1], r2pt[s1][1]; dfree = r2pt[s1][2] - r2pt[s0][2]  # df = increase in design rank (identifiable parameters)
            stat = 2 * (l1 - l0)
            lrt.append({"added_block": b, "llf_without": l0, "llf_with": l1, "df": dfree, "n_design_columns_added": r2pt[s1][4] - r2pt[s0][4],
                        "lr_stat": stat, "p_value": float(chi2.sf(stat, dfree)) if dfree > 0 else np.nan,
                        "model_types": f"{r2pt[s0][3]} vs {r2pt[s1][3]}", "fit": "ML (reml=False); df = rank increase"})
        write_tsv(OUT / "block_lrt.tsv", lrt)
        write_tsv(OUT / "variance_partition_all.tsv", [{**r, "panel": "a_sequential"} for r in seq] + [{**r, "panel": "a_lmg"} for r in lmg] + [{**r, "panel": "a_lrt"} for r in lrt])
        write_json(OUT / "variance_partition_summary.json", {"created_at": now_utc(), "B": BOOT_B, "n_boot_failed": int((~bdf.ok.astype(bool)).sum()),
                                                   "n_draws_with_ols_fallback_submodel": int((bdf.get("n_submodels_ols_fallback", pd.Series(0)) > 0).sum()),
                                                   "n_submodel_ols_fallbacks_total": int(bdf.get("n_submodels_ols_fallback", pd.Series(0)).sum()),
                                                   "lmg_sum_minus_(full-null)_max_abs": lmg_sum_err, "null_model_r2": dpt["null"],
                                                   "point_sequential": dpt["seq"], "point_lmg": dpt["lmg"], "point_full_r2": dpt["full"]})
    print("done")


if __name__ == "__main__":
    main()

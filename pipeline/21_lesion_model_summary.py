#!/usr/bin/env python3
"""Performance statistics of the lesion-feature model in the development cohort (out-of-fold predictions of
pipeline/20_lesion_model.py; 510 lesions).

  dev   AUROC (low observability), R2, Spearman and RMSE (observability) of the full, size and metadata/context models
        with patient-clustered bootstrap CIs (same resamples as pipeline/20_lesion_model.py), the AUROC difference full
        minus size (bootstrap P and DeLong P), calibration in six equal-count bins of predicted observability, mean
        prediction per observed level, and the out-of-fold table in the standard column layout
        (lesion_model_oof_standard_layout.parquet, used by the preprocessing-variant analysis);
  perf  point estimates (AUROC, AUPRC, RMSE, MAE, R2, Spearman).
Outputs: outputs/lesion_model/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, r2_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "observability"))
from common import BOOT_B, PROJECT, seed_stream, write_tsv  # noqa: E402
from stats import ClusterBootstrap, auroc, boot_p_two_sided, ci, delong_two  # noqa: E402
import predictor as PR  # noqa: E402

OUT = PROJECT / "outputs/lesion_model"
SOURCE = "out-of-fold predictions (lesion-feature model, fixed iterations)"


def dev_inputs():
    df = PR.load_features()
    obs = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet").set_index("lesion_id").loc[df.lesion_id]
    y_cls = obs["low_observability_bottom20"].astype(bool).astype(int).to_numpy()
    y_reg = obs["O_det"].to_numpy(float)
    cl = pd.read_csv(PROJECT / "outputs/lesion_model/lesion_model_oof.tsv", sep="\t")
    assert (cl.lesion_id.to_numpy() == df.lesion_id.to_numpy()).all()
    assert (cl.y_low_obs_b20.to_numpy() == y_cls).all() and np.allclose(cl.y_O_det.to_numpy(), y_reg)
    return df, y_cls, y_reg, cl


def part_dev() -> None:
    df, y_cls, y_reg, cl = dev_inputs()
    pats = df["patient_id"].astype(str).to_numpy()
    cb = ClusterBootstrap(pats, seed_stream("stage6_patient_bootstrap"), B=BOOT_B)  # same resamples as pipeline/20_lesion_model.py
    rows = []
    for mn in ["full", "size", "metadata_context"]:
        pc, pr = cl[f"{mn}_cls"].to_numpy(), cl[f"{mn}_reg"].to_numpy()
        for key, est, fn in [("auroc", auroc(y_cls, pc), lambda i, pc=pc: auroc(y_cls[i], pc[i])),
                             ("r2", r2_score(y_reg, pr), lambda i, pr=pr: r2_score(y_reg[i], pr[i])),
                             ("spearman", spearmanr(y_reg, pr).statistic, lambda i, pr=pr: spearmanr(y_reg[i], pr[i]).statistic),
                             ("rmse", float(np.sqrt(mean_squared_error(y_reg, pr))), lambda i, pr=pr: float(np.sqrt(mean_squared_error(y_reg[i], pr[i]))))]:
            lo, hi, nb = ci(cb.run(fn))
            rows.append({"model": mn, "metric": key, "estimate": float(est), "ci_low": lo, "ci_high": hi, "n_boot_valid": nb,
                         "source": SOURCE, "interval_type": "95% patient-clustered bootstrap CI (B=2000)",
                         "refit": False})
    pf, ps = cl.full_cls.to_numpy(), cl.size_cls.to_numpy()
    vals = cb.run(lambda i: auroc(y_cls[i], pf[i]) - auroc(y_cls[i], ps[i]))
    lo, hi, nb = ci(vals)
    rows.append({"model": "full_minus_size", "metric": "auroc", "estimate": auroc(y_cls, pf) - auroc(y_cls, ps), "ci_low": lo, "ci_high": hi,
                 "n_boot_valid": nb, "boot_p": boot_p_two_sided(vals), "delong_p": delong_two(y_cls, pf, ps)[2],
                 "source": SOURCE, "interval_type": "95% patient-clustered bootstrap CI (B=2000)", "refit": False})
    write_tsv(OUT / "lesion_model_performance_ci.tsv", rows)
    # calibration of the regression OOF predictions (6 equal-count bins of predicted O)
    pred, obsd = cl.full_reg.to_numpy(), y_reg
    nb_ = 6
    qe = np.quantile(pred, np.linspace(0, 1, nb_ + 1)); qe[-1] += 1e-6
    bidx = np.clip(np.digitize(pred, qe) - 1, 0, nb_ - 1)
    pdx = []
    for b in range(nb_):
        m = bidx == b
        lo, hi, nb = ci(cb.run(lambda i, m=m: obsd[i][m[i]].mean() if m[i].any() else np.nan))
        pdx.append({"bin": b + 1, "n": int(m.sum()), "mean_predicted": float(pred[m].mean()), "mean_observed": float(obsd[m].mean()),
                    "ci_low": lo, "ci_high": hi, "n_boot_valid": nb, "binning": "6 equal-count bins of predicted O (bins fixed on the full sample)",
                    "refit": False})
    for key, est, fn in [("rmse", float(np.sqrt(mean_squared_error(obsd, pred))), lambda i: float(np.sqrt(mean_squared_error(obsd[i], pred[i])))),
                         ("r2", float(r2_score(obsd, pred)), lambda i: r2_score(obsd[i], pred[i]))]:
        lo, hi, nb = ci(cb.run(fn))
        pdx.append({"bin": key, "mean_observed": est, "ci_low": lo, "ci_high": hi, "n_boot_valid": nb, "refit": False})
    write_tsv(OUT / "lesion_model_calibration.tsv", pdx)
    lev = pd.DataFrame({"O": y_reg, "pred": pred}).groupby("O")["pred"].agg(["mean", "count"]).reset_index()
    write_tsv(OUT / "lesion_model_mean_prediction_by_level.tsv", lev.rename(columns={"mean": "mean_predicted", "count": "n"}).to_dict("records"))
    # out-of-fold table in the standard column layout (row_type == lesion)
    drop = pd.DataFrame({"lesion_id": cl.lesion_id, "patient_id": cl.patient_id.astype(str), "row_type": "lesion", "fold": cl.fold,
                         "target_low_observability_bottom20": cl.y_low_obs_b20.astype(int), "target_O_det": cl.y_O_det,
                         "lesion_full_catboost_lowobs_b20_pred": cl.full_cls, "lesion_full_catboost_Odet_reg_pred": cl.full_reg,
                         "lesion_size_catboost_lowobs_b20_pred": cl.size_cls, "lesion_size_catboost_Odet_reg_pred": cl.size_reg,
                         "lesion_metadata_context_catboost_lowobs_b20_pred": cl.metadata_context_cls,
                         "lesion_metadata_context_catboost_Odet_reg_pred": cl.metadata_context_reg})
    drop.to_parquet(OUT / "lesion_model_oof_standard_layout.parquet", index=False)
    print("dev done", {r["model"] + ":" + r["metric"]: round(r["estimate"], 4) for r in rows})


def part_perf() -> None:
    """Point estimates of the performance table (out-of-fold, 510 lesions)."""
    from sklearn.metrics import average_precision_score, mean_absolute_error
    _, y_cls, y_reg, cl = dev_inputs()
    rows = []
    for mn in ["full", "size", "metadata_context"]:
        pc, pr = cl[f"{mn}_cls"].to_numpy(), cl[f"{mn}_reg"].to_numpy()
        rows.append({"model": mn, "task": "classification", "n": len(cl), "auroc": auroc(y_cls, pc), "auprc": float(average_precision_score(y_cls, pc))})
        rows.append({"model": mn, "task": "regression", "n": len(cl), "rmse": float(np.sqrt(mean_squared_error(y_reg, pr))),
                     "mae": float(mean_absolute_error(y_reg, pr)), "r2": float(r2_score(y_reg, pr)), "spearman": float(spearmanr(y_reg, pr).statistic)})
    write_tsv(OUT / "lesion_model_performance.tsv", rows)
    print("perf done")


def main() -> None:
    ap = argparse.ArgumentParser(description="Performance statistics of the lesion-feature model (development cohort).")
    ap.add_argument("--parts", default="dev,perf")
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    if "dev" in parts:
        part_dev()
    if "perf" in parts:
        part_perf()


if __name__ == "__main__":
    main()

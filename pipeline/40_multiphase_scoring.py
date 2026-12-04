#!/usr/bin/env python3
"""Score the per-phase lesion features with the lesion-feature model (multiphase condition A, WAW-TACE, synthetic sections).

Model: the five fold regressors of the lesion-feature model (20_lesion_model.py protocol: 70 features, fixed iterations,
cohort folds, seed 20260612 + fold), refitted here on the development cohort; predictions = mean over the five models,
clipped to [0, 1] (predict_observability of 39_multiphase_lesion_features.py).
  mct    condition A: predicted observability per lesion and phase, best phase, group summaries and phase effects;
  waw    WAW-TACE agreement of the predicted best phase with the radiologist anchor phase (top-1, top-2, macro-F1),
         fixed-order and majority references, confusion matrix, patient-clustered bootstrap CIs;
  synth  mean predicted observability by synthetic section thickness.
Inputs: results/counterfactual/*_current.parquet (39_multiphase_lesion_features.py). Outputs: outputs/multiphase/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "observability"))
from common import BOOT_B, PROJECT, load_step, seed_stream, write_tsv  # noqa: E402
from stats import ClusterBootstrap, boot_p_two_sided, ci  # noqa: E402
import predictor as PR  # noqa: E402

OUT = PROJECT / "outputs/multiphase"
CF = PROJECT / "results/counterfactual"


def lesion_model_regressors():
    df = PR.load_features()
    obs = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet").set_index("lesion_id").loc[df.lesion_id]
    y_reg = obs["O_det"].to_numpy(float)
    f, c = PR.feature_sets()["full"]
    out = PR.fit_cv(df, y_reg, f, c, "regression", fold_ids=PR.group_folds(df), importance=False, return_models=True)
    return f, c, out["models"]


def rescore(S8, frame: pd.DataFrame, f, c, models) -> pd.DataFrame:
    new = frame.copy()
    new["predicted_observability"] = S8.predict_observability(frame, f, c, models)
    return new


def part_mct(S8, f, c, models) -> None:
    A0 = pd.read_parquet(CF / "phase_observability_mct_current.parquet")
    A1 = rescore(S8, A0, f, c, models)
    A1["predicted_low_observability"] = 1.0 - A1["predicted_observability"].astype(float)
    A1.to_parquet(OUT / "condition_A_phase_observability.parquet", index=False)
    best = S8.summarize_mct_best_phase(A1)
    grp = S8.summarize_mct_groups(best)
    eff = S8.summarize_phase_effects(A1)
    best.to_parquet(OUT / "condition_A_best_phase_by_lesion.parquet", index=False)
    best.to_csv(OUT / "condition_A_best_phase_by_lesion.tsv", sep="\t", index=False)
    grp.to_csv(OUT / "condition_A_summary.tsv", sep="\t", index=False)
    eff.to_csv(OUT / "condition_A_phase_effects.tsv", sep="\t", index=False)
    print("mct done", len(A1))


def part_waw(S8, f, c, models) -> None:
    W0 = pd.read_parquet(CF / "waw_phase_observability_current.parquet")
    W1 = rescore(S8, W0, f, c, models)
    W1.to_parquet(OUT / "waw_phase_observability.parquet", index=False)
    ag, _ = S8.summarize_waw_agreement(W1)
    ag.to_csv(OUT / "waw_phase_agreement.tsv", sep="\t", index=False)
    rows = []
    v = ag[ag.available_phase_count >= 2].copy()
    avail = W0.groupby("lesion_id")["phase"].apply(lambda s: sorted(set(map(str, s))))
    freq = v.anchor_phase.astype(str).value_counts()
    order = list(freq.index) + [p for p in S8.WAW_PHASES if p not in freq.index]
    fixed_rank = v.lesion_id.map(lambda lid: [p for p in order if p in avail[lid]])
    top1_fixed = (fixed_rank.str[0] == v.anchor_phase.astype(str)).to_numpy(float)
    top2_fixed = np.array([a in r[:2] for a, r in zip(v.anchor_phase.astype(str), fixed_rank)], float)
    majority = freq.index[0]
    always_major = (v.anchor_phase.astype(str) == majority).to_numpy(float)
    y_true, y_pred = v.anchor_phase.astype(str).to_numpy(), v.predicted_best_phase.astype(str).to_numpy()
    t1, t2 = v.top1_agreement.astype(float).to_numpy(), v.top2_agreement.astype(float).to_numpy()
    cbw = ClusterBootstrap(v.patient_id.astype(str).to_numpy(), seed_stream("stage10_waw_agreement"), B=BOOT_B)
    mf = lambda i: f1_score(y_true[i], y_pred[i], labels=S8.WAW_PHASES, average="macro", zero_division=0)  # noqa: E731
    for stat, est, fn in [("top1", t1.mean(), lambda i: t1[i].mean()), ("top2", t2.mean(), lambda i: t2[i].mean()),
                          ("macro_f1", mf(np.arange(len(v))), mf),
                          ("top1_minus_fixed_order_top1", t1.mean() - top1_fixed.mean(), lambda i: t1[i].mean() - top1_fixed[i].mean()),
                          ("top2_minus_fixed_order_top2", t2.mean() - top2_fixed.mean(), lambda i: t2[i].mean() - top2_fixed[i].mean())]:
        vals = cbw.run(fn); lo, hi, nb = ci(vals)
        rows.append({"statistic": stat, "estimate": float(est), "ci_low": lo, "ci_high": hi, "n_boot_valid": nb,
                     **({"boot_p": boot_p_two_sided(vals)} if "minus" in stat else {})})
    maj_f1 = f1_score(y_true, np.full(len(y_true), majority), labels=S8.WAW_PHASES, average="macro", zero_division=0)
    for stat, est in [("n_lesions", len(v)), ("n_patients", v.patient_id.nunique()), ("always_majority_top1", always_major.mean()),
                      ("majority_class_macro_f1", maj_f1), ("fixed_order_top1", top1_fixed.mean()), ("fixed_order_top2", top2_fixed.mean()),
                      ("majority_phase", majority), ("fixed_order", ">".join(order))]:
        rows.append({"statistic": stat, "estimate": est})
    conf = pd.crosstab(pd.Categorical(y_true, categories=S8.WAW_PHASES), pd.Categorical(y_pred, categories=S8.WAW_PHASES), dropna=False)
    conf.index.name = "anchor_phase"
    conf.to_csv(OUT / "waw_confusion.tsv", sep="\t")
    write_tsv(OUT / "waw_agreement_summary.tsv", rows)
    print("waw done", len(v))


def part_synth(S8, f, c, models) -> None:
    S0 = pd.read_parquet(CF / "synthetic_thickness_curves_current.parquet")
    S1 = rescore(S8, S0, f, c, models)
    S1.to_parquet(OUT / "synthetic_thickness.parquet", index=False)
    S1.to_csv(OUT / "synthetic_thickness_curves.csv", index=False)
    cur = []
    g = S1.groupby("synthetic_target_z_mm")["predicted_observability"].agg(["mean", "std", "count"]).reset_index()
    for r in g.itertuples():
        cur.append({"target_z_mm": r.synthetic_target_z_mm, "mean": r.mean, "sd": r.std, "n": int(r.count),
                    "sem": r.std / np.sqrt(r.count), "n_lesions": S1.lesion_id.nunique(), "n_patients": S1.patient_id.nunique()})
    write_tsv(OUT / "synthetic_thickness_summary.tsv", cur)
    print("synthetic done", len(S1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Score the per-phase lesion features with the lesion-feature model.")
    ap.add_argument("--parts", default="mct,waw,synth")
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    S8 = load_step("39_multiphase_lesion_features.py", "multiphase_lesion_features")
    f, c, models = lesion_model_regressors()
    if "mct" in parts:
        part_mct(S8, f, c, models)
    if "waw" in parts:
        part_waw(S8, f, c, models)
    if "synth" in parts:
        part_synth(S8, f, c, models)


if __name__ == "__main__":
    main()

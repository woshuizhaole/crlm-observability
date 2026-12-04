#!/usr/bin/env python3
"""Subcapsular location by size, median-split contrasts, sphericity and the low-contrast multiphase subgroup.

  subcap   subcapsular location (< 5 mm from the liver capsule) and observability: share of subcapsular lesions at each k,
           fraction missed by all three families (k = 0) for subcapsular vs other lesions overall and within volume tertiles,
           patient-clustered bootstrap CIs of the differences.
  fig1d    patient-clustered bootstrap CIs and P values for the mean-observability differences of the median splits
           (contrast-to-noise ratio, boundary gradient, surface-to-volume ratio); lesion-level Mann-Whitney for reference.
  sphere   marginal Spearman of sphericity with log volume (interpretation of its negative coefficient).
  lowcnr   paired-phase analysis: mean gain at the best phase in the lowest PVP contrast-to-noise tertile versus the
           remaining lesions, per condition, patient-clustered bootstrap CI and P of the difference
           (inputs from 40_multiphase_scoring.py and 41_multiphase_analysis.py).
Outputs: outputs/additional_analyses/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "observability"))
from common import BOOT_B, PROJECT, now_utc, seed_stream, write_json, write_tsv  # noqa: E402
from stats import ClusterBootstrap, boot_p_two_sided, ci  # noqa: E402
import predictor as PR  # noqa: E402

OUT = PROJECT / "outputs/additional_analyses"
PHASES = ["nc", "art", "pvp", "delay"]


def truthy(s: pd.Series) -> np.ndarray:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()


def dev_frame() -> pd.DataFrame:
    df = PR.load_features()
    obs = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet").set_index("lesion_id").loc[df.lesion_id]
    d = pd.DataFrame({"lesion_id": df.lesion_id.to_numpy(), "patient_id": obs.patient_id.astype(str).to_numpy(),
                      "k": obs.n_detected.to_numpy(int), "O": obs.O_det.to_numpy(float),
                      "subcap": truthy(df["subcapsular_lt5mm"]), "logvol": df["lesion_log10_volume_mm3"].to_numpy(float),
                      "cnr": df["lesion_cnr_proxy"].to_numpy(float), "grad": df["lesion_boundary_gradient_mean"].to_numpy(float),
                      "svr": df["lesion_surface_to_volume"].to_numpy(float), "spher": df["lesion_sphericity"].to_numpy(float)})
    assert len(d) == 510
    return d


def part_subcap(d: pd.DataFrame) -> list[dict]:
    rows = []
    for k in range(4):
        m = d.k == k
        rows.append({"analysis": "share_subcapsular_by_k", "stratum": f"k={k}", "n_lesions": int(m.sum()),
                     "estimate": float(d.subcap[m].mean())})
    d = d.copy()
    d["tert"] = pd.qcut(d.logvol, 3, labels=["smallest", "middle", "largest"])
    strata = [("all", np.ones(len(d), bool))] + [(f"volume tertile: {t}", (d.tert == t).to_numpy()) for t in ["smallest", "middle", "largest"]]
    for name, m in strata:
        g = d[m].reset_index(drop=True)
        cb = ClusterBootstrap(g.patient_id.to_numpy(), seed_stream(f"stage11_subcap_{name}"), B=BOOT_B)
        k0, sc = (g.k.to_numpy() == 0), g.subcap.to_numpy()
        fa = lambda i: k0[i][sc[i]].mean()   # noqa: E731
        fb = lambda i: k0[i][~sc[i]].mean()  # noqa: E731
        fd = lambda i: fa(i) - fb(i)         # noqa: E731
        allidx = np.arange(len(g))
        for stat, fn in [("k0_subcapsular", fa), ("k0_other", fb), ("k0_difference", fd)]:
            vals = cb.run(fn); lo, hi, nb = ci(vals)
            rows.append({"analysis": "k0_by_subcapsular", "stratum": name, "statistic": stat, "estimate": float(fn(allidx)),
                         "ci_low": lo, "ci_high": hi, "n_boot_ok": nb, "boot_p": boot_p_two_sided(vals) if stat == "k0_difference" else np.nan,
                         "n_lesions": int(len(g)), "n_subcapsular": int(sc.sum()), "n_other": int((~sc).sum()),
                         "volume_range_mm3": f"{10 ** g.logvol.min():.0f}-{10 ** g.logvol.max():.0f}"})
    return rows


def part_fig1d(d: pd.DataFrame) -> list[dict]:
    rows = []
    splits = [("contrast-to-noise ratio", d.cnr <= d.cnr.median(), "low", "high"),
              ("boundary gradient", d.grad <= d.grad.median(), "soft", "sharp"),
              ("surface-to-volume ratio", d.svr >= d.svr.median(), "high", "low")]
    cb = ClusterBootstrap(d.patient_id.to_numpy(), seed_stream("stage11_fig1d"), B=BOOT_B)
    O = d.O.to_numpy()
    for name, lowmask, la, lb in splits:
        lm = lowmask.to_numpy()
        fn = lambda i, lm=lm: O[i][~lm[i]].mean() - O[i][lm[i]].mean()  # noqa: E731
        vals = cb.run(fn); lo, hi, nb = ci(vals)
        mw = mannwhitneyu(O[lm], O[~lm]).pvalue
        rows.append({"analysis": "fig1d_median_split", "stratum": name, "statistic": f"mean O ({lb}) - mean O ({la})",
                     "estimate": float(fn(np.arange(len(d)))), "ci_low": lo, "ci_high": hi, "n_boot_ok": nb,
                     "boot_p": boot_p_two_sided(vals), "lesion_level_mannwhitney_p": float(mw),
                     "mean_O_low_group": float(O[lm].mean()), "mean_O_high_group": float(O[~lm].mean()), "n_lesions": int(len(d))})
    return rows


def part_sphere(d: pd.DataFrame) -> list[dict]:
    m = np.isfinite(d.spher) & np.isfinite(d.logvol)
    r1 = spearmanr(d.spher[m], d.logvol[m]).statistic
    r2 = spearmanr(d.spher[m], d.O[m]).statistic
    r3 = spearmanr(d.svr[m], d.logvol[m]).statistic
    return [{"analysis": "sphericity", "statistic": "spearman sphericity vs log volume", "estimate": float(r1), "n_lesions": int(m.sum())},
            {"analysis": "sphericity", "statistic": "spearman sphericity vs O", "estimate": float(r2), "n_lesions": int(m.sum())},
            {"analysis": "sphericity", "statistic": "spearman surface-to-volume vs log volume", "estimate": float(r3), "n_lesions": int(m.sum())}]


def part_lowcnr() -> list[dict]:
    long = pd.read_csv(PROJECT / "outputs/multiphase/phase_observability_long.tsv", sep="\t", dtype={"patient_id": str})
    A = pd.read_parquet(PROJECT / "outputs/multiphase/condition_A_phase_observability.parquet")
    A = A[A.diagnosis_type == "CRLM"].copy()
    pv = A[A.phase == "pvp"].drop_duplicates("lesion_id").set_index("lesion_id")
    c = pd.to_numeric(pv.lesion_cnr_proxy, errors="coerce")
    low = set(pv.index[c <= c.quantile(0.33)])   # identical to 41_multiphase_analysis.py
    rows = []
    for cond in ["A", "B", "C1", "C2"]:
        W = long[long.condition == cond].pivot_table(index=["lesion_id", "patient_id"], columns="phase", values="O").reset_index()
        W = W.dropna(subset=PHASES).reset_index(drop=True)
        M = W[PHASES].to_numpy(float)
        lift = M.max(1) - M[:, PHASES.index("pvp")]
        isl = W.lesion_id.isin(low).to_numpy()
        cb = ClusterBootstrap(W.patient_id.to_numpy(), seed_stream(f"stage11_lowcnr_{cond}"), B=BOOT_B)
        stats = [("mean_gain_low_cnr_tertile", lambda i: lift[i][isl[i]].mean()),
                 ("mean_gain_other_lesions", lambda i: lift[i][~isl[i]].mean()),
                 ("difference_low_minus_other", lambda i: lift[i][isl[i]].mean() - lift[i][~isl[i]].mean()),
                 ("frac_gain_gt_0.1_low_cnr", lambda i: (lift[i][isl[i]] > 0.1).mean()),
                 ("frac_gain_gt_0.1_other", lambda i: (lift[i][~isl[i]] > 0.1).mean())]
        for name, fn in stats:
            vals = cb.run(fn); lo, hi, nb = ci(vals)
            rows.append({"analysis": "phase_gain_low_cnr_vs_other", "stratum": cond, "statistic": name,
                         "estimate": float(fn(np.arange(len(W)))), "ci_low": lo, "ci_high": hi, "n_boot_ok": nb,
                         "boot_p": boot_p_two_sided(vals) if name.startswith("difference") else np.nan,
                         "n_lesions": int(len(W)), "n_low_cnr": int(isl.sum())})
    return rows


def main() -> None:
    import argparse
    argparse.ArgumentParser(description="Subcapsular, median-split, sphericity and low-contrast multiphase analyses.").parse_args()
    d = dev_frame()
    rows = part_subcap(d) + part_fig1d(d) + part_sphere(d) + part_lowcnr()
    write_tsv(OUT / "followup_checks.tsv", rows)
    write_json(OUT / "followup_checks_qc.json", {"created_at": now_utc(), "n_dev": len(d), "n_rows": len(rows), "B": BOOT_B})
    print(pd.DataFrame(rows).drop(columns=["n_boot_ok"], errors="ignore").to_string(index=False, max_colwidth=40))


if __name__ == "__main__":
    main()

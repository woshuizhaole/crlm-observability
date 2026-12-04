#!/usr/bin/env python3
"""Candidate-level FROC (LUNA16-style; Setio et al. 2017) in the development cohort.

Why: the voxel-threshold sweep (0.05..0.95, pipeline/15_detection_metrics.py) cannot reach the standard low-FP operating
points because the softmax maps are saturated (FP components keep max prob ~1; e.g. single observers keep >=4 FP/exam at t=0.95).
Here: candidates = 26-connected components of prob >= 0.05 (>=10 mm3), each with a
score: max prob (listed first) and mean prob (both always reported). For a score threshold s on a fixed 401-point grid
(0 and 0.05..1.0), retained candidates are matched to GT (2 mm dilated GT overlap, Hungarian one-to-one, primary rule);
FP = retained candidates not assigned (strict). Note: a candidate counts as a hit if its prob>=0.05 extent overlaps the
dilated GT, which is more liberal than the 0.5 operating point (the s=0 point equals the t=0.05 threshold point).
Probabilities are stored as fp16, so values >=0.99976 round to 1.0; this contributes to max-prob ties.
CPM at LUNA16 points; patient-clustered bootstrap B=2000 on fixed predictions (refit=FALSE).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import BOOT_B, FAMILIES3, PROJECT, load_step, now_utc, seed_stream, write_json, write_tsv  # noqa: E402
from infer import load_prob  # noqa: E402
from labels import gt_components, overlap_matrix, physical_structure, remove_small_components  # noqa: E402
from stats import ClusterBootstrap, ci, froc_cpm  # noqa: E402

nnunet_prob_on_grid = load_step("15_detection_metrics.py").nnunet_prob_on_grid

OUT = PROJECT / "outputs/detection"
GRID = np.r_[0.0, np.linspace(0.05, 1.0, 400)]  # score thresholds (0 = keep all candidates)


def tp_at(ov: np.ndarray, keep: np.ndarray) -> int:
    if ov.size == 0 or not keep.any():
        return 0
    sub = ov[:, keep]
    g, p = linear_sum_assignment(-sub)
    return int((sub[g, p] > 0).sum())


def work(rec: dict) -> list[dict]:
    img = sitk.ReadImage(str(PROJECT / rec["tumor_mask_path"]))
    gt = sitk.GetArrayFromImage(img) > 0
    sx = img.GetSpacing(); sp = (sx[2], sx[1], sx[0])
    gl, ng = gt_components(gt)
    st = physical_structure(sp, 2.0)
    min_vox = max(1, int(np.ceil(10.0 / float(np.prod(sp)))))
    fold = int(rec["fold"])
    probs = {f: load_prob(PROJECT / f"raw_outputs/oof_prob/primary/{f}/fold_{fold}/{rec['scan_id']}.npz") for f in FAMILIES3}
    probs["soft_ensemble"] = np.mean([probs[f] for f in FAMILIES3], axis=0)
    probs["nnUNet_reference"] = nnunet_prob_on_grid(rec)[0]
    rows = []
    for sysn, pr in probs.items():
        pl, npred, _ = remove_small_components(pr >= 0.05, min_vox)
        ov, _ = overlap_matrix(gl, ng, pl, npred, st)
        smax = np.array([pr[pl == c].max() for c in range(1, npred + 1)]) if npred else np.zeros(0)
        smean = np.array([pr[pl == c].mean() for c in range(1, npred + 1)]) if npred else np.zeros(0)
        for sname, sc in [("max_prob", smax), ("mean_prob", smean)]:
            for s in GRID:
                keep = sc >= s
                tp = tp_at(ov, keep)
                rows.append({"scan_id": rec["scan_id"], "patient_id": rec["patient_id"], "system": sysn, "score": sname,
                             "s": float(s), "n_gt": ng, "tp": tp, "n_kept": int(keep.sum()), "fp": int(keep.sum()) - tp})
    return rows


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Candidate-level FROC in the development cohort.")
    ap.add_argument("--from-parquet", action="store_true", help="reuse froc_candidate_level_all.parquet")
    ap.parse_args()
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet").sort_values(["patient_id", "scan_id"])
    if "--from-parquet" in sys.argv:
        df = pd.read_parquet(OUT / "froc_candidate_level_all.parquet")
    else:
        with ProcessPoolExecutor(28) as ex:
            rows = [r for part in ex.map(work, man.to_dict("records"), chunksize=2) for r in part]
        df = pd.DataFrame(rows)
        df.to_parquet(OUT / "froc_candidate_level_all.parquet", index=False)
    patients = sorted(man["patient_id"].unique())
    cb = ClusterBootstrap(patients, seed_stream("stage2_froc_candidate_bootstrap"), B=BOOT_B)
    curves, cpms = [], []
    for (sysn, sname), g in df.groupby(["system", "score"]):
        tp = g.pivot_table(index="patient_id", columns="s", values="tp", aggfunc="sum").reindex(patients)
        fp = g.pivot_table(index="patient_id", columns="s", values="fp", aggfunc="sum").reindex(patients)
        ngt = g[g["s"] == 0.0].groupby("patient_id")["n_gt"].sum().reindex(patients).to_numpy()
        nsc = g[g["s"] == 0.0].groupby("patient_id")["scan_id"].nunique().reindex(patients).to_numpy()
        T, F = tp.to_numpy(), fp.to_numpy()

        def curve(idx):
            return F[idx].sum(0) / nsc[idx].sum(), T[idx].sum(0) / ngt[idx].sum()
        allr = np.arange(len(patients))
        fpe, rec = curve(allr)
        curves.append(pd.DataFrame({"system": sysn, "score": sname, "s": tp.columns, "fp_per_exam": fpe, "recall": rec}))
        point = froc_cpm(fpe, rec)
        boots = {k: [] for k in point}
        for b in range(cb.B):
            c = froc_cpm(*curve(cb.draws[b]))
            for k in point:
                boots[k].append(c[k])
        for k, v in point.items():
            lo, hi, nb = ci(np.asarray(boots[k], float))
            ok = bool(np.isfinite(v))  # a CI of an undefined (not_reached) point estimate is undefined
            st = "not_reached" if not ok else ("estimated_partial_bootstrap" if nb < cb.B else "estimated")
            cpms.append({"system": sysn, "candidate_score": sname, "metric": k, "estimate": v, "ci_low": lo if ok else np.nan,
                         "ci_high": hi if ok else np.nan, "n_boot_valid": nb, "status": st, "refit": False})
    write_tsv(OUT / "det_froc_candidate_curves.tsv", pd.concat(curves).to_dict("records"))
    write_tsv(OUT / "det_froc_candidate_cpm.tsv", cpms)
    write_json(OUT / "froc_candidate_summary.json", {"created_at": now_utc(), "n_rows": len(df), "grid_points": len(GRID),
                                                       "candidate_threshold": 0.05, "rule": "hungarian, 2 mm GT dilation, >=10 mm3"})
    print("done")


if __name__ == "__main__":
    main()

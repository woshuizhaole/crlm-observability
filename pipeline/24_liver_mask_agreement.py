#!/usr/bin/env python3
"""Agreement of the TotalSegmentator liver masks and multiphase registration quality.

- all cohorts: existence, voxel count / volume (mL), empty masks;
- TCIA: Dice of TotalSegmentator liver vs dataset-provided liver (control for the TotalSegmentator-liver preprocessing);
- MCT CRLM: registration quality per case x phase = Dice / volume ratio / centroid shift of the phase's own
  TotalSegmentator liver vs the PVP TotalSegmentator liver on the shared (officially registered) grid; plus Dice of
  PVP TotalSegmentator liver vs the dataset PVP liver mask; plus per-lesion fraction of the (PVP-anchored) lesion
  mask inside the phase's own liver mask (local transfer check).
mct_registration_qc.tsv (liver Dice of each phase vs the portal-venous phase) is used by 41_multiphase_analysis.py.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PROJECT, now_utc, write_json, write_tsv  # noqa: E402

LM = PROJECT / "data_processed/liver_masks"


def arr(p: Path) -> tuple[np.ndarray, sitk.Image]:
    im = sitk.ReadImage(str(p))
    return sitk.GetArrayFromImage(im) > 0, im


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else np.nan


def tcia(r: dict) -> dict:
    a, im = arr(LM / f"TCIA_CRLM/{r['scan_id']}.nii.gz")
    b, _ = arr(PROJECT / r["source_liver_mask_path"])
    v = float(np.prod(im.GetSpacing())) / 1000
    return {"cohort": "TCIA_CRLM", "case": r["scan_id"], "ts_liver_ml": a.sum() * v, "ref_liver_ml": b.sum() * v,
            "dice_ts_vs_dataset_liver": dice(a, b), "empty": bool(a.sum() == 0)}


def mct(case: str) -> tuple[list[dict], list[dict]]:
    d = PROJECT / f"data_processed/master_native/MCT_LTDiag/{case}"
    pv, im = arr(LM / f"MCT_LTDiag/{case}_pvp.nii.gz")
    ds, _ = arr(d / "liver_mask_pvp.nii.gz")
    tum = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "tumor_mask_pvp.nii.gz"))) > 0
    lab, n = cc3d.connected_components(tum.astype(np.uint8), connectivity=26, return_N=True)
    sp = np.array(im.GetSpacing()[::-1])
    v = float(np.prod(im.GetSpacing())) / 1000
    cpv = np.argwhere(pv).mean(0) * sp if pv.any() else np.full(3, np.nan)
    rows, lrows = [], []
    for ph in ["pvp", "nc", "art", "delay"]:
        m, _ = (pv, im) if ph == "pvp" else arr(LM / f"MCT_LTDiag/{case}_{ph}.nii.gz")
        c = np.argwhere(m).mean(0) * sp if m.any() else np.full(3, np.nan)
        rows.append({"patient_id": case, "phase": ph, "ts_liver_ml": m.sum() * v, "empty": bool(m.sum() == 0),
                     "liver_dice_vs_pvp_ts": dice(m, pv), "liver_vol_ratio_vs_pvp_ts": (m.sum() / pv.sum()) if pv.sum() else np.nan,
                     "centroid_shift_mm_vs_pvp_ts": float(np.linalg.norm(c - cpv)),
                     "pvp_ts_vs_dataset_pvp_liver_dice": dice(pv, ds) if ph == "pvp" else np.nan})
        for i in range(1, n + 1):
            les = lab == i
            lrows.append({"patient_id": case, "phase": ph, "native_cc": i, "lesion_voxels": int(les.sum()),
                          "lesion_fraction_inside_phase_liver_ts": float(np.logical_and(les, m).sum() / les.sum())})
    return rows, lrows


def generic(task) -> dict:
    cohort, key = task
    a, im = arr(LM / f"{cohort}/{key}.nii.gz")
    return {"cohort": cohort, "case": key, "ts_liver_ml": a.sum() * float(np.prod(im.GetSpacing())) / 1000, "empty": bool(a.sum() == 0)}


def main() -> None:
    import argparse
    argparse.ArgumentParser(description="TotalSegmentator liver-mask agreement and multiphase registration quality.").parse_args()
    jobs = pd.read_csv(PROJECT / "jobs/liver_masks.tsv", sep="\t", dtype=str)
    status = jobs.assign(exists=jobs["out_path"].map(lambda p: Path(p).exists()))
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet")
    with ProcessPoolExecutor(24) as ex:
        trows = list(ex.map(tcia, man.to_dict("records")))
        mcases = sorted({k.rsplit("_", 1)[0] for k in jobs[jobs.cohort == "MCT_LTDiag"]["case_key"]})
        mres = list(ex.map(mct, mcases))
        grows = list(ex.map(generic, [(r.cohort, r.case_key) for r in jobs[jobs.cohort.isin(["COALA", "BARTS_CRL"])].itertuples()]))
    mrows = [x for a, _ in mres for x in a]
    lrows = [x for _, b in mres for x in b]
    write_tsv(PROJECT / "outputs/cohorts/liver_mask_qc.tsv", trows + grows)
    write_tsv(PROJECT / "outputs/cohorts/mct_registration_qc.tsv", mrows)
    write_tsv(PROJECT / "outputs/cohorts/mct_lesion_in_phase_liver.tsv", lrows)
    t = pd.DataFrame(trows); m = pd.DataFrame(mrows); g = pd.DataFrame(grows); l_ = pd.DataFrame(lrows)
    nonp = m[m.phase != "pvp"]
    write_json(PROJECT / "outputs/cohorts/liver_mask_qc_summary.json", {
        "created_at": now_utc(), "jobs": len(jobs), "outputs_present": int(status["exists"].sum()),
        "empty_masks": int(t["empty"].sum() + g["empty"].sum() + m["empty"].sum()),
        "tcia_dice_ts_vs_dataset": {"median": float(t["dice_ts_vs_dataset_liver"].median()), "q05": float(t["dice_ts_vs_dataset_liver"].quantile(.05)),
                                    "min": float(t["dice_ts_vs_dataset_liver"].min())},
        "mct_pvp_ts_vs_dataset_liver_dice_median": float(m["pvp_ts_vs_dataset_pvp_liver_dice"].median()),
        "mct_nonpvp_liver_dice_vs_pvp": {ph: {"median": float(nonp[nonp.phase == ph]["liver_dice_vs_pvp_ts"].median()),
                                               "q25": float(nonp[nonp.phase == ph]["liver_dice_vs_pvp_ts"].quantile(.25)),
                                               "min": float(nonp[nonp.phase == ph]["liver_dice_vs_pvp_ts"].min())} for ph in ["nc", "art", "delay"]},
        "mct_lesion_fraction_inside_phase_liver_median": {ph: float(l_[l_.phase == ph]["lesion_fraction_inside_phase_liver_ts"].median()) for ph in ["pvp", "nc", "art", "delay"]},
    })
    print("done")


if __name__ == "__main__":
    main()

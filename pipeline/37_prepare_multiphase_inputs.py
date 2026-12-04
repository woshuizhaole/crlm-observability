#!/usr/bin/env python3
"""Observer-grid inputs for the four-phase cohort (MCT-LTDiag, CRLM).

For every CRLM case with status OK (official ITKElastix registration to PVP; all phases share the PVP grid), each
phase image is preprocessed with the development-cohort observer pipeline (observability/preprocess.py defaults) using
the PVP liver mask for the crop/normalisation and the PVP tumour mask as label (PVP-anchored annotation, as in the
dataset). Also creates the patient-level 5-fold split (StratifiedKFold by lesion count clipped to 4, seed 20260609, the
development-cohort split policy) and per-phase manifests (inputs of 32_train_observer_nested.py for C1/C2).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PROJECT, now_utc, write_json, write_tsv  # noqa: E402
from preprocess import PreprocParams, process_case  # noqa: E402

PHASES = ["nc", "art", "pvp", "delay"]
OUT = PROJECT / "data_processed/mct_phase_input"


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return (a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-5))


def work(case: str) -> list[dict]:
    d = PROJECT / "data_processed/master_native/MCT_LTDiag" / case
    liver = sitk.ReadImage(str(d / "liver_mask_pvp.nii.gz"))
    tumor = sitk.ReadImage(str(d / "tumor_mask_pvp.nii.gz"))
    tarr = sitk.GetArrayFromImage(tumor) > 0
    _, n_native = cc3d.connected_components(tarr.astype(np.uint8), connectivity=26, return_N=True)
    rows = []
    for ph in PHASES:
        img = sitk.ReadImage(str(d / f"{ph}.nii.gz"))
        grid_ok = same_grid(img, liver)
        lv, tm = liver, tumor
        if not grid_ok:  # resample masks onto the phase grid (nearest); recorded
            rs = sitk.ResampleImageFilter(); rs.SetReferenceImage(img); rs.SetInterpolator(sitk.sitkNearestNeighbor)
            lv, tm = rs.Execute(liver), rs.Execute(tumor)
        out = process_case(img, lv, {"tumor_mask": tm}, PreprocParams(), OUT / case / ph)
        rows.append({"patient_id": case, "scan_id": f"{case}_{ph}", "phase": ph, "same_grid_as_pvp_masks": grid_ok,
                     "lesion_count": int(n_native), "native_shape": "x".join(map(str, img.GetSize())),
                     "native_spacing": "x".join(f"{s:.4g}" for s in img.GetSpacing()),
                     "output_shape": "x".join(map(str, out["image"].GetSize())),
                     "tumor_voxels_grid": int(sitk.GetArrayFromImage(out["tumor_mask"]).sum()),
                     "image_path": str(OUT / case / ph / "image.nii.gz"),
                     "tumor_mask_path": str(OUT / case / ph / "tumor_mask.nii.gz"),
                     "liver_mask_path": str(OUT / case / ph / "liver_mask.nii.gz")})
    return rows


def main() -> None:
    s = pd.read_parquet(PROJECT / "metadata/stage2_processed_scan_table_current.parquet")
    m = s[(s["dataset"] == "MCT_LTDiag") & (s["diagnosis_type"] == "CRLM")].copy()
    excl = m[m["status"] != "OK"]
    cases = sorted(m[m["status"] == "OK"]["patient_id"].astype(str))
    with ProcessPoolExecutor(24) as ex:
        rows = [r for part in ex.map(work, cases) for r in part]
    df = pd.DataFrame(rows)
    pat = df.groupby("patient_id")["lesion_count"].first().sort_index()
    strata = pat.clip(upper=4).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260609)
    fold = pd.Series(-1, index=pat.index)
    for k, (_, va) in enumerate(skf.split(np.arange(len(pat)), strata)):
        fold.iloc[va] = k
    df["fold"] = df["patient_id"].map(fold).astype(int)
    write_tsv(PROJECT / "data_processed/mct_phase_input/mct_phase_5fold.tsv",
              [{"patient_id": p, "fold": int(fold[p]), "lesion_count": int(pat[p])} for p in pat.index])
    for ph in PHASES:
        write_tsv(OUT / f"manifest_{ph}.tsv", df[df["phase"] == ph].to_dict("records"))
    write_tsv(PROJECT / "outputs/multiphase/mct_phase_input_manifest_all.tsv", df.to_dict("records"))
    ex_rows = [{"cohort": "MCT_LTDiag_CRLM", "case": r["patient_id"], "reason": f"scan table status {r['status']}",
                "evidence": "metadata/stage2_processed_scan_table_current.parquet"} for _, r in excl.iterrows()]
    exf = PROJECT / "manifests/exclusions.tsv"
    prev = pd.read_csv(exf, sep="\t", dtype=str).to_dict("records") if exf.exists() else []
    prev = [r for r in prev if r.get("cohort") != "MCT_LTDiag_CRLM"] + ex_rows
    write_tsv(exf, prev, ["cohort", "case", "reason", "evidence"])
    write_json(PROJECT / "outputs/multiphase/mct_phase_input_summary.json",
               {"created_at": now_utc(), "n_cases": len(cases), "n_rows": len(df), "excluded": ex_rows,
                "all_same_grid": bool(df["same_grid_as_pvp_masks"].all()),
                "fold_sizes": fold.value_counts().sort_index().to_dict(),
                "lesion_count_total_native": int(pat.sum())})
    print({"n_cases": len(cases), "rows": len(df), "all_same_grid": bool(df["same_grid_as_pvp_masks"].all()),
           "excluded": [r["case"] for r in ex_rows]})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Lesion features (extraction code of 18_extract_lesion_features.py) on the observer-grid external inputs (TotalSegmentator
liver mask) and on the development cohort re-preprocessed with the TotalSegmentator liver mask (30_preprocessing_variants.py
--prepare --variant tsliver), so that the transferred lesion-feature model is trained and applied on identically derived
features.

Lesion units = 26-connected components of the observer-grid reference mask; Barts per class (2 benign, 3 malignant):
features of each class are computed from the single-class mask (lesions of the other class are background).
No vessel mask exists externally (vessel features NaN; excluded from the transferred model by design).
TCIA_TSLIVER: each of the 510 lesions uses its main tsliver-grid component (outputs/preprocessing_variants/lesion_map_tsliver.tsv).
Output: outputs/external/ext_features.tsv (+ outputs/external/tcia_tsliver_features.tsv)
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PROJECT, write_tsv  # noqa: E402

OUT = PROJECT / "outputs/external"
TMP = PROJECT / "tmp/external_features"
COHORT_CLASSES = {"COALA": [1], "MCT_CRLM_PVP": [1], "BARTS_CRL": [2, 3]}


def ext_task(rec: dict) -> list[dict]:
    from features import burden_from_mask, extract  # noqa: E402
    d = Path(rec["image_path_grid"]).parent
    cls = sitk.ReadImage(str(d / "class_mask.nii.gz")) if rec["cohort"] == "BARTS_CRL" else sitk.ReadImage(str(d / "tumor_mask.nii.gz"))
    carr = sitk.GetArrayFromImage(cls)
    rows = []
    TMP.mkdir(parents=True, exist_ok=True)
    for c in COHORT_CLASSES[rec["cohort"]]:
        m = (carr == c) if rec["cohort"] == "BARTS_CRL" else (carr > 0)
        gl, ng = cc3d.connected_components(m.astype(np.uint8), connectivity=26, return_N=True)
        if ng == 0:
            continue
        with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
            mp = Path(td) / "tumor_mask.nii.gz"
            mi = sitk.GetImageFromArray(m.astype(np.uint8)); mi.CopyInformation(cls); sitk.WriteImage(mi, str(mp), True)
            mrow = {"image_path": str(d / "image.nii.gz"), "tumor_mask_path": str(mp), "liver_mask_path": str(d / "liver_mask.nii.gz")}
            lab = pd.DataFrame({"lesion_id": [f"{rec['cohort']}:{rec['patient_id']}:{rec['scan_id']}:c{c}:gcc{g:03d}" for g in range(1, ng + 1)],
                                "gt_component_index": list(range(1, ng + 1)), "dataset": rec["cohort"], "patient_id": rec["patient_id"],
                                "scan_id": rec["scan_id"], "observer_manifest_fold": -1})
            fr = extract(rec["scan_id"], lab, mrow, {"source_vessel_mask_path": ""}, burden_from_mask(m, cls.GetSpacing()))
        for r in fr:
            r.update({"cohort": rec["cohort"], "class_value": c})
        rows.extend(fr)
    return rows


def tsliver_task(args) -> list[dict]:
    from features import burden_from_mask, extract  # noqa: E402
    rec, lm, olab = args
    d = PROJECT / f"data_processed/preprocessing_variants/tsliver/{rec['patient_id']}/{rec['scan_id']}"
    keep = lm[lm.variant_main_component > 0]
    if keep.empty:
        return []
    tm = sitk.ReadImage(str(d / "tumor_mask.nii.gz"))
    mrow = dict(rec); mrow.update({"image_path": str(d / "image.nii.gz"), "tumor_mask_path": str(d / "tumor_mask.nii.gz"),
                                   "liver_mask_path": str(d / "liver_mask.nii.gz")})
    lab = pd.DataFrame({"lesion_id": keep.lesion_id, "gt_component_index": keep.variant_main_component.astype(int), "dataset": "TCIA_CRLM",
                        "patient_id": rec["patient_id"], "scan_id": rec["scan_id"],
                        "observer_manifest_fold": [int(olab.loc[x, "observer_manifest_fold"]) for x in keep.lesion_id]})
    return extract(rec["scan_id"], lab, mrow, {"source_vessel_mask_path": ""}, burden_from_mask(sitk.GetArrayFromImage(tm) > 0, tm.GetSpacing()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(PROJECT / "outputs/cohorts/ext_scan_table.tsv", sep="\t", dtype=str)
    st = st[st.cohort.isin(COHORT_CLASSES) & (st.status == "OK")].sort_values(["cohort", "scan_id"])
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [x for part in ex.map(ext_task, st.to_dict("records"), chunksize=1) for x in part]
    pd.DataFrame(rows).to_csv(OUT / "ext_features.tsv", sep="\t", index=False)
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet").sort_values(["patient_id", "scan_id"])
    lm = pd.read_csv(PROJECT / "outputs/preprocessing_variants/lesion_map_tsliver.tsv", sep="\t")
    olab = pd.read_parquet(PROJECT / "results/features/features_lesion_current.parquet").set_index("lesion_id")
    with ProcessPoolExecutor(a.jobs) as ex:
        v9 = [x for part in ex.map(tsliver_task, [(r, lm[lm.scan_id == r["scan_id"]], olab) for r in man.to_dict("records")], chunksize=1) for x in part]
    pd.DataFrame(v9).to_csv(OUT / "tcia_tsliver_features.tsv", sep="\t", index=False)
    print("ext", len(rows), "v9", len(v9))


if __name__ == "__main__":
    main()

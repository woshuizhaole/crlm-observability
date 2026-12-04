#!/usr/bin/env python3
"""Barts class mask on the observer grid (benign = 2, malignant = 3).

preprocess.process_case binarises every auxiliary mask, so the `class_mask.nii.gz` written by 25_external_inputs.py holds
only tumour/background (the lesion table itself is built per class from native ID maps). This step rewrites the Barts
grid class mask with the identical crop + nearest-neighbour resampling without binarisation (used by the benign-lesion
analysis of 36_external_analysis.py) and checks: (i) (class > 0) equals the grid tumour mask voxel-for-voxel; (ii)
per-class 26-connected component counts equal the grid counts of ext_lesion_table.tsv.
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
from common import PROJECT, load_step, now_utc, write_json, write_tsv  # noqa: E402
from preprocess import PreprocParams, bbox_with_margin, crop_image, resample  # noqa: E402

S1 = load_step("25_external_inputs.py")


def task(t: dict) -> dict:
    img = sitk.ReadImage(t["image_path"])
    lab, how = S1.align_label(img, sitk.ReadImage(t["label_path"]))
    liver = sitk.ReadImage(t["liver_path"])
    if liver.GetSize() != img.GetSize():
        rs = sitk.ResampleImageFilter(); rs.SetReferenceImage(img); rs.SetInterpolator(sitk.sitkNearestNeighbor); liver = rs.Execute(liver)
    else:
        liver.CopyInformation(img)
    larr = sitk.GetArrayFromImage(lab).astype(np.uint8)
    cm = sitk.GetImageFromArray(larr); cm.CopyInformation(img)
    p = PreprocParams()
    lo, hi = bbox_with_margin(sitk.GetArrayFromImage(liver), img.GetSpacing(), p.margin_mm)
    g = resample(crop_image(cm, lo, hi), p.spacing_xyz, is_mask=True)
    d = S1.OUT / "BARTS_CRL" / t["case"]
    tm = sitk.GetArrayFromImage(sitk.ReadImage(str(d / "tumor_mask.nii.gz"))) > 0
    ga = sitk.GetArrayFromImage(g)
    same_support = bool(np.array_equal(ga > 0, tm))
    counts = {}
    for c in (2, 3):
        _, n = cc3d.connected_components((ga == c).astype(np.uint8), connectivity=26, return_N=True)
        counts[c] = int(n)
    g.CopyInformation(sitk.ReadImage(str(d / "tumor_mask.nii.gz")))
    sitk.WriteImage(g, str(d / "class_mask.nii.gz"), True)
    return {"case": t["case"], "patient_id": t["patient_id"], "support_equals_tumor_mask": same_support,
            "grid_components_c2": counts[2], "grid_components_c3": counts[3], "values": ";".join(map(str, np.unique(ga)))}


def main() -> None:
    import argparse
    argparse.ArgumentParser(description="Write the Barts benign/malignant class mask on the observer grid.").parse_args()
    tasks = [t for t in S1.build_tasks() if t["cohort"] == "BARTS_CRL"]
    with ProcessPoolExecutor(16) as ex:
        rows = list(ex.map(task, tasks))
    df = pd.DataFrame(rows)
    el = pd.read_csv(PROJECT / "outputs/cohorts/ext_lesion_table.tsv", sep="\t", dtype=str)
    el = el[(el.cohort == "BARTS_CRL") & (el.status != "vanished")]
    exp = {}
    for (sc, cv), g in el.groupby(["scan_id", "class_value"]):
        comps = set()
        for x in g.grid_components.dropna():
            comps |= set(x.split(";"))
        exp[(sc, int(cv))] = len(comps)
    df["expected_c2"] = [exp.get((c, 2), 0) for c in df.case]; df["expected_c3"] = [exp.get((c, 3), 0) for c in df.case]
    df["counts_match"] = (df.grid_components_c2 == df.expected_c2) & (df.grid_components_c3 == df.expected_c3)
    write_tsv(PROJECT / "outputs/cohorts/barts_class_mask_check.tsv", df.to_dict("records"))
    summ = {"created_at": now_utc(), "n_cases": len(df), "support_equal_all": bool(df.support_equals_tumor_mask.all()),
            "counts_match_all": bool(df.counts_match.all()), "total_c2": int(df.grid_components_c2.sum()), "total_c3": int(df.grid_components_c3.sum())}
    write_json(PROJECT / "outputs/cohorts/barts_class_mask_summary.json", summ)
    print(summ)


if __name__ == "__main__":
    main()

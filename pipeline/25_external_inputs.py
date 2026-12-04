#!/usr/bin/env python3
"""External colorectal-metastasis cohorts: lesion tables (native + observer grid) and observer-grid inputs.

Cohorts: COALA (all usable image/label pairs), BARTS_CRL (220), MCT_LTDiag CRLM PVP (102 OK cases).
Observer inputs use the development-cohort preprocessing (observability/preprocess.py defaults) with the TotalSegmentator
liver mask (23_liver_masks.py) for the crop/normalisation. The development cohort is also processed with the
TotalSegmentator liver (cohort label TCIA_TSLIVER; control for the external pipeline).
Outputs: data_processed/ext_observer_input/<cohort>/<case>/{image,liver_mask,tumor_mask[,class_mask]}.nii.gz,
outputs/cohorts/ext_lesion_table.tsv, outputs/cohorts/ext_scan_table.tsv
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PROJECT, fixed_image_path, now_utc, write_json, write_tsv  # noqa: E402
from lesion_map import id_map_to_grid, map_lesions, native_components  # noqa: E402
from preprocess import PreprocParams, process_case  # noqa: E402

OUT = PROJECT / "data_processed/ext_observer_input"


def align_label(img: sitk.Image, lab: sitk.Image) -> tuple[sitk.Image, str]:
    if lab.GetSize() == img.GetSize() and np.allclose(lab.GetSpacing(), img.GetSpacing(), rtol=1e-3) and \
            np.allclose(lab.GetOrigin(), img.GetOrigin(), atol=0.5) and np.allclose(lab.GetDirection(), img.GetDirection(), atol=1e-4):
        lab2 = sitk.Image(lab)
        lab2.CopyInformation(img)
        exact = (lab.GetSpacing() == img.GetSpacing() and lab.GetOrigin() == img.GetOrigin())
        return lab2, ("identical" if exact else "copied_image_geometry_subtolerance")
    rs = sitk.ResampleImageFilter(); rs.SetReferenceImage(img); rs.SetInterpolator(sitk.sitkNearestNeighbor)
    return rs.Execute(lab), "resampled_to_image_nearest"


def work(task: dict) -> tuple[list[dict], dict]:
    cohort, case, patient = task["cohort"], task["case"], task["patient_id"]
    img = sitk.ReadImage(task["image_path"])
    lab_raw = sitk.ReadImage(task["label_path"])
    lab, how = align_label(img, lab_raw)
    liver = sitk.ReadImage(task["liver_path"])
    if liver.GetSize() != img.GetSize():
        rs = sitk.ResampleImageFilter(); rs.SetReferenceImage(img); rs.SetInterpolator(sitk.sitkNearestNeighbor)
        liver = rs.Execute(liver)
    else:
        liver.CopyInformation(img)
    larr = sitk.GetArrayFromImage(lab)
    scan = {"cohort": cohort, "patient_id": patient, "scan_id": case, "label_alignment": how,
            "native_shape": "x".join(map(str, img.GetSize())), "native_spacing": "x".join(f"{s:.4g}" for s in img.GetSpacing()),
            "label_values": ";".join(str(int(v)) for v in np.unique(larr) if v != 0),
            "liver_voxels_native": int((sitk.GetArrayFromImage(liver) > 0).sum())}
    if scan["liver_voxels_native"] == 0:
        scan["status"] = "NO_LIVER_MASK"
        return [], scan
    binmask = sitk.GetImageFromArray((larr > 0).astype(np.uint8)); binmask.CopyInformation(img)
    classmask = sitk.GetImageFromArray(larr.astype(np.uint8)); classmask.CopyInformation(img)
    p = PreprocParams()
    out = process_case(img, liver, {"tumor_mask": binmask, "class_mask": classmask}, p, OUT / cohort / case)
    garr = sitk.GetArrayFromImage(out["tumor_mask"]) > 0
    # BARTS: lesions are defined per label class (2 benign, 3 malignant; Zenodo 14004841) so that touching benign and
    # malignant regions stay separate lesions (matches the per-value component table of 05_link_nifti_pairs.py). Other cohorts: single class.
    classes = [2, 3] if cohort == "BARTS_CRL" else [None]
    sx = img.GetSpacing()
    vox_mm3 = float(np.prod(sx))
    out_rows = []
    nn_tot = ng_tot = 0
    for cv in classes:
        cm = (larr == cv) if cv is not None else (larr > 0)
        cimg = sitk.GetImageFromArray(cm.astype(np.uint8)); cimg.CopyInformation(img)
        nid, nn = native_components(cimg)
        gid_img = id_map_to_grid(nid, img, liver, p)
        glab, ng, rows = map_lesions(nid, nn, gid_img)
        if cv is None:
            assert np.array_equal(garr, glab > 0), "grid tumour mask != resampled id map"
        nn_tot += nn; ng_tot += ng
        for r in rows:
            i = r["native_index"]
            m = nid == i
            coords = np.argwhere(m)
            ext = (coords.max(0) - coords.min(0) + 1) * np.array([sx[2], sx[1], sx[0]])
            vol = float(m.sum() * vox_mm3)
            tag = f"c{cv}_" if cv is not None else ""
            mp_id = ""
            if cohort == "MCT_CRLM_PVP" and int(m.sum()) >= 5 and m.sum() * vox_mm3 >= 50:
                mp_id = f"MCT_LTDiag:{patient}:cc{i:04d}"  # multiphase lesion id (39_multiphase_lesion_features.py; native cc index; >=5 vox & >=50 mm3)
            out_rows.append({"cohort": cohort, "patient_id": patient, "scan_id": case,
                             "lesion_id_native": f"{cohort}:{patient}:{case}:{tag}ncc{i:04d}", "multiphase_lesion_id": mp_id, **r,
                             "class_value": int(cv) if cv is not None else int(np.unique(larr[m])[0]),
                             "mixed_class_component": False if cv is not None else bool(len(np.unique(larr[m])) > 1),
                             "volume_mm3": vol, "eq_diam_mm": float((6 * vol / np.pi) ** (1 / 3)),
                             "long_axis_bbox_mm": float(ext.max())})
    nn, ng = nn_tot, ng_tot
    scan.update({"status": "OK", "n_native_lesions": nn, "n_grid_lesions": ng,
                 "grid_shape": "x".join(map(str, out["image"].GetSize())),
                 "image_path_grid": str(OUT / cohort / case / "image.nii.gz"),
                 "tumor_mask_path_grid": str(OUT / cohort / case / "tumor_mask.nii.gz"),
                 "class_mask_path_grid": str(OUT / cohort / case / "class_mask.nii.gz")})
    return out_rows, scan


def build_tasks() -> list[dict]:
    s = pd.read_parquet(PROJECT / "metadata/stage2_processed_scan_table_current.parquet")
    tasks = []
    for _, r in s[(s["dataset"] == "COALA") & (s["status"].isin(["OK", "GEOMETRY_WARNING"]))].iterrows():
        tasks.append({"cohort": "COALA", "case": r["scan_id"], "patient_id": r["patient_id"],
                      "image_path": fixed_image_path("COALA", r["scan_id"], PROJECT / r["image_path"]), "label_path": str(PROJECT / r["tumor_mask_path"]),
                      "liver_path": str(PROJECT / f"data_processed/liver_masks/COALA/{r['scan_id']}.nii.gz"), "stage2_status": r["status"]})
    for _, r in s[(s["dataset"] == "BARTS_CRL") & (s["status"] == "OK")].iterrows():
        tasks.append({"cohort": "BARTS_CRL", "case": r["scan_id"], "patient_id": r["patient_id"],
                      "image_path": str(PROJECT / r["image_path"]), "label_path": str(PROJECT / r["tumor_mask_path"]),
                      "liver_path": str(PROJECT / f"data_processed/liver_masks/BARTS_CRL/{r['scan_id']}.nii.gz"), "stage2_status": r["status"]})
    m = s[(s["dataset"] == "MCT_LTDiag") & (s["diagnosis_type"] == "CRLM") & (s["status"] == "OK")]
    for _, r in m.iterrows():
        case = str(r["patient_id"])
        tasks.append({"cohort": "MCT_CRLM_PVP", "case": case, "patient_id": case,
                      "image_path": str(PROJECT / f"data_processed/master_native/MCT_LTDiag/{case}/pvp.nii.gz"),
                      "label_path": str(PROJECT / f"data_processed/master_native/MCT_LTDiag/{case}/tumor_mask_pvp.nii.gz"),
                      "liver_path": str(PROJECT / f"data_processed/liver_masks/MCT_LTDiag/{case}_pvp.nii.gz"), "stage2_status": r["status"]})
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet")
    for _, r in man.iterrows():
        tasks.append({"cohort": "TCIA_TSLIVER", "case": r["scan_id"], "patient_id": r["patient_id"],
                      "image_path": str(PROJECT / r["source_image_path"]), "label_path": str(PROJECT / r["source_tumor_mask_path"]),
                      "liver_path": str(PROJECT / f"data_processed/liver_masks/TCIA_CRLM/{r['scan_id']}.nii.gz"), "stage2_status": "OK"})
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    args = ap.parse_args()
    tasks = build_tasks()
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(work, tasks))
    lrows = [r for a, _ in res for r in a]
    srows = [b for _, b in res]
    for t, s in zip(tasks, srows):
        s["stage2_status"] = t["stage2_status"]
    write_tsv(PROJECT / "outputs/cohorts/ext_lesion_table.tsv", lrows)
    write_tsv(PROJECT / "outputs/cohorts/ext_scan_table.tsv", srows)
    df = pd.DataFrame(lrows)
    def kd(s):
        return {("|".join(map(str, k)) if isinstance(k, tuple) else str(k)): int(v) for k, v in s.items()}
    summ = {"created_at": now_utc(), "n_tasks": len(tasks),
            "scans_by_cohort": kd(pd.DataFrame(srows).groupby(["cohort", "status"]).size()) if srows else {},
            "native_lesions_by_cohort": kd(df.groupby("cohort").size()) if len(df) else {},
            "grid_status_by_cohort": kd(df.groupby(["cohort", "status"]).size()) if len(df) else {}}
    write_json(PROJECT / "outputs/cohorts/ext_inputs_summary.json", summ)
    print(summ)


if __name__ == "__main__":
    main()

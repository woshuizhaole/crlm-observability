#!/usr/bin/env python3
"""Acquisition metadata per scan and coverage matrix.

TCIA: one DICOM header (sample_file) per CT series. MCT CRLM: one header per DICOM series streamed from the raw tar.
BARTS: metadata_published.xlsx. COALA: none available.
Also scans every DICOM element (public and private, keyword/name/value text) for iterative-reconstruction,
dual-energy/spectral and noise-reduction indicators.
"""
from __future__ import annotations

import io
import re
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PROJECT, now_utc, write_json, write_tsv  # noqa: E402

TAGS = ["Manufacturer", "ManufacturerModelName", "ConvolutionKernel", "SliceThickness", "SpacingBetweenSlices",
        "PixelSpacing", "KVP", "XRayTubeCurrent", "Exposure", "ExposureTime", "CTDIvol", "FilterType",
        "SoftwareVersions", "ReconstructionDiameter", "ReconstructionAlgorithm", "SeriesDescription",
        "ContrastBolusAgent", "ImageType", "AcquisitionTime", "SeriesTime", "MultienergyCTAcquisition"]
IR_PAT = re.compile(r"iterat|asir|veo|safire|admire|idose|imr\b|aidr|dlir|truefidelity|deep ?learning|"
                    r"noise ?reduct|dual ?energy|spectral|monoenerg|\bkev\b|gemstone|gsi|dect|fast ?kv", re.I)


def header_row(ds: pydicom.Dataset) -> dict:
    row = {}
    for t in TAGS:
        v = ds.get(t, None)
        row[t] = "" if v is None else (str(list(v)) if isinstance(v, pydicom.multival.MultiValue) else str(v))
    hits = []
    for el in ds.iterall():
        if el.VR in ("OB", "OW", "UN", "SQ") and el.VR != "UN":
            continue
        try:
            txt = f"{el.keyword or ''} {el.name} {str(el.value)[:200]}"
        except Exception:
            continue
        if IR_PAT.search(txt):
            hits.append(f"{el.tag}|{el.keyword or el.name}|{str(el.value)[:80]}")
    row["ir_dect_noise_hits"] = " || ".join(hits)
    row["n_private_elements"] = sum(1 for el in ds.iterall() if el.tag.is_private)
    return row


def ir_from_kernel(manufacturer: str, kernel: str) -> str:
    """Iterative-reconstruction evidence encoded in the ConvolutionKernel value.
    Siemens writes IR as a multi-valued kernel [name, strength] (SAFIRE/ADMIRE strength 1-5) and uses I*/Q* kernel
    families for SAFIRE/ADMIRE; GE (ASiR/Veo) and Philips (iDose/IMR) do not encode IR in this field."""
    k = str(kernel); m = str(manufacturer).upper()
    vals = re.findall(r"[A-Za-z]+[0-9]*[a-z]?|[0-9]+", k)
    is_multi = k.strip().startswith("[") or "\\" in k
    if "SIEMENS" in m:
        if is_multi and len(vals) >= 2 and vals[-1].isdigit():
            return f"IR_yes_siemens_strength_{vals[-1]}"
        if vals and vals[0][:1] in ("I", "Q"):
            return "IR_yes_siemens_I/Q_kernel"
        return "IR_no_evidence_siemens_FBP_kernel" if k.strip() else "kernel_missing"
    return "not_determinable_from_kernel" if k.strip() else "kernel_missing"


def tcia_task(r: dict) -> dict:
    ds = pydicom.dcmread(str(PROJECT / r["sample_file"]), stop_before_pixels=True)
    row = header_row(ds)
    row["ir_inferred_from_kernel"] = ir_from_kernel(row["Manufacturer"], row["ConvolutionKernel"])
    return {"cohort": "TCIA_CRLM", "patient_id": r["patient_id"], "series_uid": r["series_uid"], **row}


def mct_task(case: str) -> list[dict]:
    tp = PROJECT / f"data_raw/MCT_LTDiag/dataverse_archives/{case}.tar"
    rows = []
    with tarfile.open(tp) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and "/DICOM/" in f"/{m.name.lstrip('./')}"]
        by_dir: dict[str, list] = {}
        for m in members:
            by_dir.setdefault(str(Path(m.name).parent), []).append(m)
        for sdir, mems in sorted(by_dir.items()):
            ds = None
            for mem in mems:
                try:
                    ds = pydicom.dcmread(io.BytesIO(tf.extractfile(mem).read()), stop_before_pixels=True, force=True)
                    break
                except Exception:
                    continue
            if ds is None:
                continue
            hr = header_row(ds)
            hr["ir_inferred_from_kernel"] = ir_from_kernel(hr["Manufacturer"], hr["ConvolutionKernel"])
            rows.append({"cohort": "MCT_CRLM", "patient_id": case, "series_dir": sdir, "n_dicom_files": len(mems),
                         "series_uid": str(ds.get("SeriesInstanceUID", "")), **hr})
    return rows


def main() -> None:
    series = pd.read_parquet(PROJECT / "metadata/stage2_series_metadata_current.parquet")
    scans = pd.read_parquet(PROJECT / "metadata/stage2_processed_scan_table_current.parquet")
    tscan = scans[scans["dataset"] == "TCIA_CRLM"]
    tser = series[(series["dataset"] == "TCIA_CRLM") & (series["series_uid"].isin(tscan["ct_series_uid"]))]
    tser = tser.drop_duplicates("series_uid")
    with ProcessPoolExecutor(24) as ex:
        trows = list(ex.map(tcia_task, tser.to_dict("records")))
    mcases = sorted(scans[(scans["dataset"] == "MCT_LTDiag") & (scans["diagnosis_type"] == "CRLM")]["patient_id"].astype(str))
    with ProcessPoolExecutor(24) as ex:
        mrows = [r for part in ex.map(mct_task, mcases) for r in part]
    # phase label per MCT series: contrast protocol order NC < AP < PVP < DP by AcquisitionTime (fallback SeriesTime);
    # check: the series labelled PVP must have the same slice count as the dataset's PVP NIfTI (PVP is the reference grid).
    import SimpleITK as sitk
    mdf0 = pd.DataFrame(mrows)
    for case, g in mdf0.groupby("patient_id"):
        t = g["AcquisitionTime"].where(g["AcquisitionTime"].astype(str) != "", g["SeriesTime"]).astype(str)
        order = t.sort_values(kind="stable").index.tolist() if t.str.len().gt(0).all() and len(g) == 4 and t.nunique() == 4 else []
        nz = None
        pv = PROJECT / f"data_processed/master_native/MCT_LTDiag/{case}/pvp.nii.gz"
        if pv.exists():
            nz = sitk.ReadImage(str(pv)).GetSize()[2]
        for idx in g.index:
            ph = ["nc", "art", "pvp", "delay"][order.index(idx)] if order else "not_determinable"
            mrows[idx]["phase_by_acquisition_time"] = ph
            mrows[idx]["pvp_nifti_n_slices"] = nz if nz is not None else ""
    for r in mrows:
        r.setdefault("phase_by_acquisition_time", "not_determinable")
    # n_slices of each DICOM series is not in the header; check via ImagesInAcquisition when present
    for r in mrows:
        r["pvp_check"] = (str(int(r["n_dicom_files"]) == int(r["pvp_nifti_n_slices"])) if r["phase_by_acquisition_time"] == "pvp" and str(r.get("pvp_nifti_n_slices", "")) != "" else "")
    b = pd.read_excel(PROJECT / "data_raw/BARTS_CRL/metadata_published.xlsx")
    brows = [{"cohort": "BARTS_CRL", "patient_id": str(r["case_id"]), **{k: ("" if pd.isna(v) else str(v)) for k, v in r.items()},
              "ir_inferred_from_kernel": ir_from_kernel(str(r["vendor"]), str(r["kernel"]))} for _, r in b.iterrows()]
    write_tsv(PROJECT / "outputs/cohorts/acquisition_per_scan_tcia.tsv", trows)
    write_tsv(PROJECT / "outputs/cohorts/acquisition_per_series_mct.tsv", mrows)
    write_tsv(PROJECT / "outputs/cohorts/acquisition_per_scan_barts.tsv", brows)
    # coverage matrix
    cov = []
    def add_cov(cohort, df, var, col, n_total):
        vals = df[col].astype(str).replace({"": None, "nan": None, "None": None}).dropna() if col in df.columns else pd.Series(dtype=str)
        top = vals.value_counts().head(6)
        cov.append({"cohort": cohort, "variable": var, "source_field": col, "n_nonmissing": int(len(vals)), "n_total": n_total,
                    "top_values": "; ".join(f"{k}:{v}" for k, v in top.items())})
    tdf, mdf, bdf = pd.DataFrame(trows), pd.DataFrame(mrows), pd.DataFrame(brows).astype(str)
    mcase = mdf.groupby("patient_id").first().reset_index() if len(mdf) else mdf
    varmap = [("manufacturer", "Manufacturer", "vendor"), ("model", "ManufacturerModelName", "model"),
              ("kernel", "ConvolutionKernel", "kernel"), ("slice_thickness", "SliceThickness", "thickness"),
              ("spacing_between_slices", "SpacingBetweenSlices", None), ("pixel_spacing", "PixelSpacing", None),
              ("kvp", "KVP", "kvp"), ("tube_current", "XRayTubeCurrent", "current"), ("exposure", "Exposure", "exposure"),
              ("ctdivol", "CTDIvol", "ctdi"), ("filter_type", "FilterType", "filter_type"),
              ("reconstruction_algorithm", "ReconstructionAlgorithm", None), ("software_version", "SoftwareVersions", None),
              ("multienergy_ct_acquisition", "MultienergyCTAcquisition", None), ("ir_dect_noise_keyword_hits", "ir_dect_noise_hits", None),
              ("ir_inferred_from_kernel", "ir_inferred_from_kernel", "ir_inferred_from_kernel")]
    for var, dcm, bcol in varmap:
        add_cov("TCIA_CRLM", tdf, var, dcm, len(tdf))
        add_cov("MCT_CRLM(per series)", mdf, var, dcm, len(mdf))
        if bcol:
            add_cov("BARTS_CRL", bdf, var, bcol, len(bdf))
        else:
            cov.append({"cohort": "BARTS_CRL", "variable": var, "source_field": "not in metadata_published.xlsx",
                        "n_nonmissing": 0, "n_total": len(bdf), "top_values": ""})
        cov.append({"cohort": "COALA", "variable": var, "source_field": "no acquisition metadata distributed",
                    "n_nonmissing": 0, "n_total": 20, "top_values": ""})
    # MCT per-case IR summary (case is IR if any of its 4 series is IR)
    if len(mdf):
        mdf["_ir"] = mdf["ir_inferred_from_kernel"].astype(str).str.startswith("IR_yes")
        per_case = mdf.groupby("patient_id")["_ir"].any()
        cov.append({"cohort": "MCT_CRLM(per case)", "variable": "ir_inferred_from_kernel_any_series", "source_field": "ConvolutionKernel",
                    "n_nonmissing": int(per_case.sum()), "n_total": int(len(per_case)), "top_values": f"cases with >=1 IR series: {int(per_case.sum())}"})
    write_tsv(PROJECT / "outputs/cohorts/acquisition_coverage_matrix.tsv", cov)
    write_json(PROJECT / "outputs/cohorts/acquisition_summary.json",
               {"created_at": now_utc(), "n_tcia_series": len(trows), "n_mct_series": len(mrows),
                "n_mct_cases": int(mdf["patient_id"].nunique()) if len(mdf) else 0, "n_barts": len(brows),
                "tcia_ir_hits_nonempty": int((tdf["ir_dect_noise_hits"] != "").sum()) if len(tdf) else 0,
                "mct_ir_hits_nonempty": int((mdf["ir_dect_noise_hits"] != "").sum()) if len(mdf) else 0,
                "ir_inferred_from_kernel": {"TCIA": tdf["ir_inferred_from_kernel"].value_counts().to_dict() if len(tdf) else {},
                                            "MCT_series": mdf["ir_inferred_from_kernel"].value_counts().to_dict() if len(mdf) else {},
                                            "BARTS": pd.Series([r["ir_inferred_from_kernel"] for r in brows]).value_counts().to_dict()}})
    print("done", len(trows), len(mrows), len(brows))


if __name__ == "__main__":
    main()

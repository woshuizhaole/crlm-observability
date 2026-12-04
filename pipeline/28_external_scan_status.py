#!/usr/bin/env python3
"""Patient-level lesion status of the Barts cohort and geometry flags of the external scans.

barts_patient_status.tsv: malignant_present / benign_only / no_annotated_lesion per Barts examination (from the per-class
lesion table of 25_external_inputs.py); ext_scan_flags.tsv: NIfTI z spacing vs the provider-recorded slice thickness
(Barts), flagged when inconsistent by more than a factor of 2. Both are used by 36_external_analysis.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PROJECT, write_tsv  # noqa: E402


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    ext_s = pd.read_csv(PROJECT / "outputs/cohorts/ext_scan_table.tsv", sep="\t", dtype=str)
    ext_l = pd.read_csv(PROJECT / "outputs/cohorts/ext_lesion_table.tsv", sep="\t", dtype={"patient_id": str, "scan_id": str})
    barts = pd.read_excel(PROJECT / "data_raw/BARTS_CRL/metadata_published.xlsx")
    # BARTS patient-level status
    bst = []
    for pid in sorted(barts["case_id"].astype(str)):
        cls = set(ext_l[(ext_l["cohort"] == "BARTS_CRL") & (ext_l["patient_id"].astype(str) == pid)]["class_value"].astype(int))
        bst.append({"patient_id": pid, "status": "malignant_present" if 3 in cls else ("benign_only" if 2 in cls else "no_annotated_lesion"),
                    "n_malignant": int(((ext_l["cohort"] == "BARTS_CRL") & (ext_l["patient_id"].astype(str) == pid) & (ext_l["class_value"] == 3)).sum()),
                    "n_benign": int(((ext_l["cohort"] == "BARTS_CRL") & (ext_l["patient_id"].astype(str) == pid) & (ext_l["class_value"] == 2)).sum())})
    write_tsv(PROJECT / "outputs/cohorts/barts_patient_status.tsv", bst)
    # geometry flags for external scans: NIfTI z spacing vs provider-recorded slice thickness (Barts)
    flags = []
    bth = dict(zip(barts["case_id"].astype(str), pd.to_numeric(barts["thickness"], errors="coerce")))
    for _, r in ext_s.iterrows():
        z = float(str(r["native_spacing"]).split("x")[2])
        rec = bth.get(str(r["patient_id"])) if r["cohort"] == "BARTS_CRL" else np.nan
        ratio = z / rec if rec and np.isfinite(rec) else np.nan
        flags.append({"cohort": r["cohort"], "patient_id": r["patient_id"], "scan_id": r["scan_id"], "nifti_z_spacing_mm": z,
                      "recorded_slice_thickness_mm": rec, "ratio": ratio,
                      "outlier_spacing": bool(np.isfinite(ratio) and (ratio > 2 or ratio < 0.5)),
                      "note": "z spacing inconsistent with recorded thickness by >2x; kept, 36_external_analysis.py reports a sensitivity analysis without it"
                      if np.isfinite(ratio) and (ratio > 2 or ratio < 0.5) else ""})
    write_tsv(PROJECT / "outputs/cohorts/ext_scan_flags.tsv", flags)
    print("done", len(bst), len(flags))


if __name__ == "__main__":
    main()

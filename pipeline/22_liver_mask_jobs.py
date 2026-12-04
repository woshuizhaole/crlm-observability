#!/usr/bin/env python3
"""Job table for the TotalSegmentator liver masks (TCIA 197, COALA usable, BARTS 220, MCT CRLM 102 x 4 phases)
-> jobs/liver_masks.tsv (input of 23_liver_masks.py and 24_liver_mask_agreement.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PROJECT, fixed_image_path, write_tsv  # noqa: E402


def main() -> None:
    import argparse
    argparse.ArgumentParser(description="Build the TotalSegmentator liver-mask job table.").parse_args()
    s = pd.read_parquet(PROJECT / "metadata/stage2_processed_scan_table_current.parquet")
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet")
    rows = []
    for _, r in man.iterrows():
        rows.append({"cohort": "TCIA_CRLM", "case_key": r["scan_id"], "image_path": str(PROJECT / r["source_image_path"]),
                     "out_path": str(PROJECT / f"data_processed/liver_masks/TCIA_CRLM/{r['scan_id']}.nii.gz")})
    for _, r in s[(s.dataset == "COALA") & s.status.isin(["OK", "GEOMETRY_WARNING"])].iterrows():
        rows.append({"cohort": "COALA", "case_key": r["scan_id"], "image_path": fixed_image_path("COALA", r["scan_id"], PROJECT / r["image_path"]),
                     "out_path": str(PROJECT / f"data_processed/liver_masks/COALA/{r['scan_id']}.nii.gz")})
    for _, r in s[(s.dataset == "BARTS_CRL") & (s.status == "OK")].iterrows():
        rows.append({"cohort": "BARTS_CRL", "case_key": r["scan_id"], "image_path": str(PROJECT / r["image_path"]),
                     "out_path": str(PROJECT / f"data_processed/liver_masks/BARTS_CRL/{r['scan_id']}.nii.gz")})
    m = s[(s.dataset == "MCT_LTDiag") & (s.diagnosis_type == "CRLM") & (s.status == "OK")]
    for _, r in m.iterrows():
        case = str(r["patient_id"])
        for ph in ["pvp", "nc", "art", "delay"]:
            rows.append({"cohort": "MCT_LTDiag", "case_key": f"{case}_{ph}",
                         "image_path": str(PROJECT / f"data_processed/master_native/MCT_LTDiag/{case}/{ph}.nii.gz"),
                         "out_path": str(PROJECT / f"data_processed/liver_masks/MCT_LTDiag/{case}_{ph}.nii.gz")})
    write_tsv(PROJECT / "jobs/liver_masks.tsv", rows)
    print(pd.DataFrame(rows).groupby("cohort").size().to_dict(), len(rows))


if __name__ == "__main__":
    main()

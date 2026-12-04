#!/usr/bin/env python3
"""Download the development cohort (TCIA Colorectal-Liver-Metastases, via the NCI Imaging Data Commons) and its clinical
tables. The optional HCC-TACE-Seg steps are not needed for the reported analyses (use --steps crlm clinical).

DICOM series are written to data_raw/TCIA_CRLM/<PatientID>/<StudyUID>/<Modality>_<SeriesUID>/ and the series list to
metadata/tcia_crlm_idc_series.tsv (input of 03_build_index.py)."""

from __future__ import annotations

import sys
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pydicom
from idc_index import index


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
RAW = PROJECT_ROOT / "data_raw"
METADATA = PROJECT_ROOT / "metadata"
REPORTS = PROJECT_ROOT / "reports" / "qc"
MANIFEST = PROJECT_ROOT / "data" / "manifests" / "DATA_MANIFEST.tsv"
DIR_TEMPLATE = "%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_tsv(path: Path, rows: list[dict[str, Any]] | pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, pd.DataFrame):
        rows.to_csv(path, sep="\t", index=False)
        return
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def select_series(client: index.IDCClient, query: str, out_path: Path) -> pd.DataFrame:
    df = client.sql_query(query)
    write_tsv(out_path, df)
    return df


def download_series(
    client: index.IDCClient,
    series_uids: list[str],
    download_dir: Path,
    dry_run: bool,
    label: str,
) -> dict[str, Any]:
    download_dir.mkdir(parents=True, exist_ok=True)
    unique = sorted(set(series_uids))
    print(json.dumps({"label": label, "series": len(unique), "download_dir": str(download_dir), "dry_run": dry_run}), flush=True)
    if unique:
        client.download_from_selection(
            downloadDir=str(download_dir),
            seriesInstanceUID=unique,
            dry_run=dry_run,
            quiet=False,
            show_progress_bar=True,
            use_s5cmd_sync=True,
            dirTemplate=DIR_TEMPLATE,
            source_bucket_location="aws",
        )
    return {"label": label, "series": len(unique), "download_dir": str(download_dir)}


def collect_series_instance_uids(ds: pydicom.Dataset) -> set[str]:
    out: set[str] = set()

    def walk(obj: pydicom.Dataset) -> None:
        for elem in obj:
            if elem.keyword == "SeriesInstanceUID":
                out.add(str(elem.value))
            elif elem.VR == "SQ":
                for item in elem.value:
                    walk(item)

    walk(ds)
    return out


def parse_hcc_referenced_ct(client: index.IDCClient, seg_df: pd.DataFrame, seg_root: Path) -> pd.DataFrame:
    ct_df = client.sql_query(
        """select * from "index" where collection_id='hcc_tace_seg' and Modality='CT'"""
    )
    ct_uid_set = set(ct_df["SeriesInstanceUID"].astype(str))
    records: list[dict[str, Any]] = []
    seg_files = sorted(seg_root.rglob("*.dcm"))
    seg_lookup = {str(row.SeriesInstanceUID): row for row in seg_df.itertuples()}

    for path in seg_files:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        seg_uid = str(getattr(ds, "SeriesInstanceUID", ""))
        nested = collect_series_instance_uids(ds)
        referenced = sorted((nested - {seg_uid}) & ct_uid_set)
        seg_row = seg_lookup.get(seg_uid)
        fallback = False
        if not referenced and seg_row is not None:
            fallback = True
            same_study = ct_df[ct_df["StudyInstanceUID"] == getattr(seg_row, "StudyInstanceUID")]
            referenced = sorted(same_study["SeriesInstanceUID"].astype(str).unique())
        for uid in referenced:
            ct_row = ct_df[ct_df["SeriesInstanceUID"] == uid].iloc[0].to_dict()
            records.append(
                {
                    "seg_series_uid": seg_uid,
                    "seg_file": rel_path(path),
                    "ct_series_uid": uid,
                    "fallback_same_study": str(fallback),
                    "PatientID": ct_row.get("PatientID", ""),
                    "StudyInstanceUID": ct_row.get("StudyInstanceUID", ""),
                    "SeriesDescription": ct_row.get("SeriesDescription", ""),
                    "instanceCount": ct_row.get("instanceCount", ""),
                    "series_size_MB": ct_row.get("series_size_MB", ""),
                }
            )
    return pd.DataFrame(records).drop_duplicates() if records else pd.DataFrame()


def download_clinical_tables(client: index.IDCClient) -> dict[str, Any]:
    out_dir = RAW / "IDC_clinical_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"clinical_index_available": False, "tables": []}
    try:
        client.fetch_index("clinical_index")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    clinical_index = getattr(client, "clinical_index", None)
    if clinical_index is None:
        result["error"] = "clinical_index not loaded"
        return result
    result["clinical_index_available"] = True
    selected = clinical_index[
        clinical_index["collection_id"].isin(["colorectal_liver_metastases", "hcc_tace_seg"])
    ]
    write_tsv(METADATA / "idc_stage1_clinical_index.tsv", selected)
    for table_name in sorted(selected["table_name"].dropna().unique()):
        df = client.get_clinical_table(table_name)
        if df is None:
            result["tables"].append({"table_name": table_name, "status": "MISSING"})
            continue
        safe = table_name.replace("/", "_")
        parquet_path = out_dir / f"{safe}.parquet"
        csv_path = out_dir / f"{safe}.csv"
        df.to_parquet(parquet_path, index=False)
        df.to_csv(csv_path, index=False)
        result["tables"].append(
            {
                "table_name": table_name,
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
                "parquet": rel_path(parquet_path),
                "csv": rel_path(csv_path),
                "status": "DOWNLOADED",
            }
        )
    return result


def update_manifest(summary: dict[str, Any]) -> None:
    if not MANIFEST.exists():
        return
    rows = read_tsv(MANIFEST)
    now = utc_now()
    status_map = {
        "TCIA_CRLM": summary.get("tcia_crlm", {}),
        "HCC_TACE_SEG": summary.get("hcc_tace_seg", {}),
    }
    for row in rows:
        ds = row["dataset_name"]
        if ds not in status_map:
            continue
        info = status_map[ds]
        row["downloaded_at"] = now
        row["actual_files"] = str(info.get("dicom_files", ""))
        row["status"] = info.get("status", row.get("status", ""))
        row["notes"] = row.get("notes", "") + f"; idc_download_at={now}; {json.dumps(info, ensure_ascii=False)}"
    write_tsv(MANIFEST, rows)


def count_dicom(root: Path) -> int:
    return sum(1 for _ in root.rglob("*.dcm"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", default=["crlm", "hcc", "clinical"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    client = index.IDCClient()
    summary: dict[str, Any] = {"created_at": utc_now(), "dry_run": args.dry_run}

    if "crlm" in args.steps:
        crlm_df = select_series(
            client,
            """select * from "index" where collection_id='colorectal_liver_metastases' order by PatientID, StudyInstanceUID, Modality, SeriesInstanceUID""",
            METADATA / "tcia_crlm_idc_series.tsv",
        )
        download_series(client, crlm_df["SeriesInstanceUID"].astype(str).tolist(), RAW / "TCIA_CRLM", args.dry_run, "TCIA_CRLM_all")
        summary["tcia_crlm"] = {
            "series": int(crlm_df.shape[0]),
            "expected_instances": int(crlm_df["instanceCount"].sum()),
            "expected_size_MB": float(crlm_df["series_size_MB"].sum()),
            "dicom_files": count_dicom(RAW / "TCIA_CRLM") if not args.dry_run else 0,
            "status": "DOWNLOADED_QC_PENDING" if not args.dry_run else "DRY_RUN",
        }

    if "hcc" in args.steps:
        seg_df = select_series(
            client,
            """select * from "index" where collection_id='hcc_tace_seg' and Modality='SEG' and analysis_result_id is null order by PatientID, StudyInstanceUID, SeriesInstanceUID""",
            METADATA / "hcc_tace_seg_original_seg_series.tsv",
        )
        hcc_root = RAW / "HCC_TACE_SEG"
        download_series(client, seg_df["SeriesInstanceUID"].astype(str).tolist(), hcc_root, args.dry_run, "HCC_TACE_SEG_original_SEG")
        ct_ref_df = pd.DataFrame()
        if not args.dry_run:
            ct_ref_df = parse_hcc_referenced_ct(client, seg_df, hcc_root)
            write_tsv(METADATA / "hcc_tace_seg_referenced_ct_series.tsv", ct_ref_df)
            if ct_ref_df.empty:
                raise SystemExit("No referenced HCC CT series were found after SEG parsing.")
            download_series(
                client,
                ct_ref_df["ct_series_uid"].astype(str).drop_duplicates().tolist(),
                hcc_root,
                args.dry_run,
                "HCC_TACE_SEG_referenced_CT",
            )
        summary["hcc_tace_seg"] = {
            "seg_series": int(seg_df.shape[0]),
            "referenced_ct_series": int(ct_ref_df["ct_series_uid"].nunique()) if not ct_ref_df.empty else 0,
            "fallback_same_study_rows": int((ct_ref_df.get("fallback_same_study", pd.Series(dtype=str)) == "True").sum())
            if not ct_ref_df.empty
            else 0,
            "dicom_files": count_dicom(hcc_root) if not args.dry_run else 0,
            "status": "DOWNLOADED_QC_PENDING" if not args.dry_run else "DRY_RUN",
        }

    if "clinical" in args.steps:
        summary["clinical"] = download_clinical_tables(client)

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "stage1_idc_download_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    update_manifest(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

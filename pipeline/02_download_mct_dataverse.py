#!/usr/bin/env python3
"""Download the four-phase cohort (MCT-LTDiag) from Harvard Dataverse with resume and MD5 checks.

Files are written to data_raw/MCT_LTDiag/dataverse_archives/."""

from __future__ import annotations

import sys
import argparse
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
RAW = PROJECT_ROOT / "data_raw" / "MCT_LTDiag" / "dataverse_archives"
METADATA = PROJECT_ROOT / "metadata"
REPORTS = PROJECT_ROOT / "reports" / "qc"
MANIFEST = PROJECT_ROOT / "data" / "manifests" / "DATA_MANIFEST.tsv"
PERSISTENT_ID = "doi:10.7910/DVN/S3RW15"
DATASET_URL = f"https://dataverse.harvard.edu/api/datasets/:persistentId?persistentId={PERSISTENT_ID}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def fetch_file_table(api_token: str | None) -> list[dict[str, str]]:
    headers = {"X-Dataverse-key": api_token} if api_token else {}
    response = requests.get(DATASET_URL, headers=headers, timeout=120)
    response.raise_for_status()
    latest = response.json()["data"]["latestVersion"]
    rows: list[dict[str, str]] = []
    for item in latest["files"]:
        data_file = item["dataFile"]
        file_id = str(data_file["id"])
        rows.append(
            {
                "file_id": file_id,
                "filename": data_file.get("filename", ""),
                "contentType": data_file.get("contentType", ""),
                "filesize": str(data_file.get("filesize", "")),
                "md5": data_file.get("md5", ""),
                "persistentId": data_file.get("persistentId", ""),
                "description": item.get("description", ""),
                "directoryLabel": item.get("directoryLabel", ""),
                "categories": ";".join(item.get("categories", [])),
                "download_url": (
                    f"https://dataverse.harvard.edu/api/access/datafile/{file_id}?format=original"
                    if data_file.get("filename", "").endswith(".tab")
                    else f"https://dataverse.harvard.edu/api/access/datafile/{file_id}"
                ),
                "dataset_version": f"{latest.get('versionNumber')}.{latest.get('versionMinorNumber')}",
                "releaseTime": latest.get("releaseTime", ""),
            }
        )
    write_tsv(METADATA / "mct_ltdiag_dataverse_files.tsv", rows)
    return rows


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024 * 8), b""):
            h.update(chunk)
    return h.hexdigest()


def curl_one(row: dict[str, str], api_token: str | None) -> dict[str, str]:
    RAW.mkdir(parents=True, exist_ok=True)
    out_path = RAW / row["filename"]
    if out_path.exists() and row["md5"]:
        observed = md5_file(out_path)
        if observed == row["md5"]:
            print("SKIP", row["filename"], "md5_ok", flush=True)
            return {
                "file_id": row["file_id"],
                "filename": row["filename"],
                "path": rel_path(out_path),
                "expected_size": row["filesize"],
                "actual_size": str(out_path.stat().st_size),
                "expected_md5": row["md5"],
                "observed_md5": observed,
                "status": "DOWNLOADED",
                "returncode": "0",
                "stderr_tail": "preexisting_md5_ok",
            }
    cmd = [
        "curl",
        "-L",
        "-C",
        "-",
        "--fail",
        "--retry",
        "20",
        "--retry-all-errors",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1024",
        "--speed-time",
        "300",
        "--silent",
        "--show-error",
    ]
    if api_token:
        cmd.extend(["-H", f"X-Dataverse-key: {api_token}"])
    cmd.extend(["-o", str(out_path), row["download_url"]])
    print("START", row["filename"], row["filesize"], flush=True)
    proc = subprocess.run(cmd, cwd=str(DATA_ROOT), text=True, capture_output=True)
    status = "DOWNLOADED" if proc.returncode == 0 and out_path.exists() else "FAILED_DOWNLOAD"
    observed_md5 = md5_file(out_path) if out_path.exists() else ""
    if status == "DOWNLOADED" and row["md5"] and observed_md5 != row["md5"]:
        status = "FAILED_MD5"
    if status.startswith("FAILED"):
        print("FAILED", row["filename"], proc.returncode, proc.stderr[-1000:], flush=True)
    else:
        print("DONE", row["filename"], out_path.stat().st_size, flush=True)
    return {
        "file_id": row["file_id"],
        "filename": row["filename"],
        "path": rel_path(out_path),
        "expected_size": row["filesize"],
        "actual_size": str(out_path.stat().st_size) if out_path.exists() else "0",
        "expected_md5": row["md5"],
        "observed_md5": observed_md5,
        "status": status,
        "returncode": str(proc.returncode),
        "stderr_tail": proc.stderr[-1000:],
    }


def update_manifest(qc: list[dict[str, str]]) -> None:
    if not MANIFEST.exists():
        return
    rows = read_tsv(MANIFEST)
    passed = [r for r in qc if r["status"] == "DOWNLOADED"]
    now = utc_now()
    for row in rows:
        if row["dataset_name"] != "MCT_LTDiag":
            continue
        row["downloaded_at"] = now if len(passed) == len(qc) else row.get("downloaded_at", "")
        row["raw_path"] = "data_raw/MCT_LTDiag"
        row["file_size"] = str(sum(int(r["actual_size"]) for r in qc))
        row["md5_or_sha256"] = ""
        row["expected_files"] = f"dataverse_file_count={len(qc)}; required=all v3.1 archives and metadata available from DOI {PERSISTENT_ID}"
        row["actual_files"] = str(len(passed))
        row["status"] = "DOWNLOADED_QC_PASS" if len(passed) == len(qc) else "DOWNLOADED_QC_FAILED"
        row["notes"] = row.get("notes", "") + f"; mct_dataverse_qc_at={now}; pass={len(passed)}/{len(qc)}"
    write_tsv(MANIFEST, rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--api-token", default="")
    args = parser.parse_args()

    api_token = args.api_token or None
    rows = fetch_file_table(api_token)
    summary = {
        "created_at": utc_now(),
        "persistent_id": PERSISTENT_ID,
        "files": len(rows),
        "total_bytes": sum(int(r["filesize"] or 0) for r in rows),
        "file_table": str(METADATA / "mct_ltdiag_dataverse_files.tsv"),
        "dry_run": args.dry_run,
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.dry_run:
        return
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(curl_one, row, api_token) for row in rows]
        qc = [future.result() for future in as_completed(futures)]
    qc.sort(key=lambda r: r["filename"])
    write_tsv(METADATA / "mct_ltdiag_download_qc.tsv", qc)
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary.update(
        {
            "pass": sum(r["status"] == "DOWNLOADED" for r in qc),
            "failed": sum(r["status"] != "DOWNLOADED" for r in qc),
            "qc_path": str(METADATA / "mct_ltdiag_download_qc.tsv"),
        }
    )
    (REPORTS / "stage1_mct_dataverse_qc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    update_manifest(qc)
    print(json.dumps(summary, indent=2), flush=True)
    if summary["failed"]:
        raise SystemExit(f"{summary['failed']} MCT-LTDiag files failed QC.")


if __name__ == "__main__":
    main()

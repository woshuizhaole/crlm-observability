#!/usr/bin/env python3
"""TotalSegmentator liver masks (task 'total', roi_subset=['liver'], default full-resolution model, no --fast).

Processes a shard of a job table (cohort, case_key, image_path, out_path; jobs/liver_masks.tsv from 22_liver_mask_jobs.py).
Resumable: existing outputs are skipped. Masks are written to data_processed/liver_masks/<cohort>/<case>.nii.gz.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PROJECT, now_utc, write_tsv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs-table", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n-shards", type=int, required=True)
    ap.add_argument("--task", default="total")
    ap.add_argument("--roi", default="liver")
    args = ap.parse_args()
    os.environ.setdefault("TOTALSEG_HOME_DIR", str(PROJECT / "external_models/totalsegmentator"))
    from totalsegmentator.python_api import totalsegmentator
    jobs = pd.read_csv(args.jobs_table, sep="\t", dtype=str)
    jobs = jobs.iloc[args.shard::args.n_shards]
    rows = []
    for _, j in jobs.iterrows():
        out = Path(j["out_path"])
        if out.exists():
            rows.append({**j.to_dict(), "status": "EXISTS", "seconds": 0})
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        (PROJECT / "tmp").mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=str(PROJECT / "tmp")))
        try:
            if args.task == "total":
                totalsegmentator(j["image_path"], str(tmp), roi_subset=[args.roi], device="gpu", quiet=True)
                src = tmp / f"{args.roi}.nii.gz"
            else:
                totalsegmentator(j["image_path"], str(tmp), task=args.task, device="gpu", quiet=True)
                src = tmp / f"{args.roi}.nii.gz"
            shutil.move(str(src), str(out))
            status = "OK"
        except Exception as exc:  # noqa: BLE001
            status = f"FAILED:{type(exc).__name__}:{str(exc)[:200]}"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        rows.append({**j.to_dict(), "status": status, "seconds": round(time.time() - t0, 1)})
        print(f"[{now_utc()}] {j['cohort']} {j['case_key']} {status} {rows[-1]['seconds']}s", flush=True)
    write_tsv(PROJECT / f"outputs/cohorts/liver_mask_runs/{Path(args.jobs_table).stem}_shard{args.shard}.tsv", rows)


if __name__ == "__main__":
    main()

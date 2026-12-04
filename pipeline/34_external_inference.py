#!/usr/bin/env python3
"""External cohorts: the 15 ensemble models (unchanged) applied to every usable external scan.

One job = one family/fold model applied to every usable external scan (COALA, BARTS_CRL, MCT_CRLM_PVP) prepared by
25_external_inputs.py (identical observer preprocessing, TotalSegmentator liver mask). External data never took part in
training or model selection, so all 15 models are applied to every scan. Saves fp16 probability (npz) and binary
(>= 0.5, nii.gz): raw_outputs/external/primary/<family>/fold_<k>/<cohort>/<scan_id>.{npz,nii.gz}
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import OBSERVER_RUN_TAGS, PROJECT, now_utc, write_tsv  # noqa: E402
from infer import load_model, predict_prob, read_image, save_outputs  # noqa: E402

COHORTS = ["COALA", "BARTS_CRL", "MCT_CRLM_PVP"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--weights", default="primary", choices=["primary"])
    a = ap.parse_args()
    dev = torch.device("cuda")
    ck = PROJECT / "models/observer_bank" / a.family / f"fold_{a.fold}" / OBSERVER_RUN_TAGS[a.family][a.fold] / "best.pt"
    model = load_model(a.family, ck, dev)
    st = pd.read_csv(PROJECT / "outputs/cohorts/ext_scan_table.tsv", sep="\t", dtype=str)
    st = st[st.cohort.isin(COHORTS) & (st.status == "OK")].sort_values(["cohort", "scan_id"])
    rows = []
    for _, r in st.iterrows():
        d = PROJECT / f"raw_outputs/external/{a.weights}/{a.family}/fold_{a.fold}/{r['cohort']}"
        pp, bp = d / f"{r['scan_id']}.npz", d / f"{r['scan_id']}.nii.gz"
        if pp.exists() and bp.exists():
            continue
        t0 = time.time()
        img, ref = read_image(Path(r["image_path_grid"]))
        prob = predict_prob(model, img.astype(np.float32), dev, amp=True)
        b = save_outputs(prob, ref, pp, bp)
        rows.append({"weights": a.weights, "family": a.family, "fold": a.fold, "cohort": r["cohort"], "scan_id": r["scan_id"],
                     "shape": "x".join(map(str, prob.shape)), "n_vox_pred": int(b.sum()), "seconds": round(time.time() - t0, 2)})
    write_tsv(PROJECT / f"outputs/external/infer_parts/{a.weights}_{a.family}_fold{a.fold}.tsv", rows)
    print({"done": now_utc(), "family": a.family, "fold": a.fold, "n_scans": len(rows), "checkpoint": str(ck)})


if __name__ == "__main__":
    main()

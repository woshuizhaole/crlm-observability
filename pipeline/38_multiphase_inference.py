#!/usr/bin/env python3
"""Multiphase condition B: the 15 portal-venous ensemble models applied unchanged to every MCT-LTDiag CRLM case and phase
(observer-grid inputs from 37_prepare_multiphase_inputs.py; PVP liver mask for crop/normalisation).
One job = one family/fold model over 102 cases x 4 phases. Output:
raw_outputs/multiphase/B/<family>/fold_<k>/<phase>/<case>.{npz,nii.gz}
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

PHASES = ["nc", "art", "pvp", "delay"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    ck = PROJECT / "models/observer_bank" / a.family / f"fold_{a.fold}" / OBSERVER_RUN_TAGS[a.family][a.fold] / "best.pt"
    model = load_model(a.family, ck, dev)
    man = pd.read_csv(PROJECT / "outputs/multiphase/mct_phase_input_manifest_all.tsv", sep="\t", dtype=str)
    rows = []
    for _, r in man.sort_values(["patient_id", "phase"]).iterrows():
        d = PROJECT / f"raw_outputs/multiphase/B/{a.family}/fold_{a.fold}/{r['phase']}"
        pp, bp = d / f"{r['patient_id']}.npz", d / f"{r['patient_id']}.nii.gz"
        if pp.exists() and bp.exists():
            continue
        t0 = time.time()
        img, ref = read_image(Path(r["image_path"]))
        prob = predict_prob(model, img.astype(np.float32), dev, amp=True)
        b = save_outputs(prob, ref, pp, bp)
        rows.append({"family": a.family, "fold": a.fold, "patient_id": r["patient_id"], "phase": r["phase"], "n_vox_pred": int(b.sum()),
                     "seconds": round(time.time() - t0, 2)})
    write_tsv(PROJECT / f"outputs/multiphase/infer_B_parts/{a.family}_fold{a.fold}.tsv", rows)
    print({"done": now_utc(), "family": a.family, "fold": a.fold, "n": len(rows)})


if __name__ == "__main__":
    main()

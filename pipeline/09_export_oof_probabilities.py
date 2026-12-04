#!/usr/bin/env python3
"""Export the out-of-fold probability maps of the 15 observer-ensemble models with the shared inference module.

For one family/fold: load best.pt (pipeline/08_train_observer.py, tag 'primary'), run sliding-window inference on the
fold's held-out cases (manifest fold == k) and save the tumour probability (float16 npz, used for threshold sweeps)
and the binary map at 0.5 (nii.gz, thresholded from float32 probabilities; the operating-point binaries used by the
detection, sensitivity and stricter-operating-point analyses) to raw_outputs/oof_{prob,bin}/<out-tag>/<family>/fold_<k>/.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--out-tag", default="primary")
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet")
    man = man[man["fold"].astype(int) == args.fold].sort_values(["patient_id", "scan_id"])
    ck = PROJECT / "models/observer_bank" / args.family / f"fold_{args.fold}" / OBSERVER_RUN_TAGS[args.family][args.fold] / args.checkpoint
    model = load_model(args.family, ck, dev)
    rows = []
    for _, r in man.iterrows():
        t0 = time.time()
        img, ref = read_image(PROJECT / r["image_path"])
        prob = predict_prob(model, img.astype(np.float32), dev, amp=True)
        pp = PROJECT / "raw_outputs/oof_prob" / args.out_tag / args.family / f"fold_{args.fold}" / f"{r['scan_id']}.npz"
        bp = PROJECT / "raw_outputs/oof_bin" / args.out_tag / args.family / f"fold_{args.fold}" / f"{r['scan_id']}.nii.gz"
        binary = save_outputs(prob, ref, pp, bp)
        near = int(((prob > 0.49) & (prob < 0.51)).sum())
        rows.append({"family": args.family, "fold": args.fold, "checkpoint": args.checkpoint,
                     "patient_id": r["patient_id"], "scan_id": r["scan_id"], "shape": "x".join(map(str, prob.shape)),
                     "n_vox_pred": int(binary.sum()), "n_vox_prob_0p49_0p51": near, "seconds": round(time.time() - t0, 2)})
    out = PROJECT / "outputs/oof_export" / f"{args.out_tag}_{args.family}_fold{args.fold}_{Path(args.checkpoint).stem}.tsv"
    write_tsv(out, rows)
    print({"done": now_utc(), "family": args.family, "fold": args.fold, "n_cases": len(rows),
           "peak_mem_mb": int(torch.cuda.max_memory_allocated() / 2**20)})


if __name__ == "__main__":
    main()

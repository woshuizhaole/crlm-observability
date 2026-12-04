#!/usr/bin/env python3
"""Train one observer (family x outer fold) under the nested protocol and export outer-fold OOF predictions.

Same training as 08_train_observer.py except: (1) the validation set used for early stopping and best-checkpoint
selection is an inner validation split (20% of the outer-training patients, stratified by lesion count clipped to 4,
seed = inner_seed + fold), so the exported outer fold is never used for training or selection; (2) validations before
--min-select-epoch are logged but are not selection candidates and do not count towards patience (an untrained model can
predict near-all-foreground, giving lesion recall ~1 and a degenerate selection score). Dataset/patch sampling,
augmentation, loss, optimizer, AMP, val_every, patience, score definition and OOF export from best.pt are unchanged.
Arrays are read from an uncompressed .npy cache that is bit-identical to the NIfTI arrays (checked at start-up).

Used for (a) the development cohort (--manifest metadata/stage3_tcia_crlm_observer_manifest_current.parquet): the three
families with seeds 20260609 and 20261609 and the four additional families (seed 20260609), and (b) the phase-specific
observers of the multiphase analysis (--manifest data_processed/mct_phase_input/manifest_<phase>.tsv from
37_prepare_multiphase_inputs.py): C1 with --init-checkpoint models/observer_bank/<family>/fold_<k>/primary/best.pt,
C2 from random initialisation. Runs trained from random initialisation use --min-select-epoch 50. Batch size / workers:
SegResNet 2/4, DynUNet 1/3, SwinUNETR 1/2, additional families 2/4. See README for the run layout.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PROJECT, now_utc, write_json, write_tsv  # noqa: E402
from infer import build_model  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT / q


def cache_paths(path: str) -> Path:
    src = resolve(path)
    rel = str(src).replace("/", "__").replace(".nii.gz", "")
    return PROJECT / "data_processed/npy_cache" / f"{rel}.npy"


def load_arr(path: str, kind: str) -> np.ndarray:
    c = cache_paths(path)
    if c.exists():
        return np.load(c)
    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(resolve(path))))
    arr = arr.astype(np.float32) if kind == "image" else (arr > 0).astype(np.int64)
    c.parent.mkdir(parents=True, exist_ok=True)
    import os, uuid
    tmp = c.with_name(c.stem + f".tmp_{os.getpid()}_{uuid.uuid4().hex}.npy")
    np.save(tmp, arr)
    tmp.rename(c)
    return arr


def crop_pad(arr, center, size, pad_value):
    slices, pads = [], []
    for dim, want, c in zip(arr.shape, size, center):
        start = int(c) - want // 2
        end = start + want
        slices.append(slice(max(0, start), min(dim, end)))
        pads.append((max(0, -start), max(0, end - dim)))
    return np.pad(arr[tuple(slices)], pads, mode="constant", constant_values=pad_value)


class ObserverPatchDataset(Dataset):
    """Verbatim copy of stage3_train_observer.py:73-117 except array loading (bit-identical cache)."""

    def __init__(self, frame, patch_size, train, seed):
        self.frame = frame.reset_index(drop=True)
        self.patch_size = patch_size
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        image = load_arr(row["image_path"], "image").astype(np.float32)
        label = (load_arr(row["tumor_mask_path"], "label") > 0).astype(np.int64)
        pos = np.argwhere(label > 0)
        if self.train:
            if pos.size > 0 and self.rng.random() < 0.75:
                center = pos[self.rng.integers(0, len(pos))]
                center = center + self.rng.integers(-16, 17, size=3)
            else:
                center = np.array([self.rng.integers(0, s) for s in image.shape])
        else:
            center = np.array(image.shape) // 2
        x = crop_pad(image, center, self.patch_size, pad_value=-5.0)
        y = crop_pad(label, center, self.patch_size, pad_value=0)
        if self.train:
            for axis in range(3):
                if self.rng.random() < 0.5:
                    x = np.flip(x, axis=axis).copy()
                    y = np.flip(y, axis=axis).copy()
            if self.rng.random() < 0.2:
                x = np.clip(x + self.rng.normal(0, 0.05, size=x.shape).astype(np.float32), -5, 5)
            if self.rng.random() < 0.2:
                gamma = float(self.rng.uniform(0.8, 1.25))
                x01 = (np.clip(x, -5, 5) + 5) / 10
                x = (np.power(x01, gamma) * 10 - 5).astype(np.float32)
        return {"image": torch.from_numpy(x[None].astype(np.float32)), "label": torch.from_numpy(y[None].astype(np.int64))}


def dice_and_recall(pred, label):
    pred = pred > 0
    label = label > 0
    inter = float(np.logical_and(pred, label).sum())
    denom = float(pred.sum() + label.sum())
    dice = (2 * inter / denom) if denom else 1.0
    labeled, n = cc3d.connected_components(label.astype(np.uint8), connectivity=26, return_N=True)
    if n == 0:
        return dice, 1.0
    detected = sum(1 for c in range(1, n + 1) if np.logical_and(labeled == c, pred).any())
    return dice, detected / n


@torch.no_grad()
def validate(model, frame, device, roi, amp):
    model.eval()
    dices, recalls = [], []
    for _, row in frame.iterrows():
        x = torch.from_numpy(load_arr(row["image_path"], "image")[None].astype(np.float32)).unsqueeze(0).to(device)
        y = load_arr(row["tumor_mask_path"], "label")
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            logits = sliding_window_inference(x, roi_size=roi, sw_batch_size=1, predictor=model, overlap=0.5)
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        d, r = dice_and_recall(pred, y)
        dices.append(d)
        recalls.append(r)
    return {"val_dice": float(np.mean(dices)) if dices else 0.0, "val_lesion_recall": float(np.mean(recalls)) if recalls else 0.0}


@torch.no_grad()
def export_oof(model, frame, device, roi, amp, prob_dir: Path, bin_dir: Path):
    model.eval()
    rows = []
    for _, row in frame.iterrows():
        ref = sitk.ReadImage(str(resolve(row["image_path"])))
        x = torch.from_numpy(load_arr(row["image_path"], "image")[None].astype(np.float32)).unsqueeze(0).to(device)
        y = load_arr(row["tumor_mask_path"], "label")
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            logits = sliding_window_inference(x, roi_size=roi, sw_batch_size=1, predictor=model, overlap=0.5)
        prob = torch.softmax(logits, dim=1)[:, 1].squeeze(0).float().cpu().numpy().astype(np.float32)
        pred = (prob >= 0.5).astype(np.uint8)
        prob_dir.mkdir(parents=True, exist_ok=True)
        bin_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prob_dir / f"{row['scan_id']}.npz", prob=prob.astype(np.float16))
        img = sitk.GetImageFromArray(pred)
        img.CopyInformation(ref)
        sitk.WriteImage(img, str(bin_dir / f"{row['scan_id']}.nii.gz"), True)
        d, r = dice_and_recall(pred, y)
        rows.append({"patient_id": row["patient_id"], "scan_id": row["scan_id"], "dice": d, "lesion_recall": r})
    return rows


def inner_split(train_df: pd.DataFrame, frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    pats = train_df.groupby("patient_id")["lesion_count"].max().clip(upper=4).astype(int)
    ids = pats.index.to_numpy()
    strata = pats.to_numpy()
    try:
        tr, va = train_test_split(ids, test_size=frac, stratify=strata, random_state=seed)
        method = "train_test_split_stratified_lesion_count_clip4"
    except ValueError:
        tr, va = train_test_split(ids, test_size=frac, random_state=seed)
        method = "train_test_split_unstratified_fallback"
    return train_df[train_df["patient_id"].isin(tr)].copy(), train_df[train_df["patient_id"].isin(va)].copy(), method


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--manifest", required=True, help="parquet/tsv with patient_id, scan_id, fold, lesion_count, image_path, tumor_mask_path")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root", required=True, help="dir for checkpoints/params (relative to CRLM_WORK_ROOT)")
    ap.add_argument("--pred-root", required=True, help="dir for OOF prob/bin (relative to CRLM_WORK_ROOT)")
    ap.add_argument("--patch-size-zyx", type=int, nargs=3, default=[64, 96, 96])
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260609)
    ap.add_argument("--inner-frac", type=float, default=0.2)
    ap.add_argument("--inner-seed", type=int, default=20261125)
    ap.add_argument("--init-checkpoint", default="")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--min-select-epoch", type=int, default=5,
                    help="validations before this epoch are logged but are NOT candidates for best.pt and do not count "
                         "toward patience (epoch-1 untrained models can predict near-all-foreground, giving lesion "
                         "recall ~1 and a degenerate selection score)")
    args = ap.parse_args()

    out_dir = PROJECT / args.out_root
    out_dir.mkdir(parents=True, exist_ok=True)
    params_path = out_dir / "params.json"
    if params_path.exists() and json.loads(params_path.read_text()).get("result", {}).get("status") == "DONE":
        print(f"[{now_utc()}] {args.run_id} already DONE; skipping")
        return
    set_seed(args.seed + args.fold)
    mpath = resolve(args.manifest)
    man = pd.read_parquet(mpath) if str(mpath).endswith(".parquet") else pd.read_csv(mpath, sep="\t", dtype={"patient_id": str, "scan_id": str})
    man["patient_id"] = man["patient_id"].astype(str)
    man["scan_id"] = man["scan_id"].astype(str)
    outer_eval = man[man["fold"].astype(int) == args.fold].copy()
    outer_train = man[man["fold"].astype(int) != args.fold].copy()
    train_df, inner_val, split_method = inner_split(outer_train, args.inner_frac, args.inner_seed + args.fold)
    # outer-fold disjointness check
    ev = set(outer_eval["patient_id"])
    assert not (ev & set(train_df["patient_id"])) and not (ev & set(inner_val["patient_id"])), "outer-fold overlap"
    assert not (set(train_df["patient_id"]) & set(inner_val["patient_id"])), "inner split overlap"
    # cache identity check on 2 cases
    for _, r in man.head(3).iterrows():
        a = load_arr(r["image_path"], "image")
        b = sitk.GetArrayFromImage(sitk.ReadImage(str(resolve(r["image_path"])))).astype(np.float32)
        assert np.array_equal(a, b), "npy image cache not bit-identical"
        la = load_arr(r["tumor_mask_path"], "label")
        lb = (sitk.GetArrayFromImage(sitk.ReadImage(str(resolve(r["tumor_mask_path"])))) > 0).astype(np.int64)
        assert np.array_equal(la, lb), "npy label cache not bit-identical"

    device = torch.device("cuda")
    model = build_model(args.family).to(device)
    init_info = {"init_checkpoint": args.init_checkpoint, "loaded": False}
    if args.init_checkpoint:
        ck = torch.load(str(resolve(args.init_checkpoint)), map_location=device, weights_only=False)
        st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        inc = model.load_state_dict(st, strict=False)
        init_info = {"init_checkpoint": args.init_checkpoint, "loaded": True, "missing_keys": list(inc.missing_keys),
                     "unexpected_keys": list(inc.unexpected_keys)}
    loss_fn = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    patch = tuple(int(x) for x in args.patch_size_zyx)
    loader = DataLoader(ObserverPatchDataset(train_df, patch, True, args.seed + args.fold), batch_size=args.batch_size,
                        shuffle=True, num_workers=args.num_workers, pin_memory=True)
    params = {"run_id": args.run_id, "protocol": "nested_inner_val", "manifest": str(mpath), "outer_fold": args.fold,
              "inner_val_fraction": args.inner_frac, "inner_split_seed": args.inner_seed + args.fold,
              "inner_split_method": split_method, "train_patients": sorted(train_df["patient_id"]),
              "inner_val_patients": sorted(inner_val["patient_id"]), "outer_eval_patients": sorted(ev),
              "outer_fold_disjointness_check": "passed", "family": args.family, "init": init_info,
              "optimizer": {"name": "AdamW", "lr": args.lr}, "loss": "DiceCE(include_background=False)",
              "patch_zyx": list(patch), "batch_size": args.batch_size, "max_epochs": args.epochs,
              "val_every": args.val_every, "patience": args.patience,
              "augmentation": ["flip_p0.5_per_axis", "gauss_noise_p0.2_sd0.05", "gamma_p0.2_0.8_1.25"],
              "amp": bool(args.amp), "seed": args.seed + args.fold, "num_workers": args.num_workers,
              "selection_score": "mean_case_lesion_recall + mean_case_dice (inner val)",
              "min_select_epoch": args.min_select_epoch,
              "started_at": now_utc(), "result": {"status": "RUNNING"}}
    write_json(params_path, params)
    best_path, last_path = out_dir / "best.pt", out_dir / "last.pt"
    curves, best_score, bad, best_epoch = [], -1.0, 0, 0
    t0 = time.time()
    early = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            x = batch["image"].to(device)
            y = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        row: dict[str, Any] = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs:
            m = validate(model, inner_val, device, patch, args.amp)
            row.update(m)
            score = m["val_lesion_recall"] + m["val_dice"]
            row["selection_eligible"] = bool(epoch >= args.min_select_epoch)
            if epoch >= args.min_select_epoch:
                if score > best_score:
                    best_score, bad, best_epoch = score, 0, epoch
                    torch.save({"model": model.state_dict(), "args": vars(args), "metrics": m, "epoch": epoch}, best_path)
                else:
                    bad += args.val_every
        curves.append(row)
        print(json.dumps({"time": now_utc(), "run": args.run_id, **row}), flush=True)
        if bad >= args.patience:
            early = True
            break
    torch.save({"model": model.state_dict(), "args": vars(args), "epoch": curves[-1]["epoch"]}, last_path)
    write_tsv(out_dir / "training_curves.tsv", curves)
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    pred_root = PROJECT / args.pred_root
    oof = export_oof(model, outer_eval, device, patch, args.amp, pred_root / "prob", pred_root / "bin")
    write_tsv(out_dir / "oof_metrics.tsv", oof)
    params["result"] = {"status": "DONE", "stopped_epoch": int(curves[-1]["epoch"]), "best_epoch": int(best_epoch),
                        "early_stop": early, "inner_val_best_score": float(best_score),
                        "inner_val_best_metrics": ck.get("metrics", {}),
                        "outer_oof_mean_case_lesion_recall": float(np.mean([r["lesion_recall"] for r in oof])),
                        "outer_oof_mean_case_dice": float(np.mean([r["dice"] for r in oof])),
                        "n_outer_eval_cases": len(oof), "n_train": len(train_df), "n_inner_val": len(inner_val),
                        "wall_min": (time.time() - t0) / 60, "peak_mem_mb": int(torch.cuda.max_memory_allocated() / 2**20),
                        "gpu": torch.cuda.get_device_name(0), "finished_at": now_utc()}
    write_json(params_path, params)
    print(json.dumps(params["result"]), flush=True)


if __name__ == "__main__":
    main()

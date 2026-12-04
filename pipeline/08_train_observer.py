#!/usr/bin/env python3
"""Train one observer-ensemble model (family x fold) and export its out-of-fold predictions.

The validation fold (manifest fold == --fold) is used for early stopping and checkpoint selection and is the fold whose
predictions are exported. Checkpoints are written to models/observer_bank/<family>/fold_<k>/<tag>/; downstream steps
expect --tag primary (observability/common.py: OBSERVER_RUN_TAGS)."""

from __future__ import annotations

import sys
import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import DynUNet, SegResNet, SwinUNETR
from torch.utils.data import DataLoader, Dataset


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
METADATA = PROJECT_ROOT / "metadata"
MODELS = PROJECT_ROOT / "models" / "observer_bank"
PREDICTIONS = PROJECT_ROOT / "predictions" / "oof"
RESULTS = PROJECT_ROOT / "results" / "observer_bank"
REPORTS = PROJECT_ROOT / "reports" / "qc"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_image(path: str) -> tuple[np.ndarray, sitk.Image]:
    img = sitk.ReadImage(str(PROJECT_ROOT / path))
    arr = sitk.GetArrayFromImage(img)
    return arr, img


def crop_pad(arr: np.ndarray, center: np.ndarray, size: tuple[int, int, int], pad_value: float) -> np.ndarray:
    slices = []
    pads = []
    for dim, want, c in zip(arr.shape, size, center):
        start = int(c) - want // 2
        end = start + want
        src_start = max(0, start)
        src_end = min(dim, end)
        pad_before = max(0, -start)
        pad_after = max(0, end - dim)
        slices.append(slice(src_start, src_end))
        pads.append((pad_before, pad_after))
    cropped = arr[tuple(slices)]
    return np.pad(cropped, pads, mode="constant", constant_values=pad_value)


class ObserverPatchDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, patch_size: tuple[int, int, int], train: bool, seed: int) -> None:
        self.frame = frame.reset_index(drop=True)
        self.patch_size = patch_size
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        row = self.frame.iloc[idx]
        image, _ = read_image(row["image_path"])
        label, _ = read_image(row["tumor_mask_path"])
        image = image.astype(np.float32)
        label = (label > 0).astype(np.int64)
        pos = np.argwhere(label > 0)
        if self.train:
            if pos.size > 0 and self.rng.random() < 0.75:
                center = pos[self.rng.integers(0, len(pos))]
                jitter = self.rng.integers(-16, 17, size=3)
                center = center + jitter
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
        return {
            "image": torch.from_numpy(x[None].astype(np.float32)),
            "label": torch.from_numpy(y[None].astype(np.int64)),
            "patient_id": str(row["patient_id"]),
            "scan_id": str(row["scan_id"]),
        }


class FullCaseDataset(Dataset):
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.frame.iloc[idx]
        image, ref = read_image(row["image_path"])
        label, _ = read_image(row["tumor_mask_path"])
        return {
            "image": torch.from_numpy(image[None].astype(np.float32)),
            "label": torch.from_numpy((label > 0)[None].astype(np.int64)),
            "patient_id": str(row["patient_id"]),
            "scan_id": str(row["scan_id"]),
            "ref": ref,
        }


def build_model(family: str) -> torch.nn.Module:
    if family == "SegResNet":
        return SegResNet(spatial_dims=3, init_filters=16, in_channels=1, out_channels=2, dropout_prob=0.1)
    if family == "DynUNet":
        return DynUNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            kernel_size=[(3, 3, 3)] * 5,
            strides=[(1, 1, 1), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)],
            upsample_kernel_size=[(2, 2, 2)] * 4,
            filters=[16, 32, 64, 128, 256],
            res_block=True,
        )
    if family == "SwinUNETR":
        return SwinUNETR(
            in_channels=1,
            out_channels=2,
            feature_size=24,
            use_checkpoint=True,
            spatial_dims=3,
        )
    raise ValueError(f"unknown family: {family}")


def dice_and_recall(pred: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    pred = pred > 0
    label = label > 0
    inter = float(np.logical_and(pred, label).sum())
    denom = float(pred.sum() + label.sum())
    dice = (2 * inter / denom) if denom else 1.0
    labeled, n = cc3d.connected_components(label.astype(np.uint8), connectivity=26, return_N=True)
    if n == 0:
        return dice, 1.0
    detected = 0
    for component in range(1, n + 1):
        comp = labeled == component
        if np.logical_and(comp, pred).any():
            detected += 1
    return dice, detected / n


@torch.no_grad()
def validate(model: torch.nn.Module, frame: pd.DataFrame, device: torch.device, roi_size: tuple[int, int, int], amp: bool, limit: int = 0) -> dict[str, float]:
    model.eval()
    rows = frame.head(limit) if limit else frame
    dices: list[float] = []
    recalls: list[float] = []
    for item in FullCaseDataset(rows):
        x = item["image"].unsqueeze(0).to(device)
        y = item["label"].numpy()[0]
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            logits = sliding_window_inference(x, roi_size=roi_size, sw_batch_size=1, predictor=model, overlap=0.5)
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        dice, recall = dice_and_recall(pred, y)
        dices.append(dice)
        recalls.append(recall)
    return {
        "val_dice": float(np.mean(dices)) if dices else 0.0,
        "val_lesion_recall": float(np.mean(recalls)) if recalls else 0.0,
    }


@torch.no_grad()
def export_oof_predictions(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    device: torch.device,
    roi_size: tuple[int, int, int],
    out_dir: Path,
    amp: bool,
) -> list[dict[str, Any]]:
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for item in FullCaseDataset(frame):
        x = item["image"].unsqueeze(0).to(device)
        y = item["label"].numpy()[0]
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            logits = sliding_window_inference(x, roi_size=roi_size, sw_batch_size=1, predictor=model, overlap=0.5)
        prob = torch.softmax(logits, dim=1)[:, 1].squeeze(0).cpu().numpy().astype(np.float32)
        pred = (prob >= 0.5).astype(np.uint8)
        out_img = sitk.GetImageFromArray(pred)
        out_img.CopyInformation(item["ref"])
        pred_path = out_dir / f"{item['scan_id']}.nii.gz"
        sitk.WriteImage(out_img, str(pred_path), True)
        dice, recall = dice_and_recall(pred, y)
        rows.append(
            {
                "patient_id": item["patient_id"],
                "scan_id": item["scan_id"],
                "prediction_path": rel(pred_path),
                "dice": dice,
                "lesion_recall": recall,
            }
        )
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True, choices=["SegResNet", "DynUNet", "SwinUNETR"])
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--manifest", default="metadata/stage3_tcia_crlm_observer_manifest_current.parquet")
    parser.add_argument("--patch-size-zyx", type=int, nargs=3, default=[64, 96, 96])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260609)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--prediction-root", default="predictions/oof")
    parser.add_argument("--tag", default="primary")
    args = parser.parse_args()

    set_seed(args.seed + args.fold)
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = pd.read_parquet(PROJECT_ROOT / args.manifest).fillna("")
    train_df = manifest[manifest["fold"].astype(int) != args.fold].copy()
    val_df = manifest[manifest["fold"].astype(int) == args.fold].copy()
    if args.limit_train:
        train_df = train_df.head(args.limit_train)
    if args.limit_val:
        val_df = val_df.head(args.limit_val)
    if train_df.empty or val_df.empty:
        raise RuntimeError("train/validation split is empty")

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = build_model(args.family).to(device)
    init_info: dict[str, Any] = {
        "init_checkpoint": args.init_checkpoint,
        "init_checkpoint_loaded": False,
        "init_checkpoint_missing_keys": [],
        "init_checkpoint_unexpected_keys": [],
    }
    if args.init_checkpoint:
        init_path = Path(args.init_checkpoint)
        if not init_path.is_absolute():
            init_path = PROJECT_ROOT / init_path
        checkpoint = torch.load(init_path, map_location=device)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        incompatible = model.load_state_dict(state, strict=False)
        init_info = {
            "init_checkpoint": rel(init_path),
            "init_checkpoint_loaded": True,
            "init_checkpoint_missing_keys": list(incompatible.missing_keys),
            "init_checkpoint_unexpected_keys": list(incompatible.unexpected_keys),
        }
    loss_fn = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    patch = tuple(int(x) for x in args.patch_size_zyx)
    train_loader = DataLoader(
        ObserverPatchDataset(train_df, patch, train=True, seed=args.seed + args.fold),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    run_dir = MODELS / args.family / f"fold_{args.fold}" / tag
    result_dir = RESULTS / args.family / f"fold_{args.fold}" / tag
    prediction_root = Path(args.prediction_root)
    if not prediction_root.is_absolute():
        prediction_root = PROJECT_ROOT / prediction_root
    pred_dir = prediction_root / args.family / f"fold_{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    curves: list[dict[str, Any]] = []
    best_score = -1.0
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        row: dict[str, Any] = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        should_validate = epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs
        if should_validate:
            metrics = validate(model, val_df, device, patch, args.amp, limit=args.limit_val)
            row.update(metrics)
            score = metrics["val_lesion_recall"] + metrics["val_dice"]
            if score > best_score:
                best_score = score
                bad_epochs = 0
                torch.save({"model": model.state_dict(), "args": vars(args), "metrics": metrics, "epoch": epoch, "init_info": init_info}, best_path)
            else:
                bad_epochs += args.val_every
        curves.append(row)
        print(json.dumps({"time": utc_now(), "family": args.family, "fold": args.fold, **row}, ensure_ascii=False), flush=True)
        if bad_epochs >= args.patience:
            print(json.dumps({"time": utc_now(), "event": "early_stop", "epoch": epoch}, ensure_ascii=False), flush=True)
            break

    torch.save({"model": model.state_dict(), "args": vars(args), "epoch": curves[-1]["epoch"], "init_info": init_info}, last_path)
    curves_path = result_dir / "training_curves.tsv"
    write_rows(curves_path, curves)

    oof_rows: list[dict[str, Any]] = []
    if not args.skip_export:
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        oof_rows = export_oof_predictions(model, val_df, device, patch, pred_dir, args.amp)
        write_rows(result_dir / "oof_prediction_metrics.tsv", oof_rows)

    summary = {
        "created_at": utc_now(),
        "family": args.family,
        "fold": args.fold,
        "tag": tag,
        "status": "PASS",
        "device": str(device),
        "train_cases": int(len(train_df)),
        "val_cases": int(len(val_df)),
        "epochs_ran": int(curves[-1]["epoch"]),
        "best_score": float(best_score),
        "best_checkpoint": rel(best_path),
        "last_checkpoint": rel(last_path),
        "curves_path": rel(curves_path),
        "prediction_root": rel(prediction_root),
        "oof_prediction_dir": rel(pred_dir),
        "oof_predictions": len(oof_rows),
        "final_metrics": curves[-1],
        **init_info,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS / f"stage3_observer_{args.family}_fold{args.fold}_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

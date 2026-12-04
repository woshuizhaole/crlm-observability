"""Observer model construction and sliding-window inference.

The three ensemble families are constructed exactly as in pipeline/08_train_observer.py (build_model); inference as in
its export_oof_predictions: sliding_window_inference with roi = patch (z,y,x) = (64,96,96), sw_batch_size=1,
overlap=0.5, AMP autocast, softmax[:,1], binary = prob >= 0.5.
Rule: binaries (nii) are thresholded from float32 probabilities and are the only source for the 0.5 operating point;
the float16 npz probability maps are used for threshold sweeps only (fp16 rounding near 0.5 changes a few voxels
without lesion-level effect).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import (AttentionUnet, BasicUNetPlusPlus, DynUNet, SegResNet, SegResNetVAE, SwinUNETR, UNet,
                                 UNETR, VNet)

PATCH_ZYX = (64, 96, 96)


class _FirstOutput(torch.nn.Module):
    """Wrap networks that return tuples/lists (e.g. BasicUNetPlusPlus, SegResNetVAE) so they return a tensor."""

    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        out = self.net(x)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


def build_model(family: str) -> torch.nn.Module:
    if family == "SegResNet":
        return SegResNet(spatial_dims=3, init_filters=16, in_channels=1, out_channels=2, dropout_prob=0.1)
    if family == "DynUNet":
        return DynUNet(spatial_dims=3, in_channels=1, out_channels=2, kernel_size=[(3, 3, 3)] * 5,
                       strides=[(1, 1, 1), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)],
                       upsample_kernel_size=[(2, 2, 2)] * 4, filters=[16, 32, 64, 128, 256], res_block=True)
    if family == "SwinUNETR":
        return SwinUNETR(in_channels=1, out_channels=2, feature_size=24, use_checkpoint=True, spatial_dims=3)
    # --- additional families (nested cross-validation, ensemble-size analysis) ---
    if family == "UNet":
        return UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=(16, 32, 64, 128, 256),
                    strides=(2, 2, 2, 2), num_res_units=2)
    if family == "AttentionUnet":
        return AttentionUnet(spatial_dims=3, in_channels=1, out_channels=2, channels=(16, 32, 64, 128, 256),
                             strides=(2, 2, 2, 2))
    if family == "BasicUNetPlusPlus":
        return _FirstOutput(BasicUNetPlusPlus(spatial_dims=3, in_channels=1, out_channels=2,
                                              features=(32, 32, 64, 128, 256, 32), deep_supervision=False))
    if family == "UNETR":
        return UNETR(in_channels=1, out_channels=2, img_size=PATCH_ZYX, feature_size=16, hidden_size=768,
                     mlp_dim=3072, num_heads=12, spatial_dims=3)
    # --- fallback architectures (not used in the reported analyses) ---
    if family == "VNet":
        return VNet(spatial_dims=3, in_channels=1, out_channels=2)
    if family == "SegResNetVAE":
        return _FirstOutput(SegResNetVAE(input_image_size=PATCH_ZYX, spatial_dims=3, init_filters=16,
                                         in_channels=1, out_channels=2))
    raise ValueError(f"unknown family {family}")


def load_model(family: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_model(family).to(device)
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_prob(model: torch.nn.Module, image_zyx: np.ndarray, device: torch.device, amp: bool = True,
                 roi: tuple[int, int, int] = PATCH_ZYX) -> np.ndarray:
    x = torch.from_numpy(image_zyx[None].astype(np.float32)).unsqueeze(0).to(device)
    with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
        logits = sliding_window_inference(x, roi_size=roi, sw_batch_size=1, predictor=model, overlap=0.5)
    prob = torch.softmax(logits, dim=1)[:, 1].squeeze(0).float().cpu().numpy().astype(np.float32)
    return prob


def save_outputs(prob: np.ndarray, ref: sitk.Image, prob_path: Path | None, bin_path: Path | None) -> np.ndarray:
    binary = (prob >= 0.5).astype(np.uint8)
    if prob_path is not None:
        prob_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prob_path, prob=prob.astype(np.float16), shape=np.asarray(prob.shape),
                            spacing=np.asarray(ref.GetSpacing()), origin=np.asarray(ref.GetOrigin()),
                            direction=np.asarray(ref.GetDirection()))
    if bin_path is not None:
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        img = sitk.GetImageFromArray(binary)
        img.CopyInformation(ref)
        sitk.WriteImage(img, str(bin_path), True)
    return binary


def load_prob(path: Path) -> np.ndarray:
    with np.load(path) as z:
        return z["prob"].astype(np.float32)


def read_image(path: Path) -> tuple[np.ndarray, sitk.Image]:
    img = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(img), img


def set_deterministic(seed: int = 0) -> None:
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def model_meta(family: str) -> dict[str, Any]:
    m = build_model(family)
    return {"family": family, "n_params": int(sum(p.numel() for p in m.parameters()))}

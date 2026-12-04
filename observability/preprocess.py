"""Observer-input preprocessing (same operations as pipeline/07_prepare_observer_inputs.py).

Default parameters: liver bbox + 10 mm margin crop (on the native grid), resampling to 1x1x2.5 mm (image linear,
masks nearest, image fill -150), HU clip [-150,250], robust z-score inside the liver (median, IQR/1.349), clip [-5,5].
The options implement the inference-time preprocessing variants.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk


@dataclass
class PreprocParams:
    margin_mm: float = 10.0
    spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 2.5)
    image_interp: str = "linear"  # linear | bspline
    hu_min: float = -150.0
    hu_max: float = 250.0
    norm_region: str = "liver"  # liver | crop
    z_clip: tuple[float, float] = (-5.0, 5.0)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def bbox_with_margin(mask_arr: np.ndarray, spacing_xyz: tuple[float, float, float], margin_mm: float):
    coords = np.argwhere(mask_arr > 0)
    if coords.size == 0:
        raise RuntimeError("liver mask is empty")
    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0)
    mx = int(math.ceil(margin_mm / float(spacing_xyz[0])))
    my = int(math.ceil(margin_mm / float(spacing_xyz[1])))
    mz = int(math.ceil(margin_mm / float(spacing_xyz[2])))
    shape = mask_arr.shape
    zmin = max(0, int(zmin) - mz); ymin = max(0, int(ymin) - my); xmin = max(0, int(xmin) - mx)
    zmax = min(shape[0] - 1, int(zmax) + mz); ymax = min(shape[1] - 1, int(ymax) + my); xmax = min(shape[2] - 1, int(xmax) + mx)
    return [int(xmin), int(ymin), int(zmin)], [int(xmax), int(ymax), int(zmax)]


def crop_image(img: sitk.Image, xyz_min: list[int], xyz_max: list[int]) -> sitk.Image:
    size = [int(xyz_max[i] - xyz_min[i] + 1) for i in range(3)]
    return sitk.RegionOfInterest(img, size=size, index=[int(x) for x in xyz_min])


def resample(img: sitk.Image, spacing_xyz, is_mask: bool, interp: str = "linear") -> sitk.Image:
    osz = np.array(img.GetSize(), dtype=np.float64)
    osp = np.array(img.GetSpacing(), dtype=np.float64)
    tsp = np.array(spacing_xyz, dtype=np.float64)
    nsz = np.maximum(np.round(osz * osp / tsp).astype(int), 1)
    r = sitk.ResampleImageFilter()
    r.SetOutputSpacing([float(x) for x in tsp])
    r.SetSize([int(x) for x in nsz])
    r.SetOutputOrigin(img.GetOrigin())
    r.SetOutputDirection(img.GetDirection())
    r.SetTransform(sitk.Transform())
    if is_mask:
        r.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        r.SetInterpolator(sitk.sitkBSpline if interp == "bspline" else sitk.sitkLinear)
    r.SetDefaultPixelValue(0 if is_mask else -150)
    return r.Execute(img)


def normalize_image(image: sitk.Image, liver: sitk.Image, p: PreprocParams) -> sitk.Image:
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    liver_arr = sitk.GetArrayFromImage(liver) > 0
    arr = np.clip(arr, p.hu_min, p.hu_max)
    if p.norm_region == "liver":
        values = arr[liver_arr]
        if values.size < 100:
            values = arr.reshape(-1)
    else:
        values = arr.reshape(-1)
    median = float(np.median(values))
    q25, q75 = np.percentile(values, [25, 75])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < 1e-3:
        scale = float(np.std(values))
    if not np.isfinite(scale) or scale < 1e-3:
        scale = 1.0
    arr = np.clip((arr - median) / scale, p.z_clip[0], p.z_clip[1]).astype(np.float32)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(image)
    return out


def to_binary(img: sitk.Image) -> sitk.Image:
    arr = (sitk.GetArrayFromImage(img) > 0).astype(np.uint8)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(img)
    return out


def process_case(image: sitk.Image, liver: sitk.Image, masks: dict[str, sitk.Image], p: PreprocParams,
                 out_dir: Path | None = None) -> dict[str, Any]:
    """Crop/resample/normalise one case. masks: extra masks (e.g. tumor) resampled nearest on the same crop."""
    liver_arr = sitk.GetArrayFromImage(liver)
    xyz_min, xyz_max = bbox_with_margin(liver_arr, image.GetSpacing(), p.margin_mm)
    ic = crop_image(image, xyz_min, xyz_max)
    lc = crop_image(liver, xyz_min, xyz_max)
    irs = resample(ic, p.spacing_xyz, False, p.image_interp)
    lrs = to_binary(resample(lc, p.spacing_xyz, True))
    inorm = normalize_image(irs, lrs, p)
    out = {"image": inorm, "liver": lrs, "crop_xyz_min": xyz_min, "crop_xyz_max": xyz_max}
    for name, m in masks.items():
        out[name] = to_binary(resample(crop_image(m, xyz_min, xyz_max), p.spacing_xyz, True))
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(inorm, str(out_dir / "image.nii.gz"), True)
        sitk.WriteImage(lrs, str(out_dir / "liver_mask.nii.gz"), True)
        for name in masks:
            sitk.WriteImage(out[name], str(out_dir / f"{name}.nii.gz"), True)
    return out

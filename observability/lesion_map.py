"""Native-grid <-> observer-grid lesion mapping.

Native lesions = 26-connected components of the reference mask on its native grid. The native component-ID map is
cropped and nearest-neighbour resampled exactly like the tumour mask in the observer preprocessing, so the observer-grid
tumour mask equals (resampled ID map > 0). Observer-grid lesions = 26-connected components of that mask.
Each native lesion gets a status: one_to_one / merged (shares a grid component with >=1 other native lesion) /
split (spans >=2 grid components) / vanished (no voxels after resampling).
"""
from __future__ import annotations

from typing import Any

import cc3d
import numpy as np
import SimpleITK as sitk

from preprocess import PreprocParams, bbox_with_margin, crop_image, resample


def native_components(mask_img: sitk.Image) -> tuple[np.ndarray, int]:
    arr = sitk.GetArrayFromImage(mask_img) > 0
    lab, n = cc3d.connected_components(arr.astype(np.uint8), connectivity=26, return_N=True)
    return lab.astype(np.int32), int(n)


def id_map_to_grid(native_ids: np.ndarray, ref_img: sitk.Image, liver_img: sitk.Image, p: PreprocParams) -> sitk.Image:
    idimg = sitk.GetImageFromArray(native_ids.astype(np.int32))
    idimg.CopyInformation(ref_img)
    liver_arr = sitk.GetArrayFromImage(liver_img)
    lo, hi = bbox_with_margin(liver_arr, ref_img.GetSpacing(), p.margin_mm)
    return resample(crop_image(idimg, lo, hi), p.spacing_xyz, is_mask=True)


def map_lesions(native_ids: np.ndarray, n_native: int, grid_ids_img: sitk.Image) -> tuple[np.ndarray, int, list[dict[str, Any]]]:
    gid = sitk.GetArrayFromImage(grid_ids_img).astype(np.int32)
    glab, ng = cc3d.connected_components((gid > 0).astype(np.uint8), connectivity=26, return_N=True)
    # native id -> set of grid comps ; grid comp -> set of native ids
    n2g: dict[int, set[int]] = {i: set() for i in range(1, n_native + 1)}
    g2n: dict[int, set[int]] = {g: set() for g in range(1, ng + 1)}
    if ng:
        pairs = np.unique(np.stack([gid[gid > 0], glab[gid > 0]], axis=1), axis=0)
        for nid, g in pairs:
            n2g[int(nid)].add(int(g))
            g2n[int(g)].add(int(nid))
    native_vox = np.bincount(native_ids.reshape(-1), minlength=n_native + 1)
    grid_vox = np.bincount(gid.reshape(-1), minlength=n_native + 1)
    rows = []
    for i in range(1, n_native + 1):
        gs = sorted(n2g[i])
        if not gs:
            status = "vanished"
        elif len(gs) > 1:
            status = "split"
        elif len(g2n[gs[0]]) > 1:
            status = "merged"
        else:
            status = "one_to_one"
        rows.append({"native_index": i, "native_voxels": int(native_vox[i]), "grid_voxels_of_native": int(grid_vox[i]),
                     "grid_components": ";".join(map(str, gs)), "status": status,
                     "co_merged_native": ";".join(str(x) for x in sorted(set().union(*[g2n[g] for g in gs]) - {i})) if gs else ""})
    return glab.astype(np.int32), int(ng), rows

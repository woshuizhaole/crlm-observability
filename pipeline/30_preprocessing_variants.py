#!/usr/bin/env python3
"""Inference-time preprocessing variants with the 15 ensemble models (fold assignment kept).

Modes:
  --prepare --variant V : preprocess all 197 TCIA source images with one-factor change; build native->variant-grid
                          lesion maps and the mapping of the 510 lesions to variant-grid components.
  --infer --variant V --family F --fold k : GPU inference for the fold-k cases (writes binary + float16 prob).
  --label --variant V   : detection labels on the variant grid (primary rule) mapped back to the 510 lesion IDs.
Variants (one factor at a time): grid_fine spacing 0.8x0.8x2.0; grid_coarse 1.5x1.5x3.0; bspline image interpolation;
hu_wide HU [-200,300]; hu_narrow HU [-100,200]; znorm_crop robust z over the whole crop; margin20 crop margin 20 mm;
tsliver TotalSegmentator liver mask (its --prepare output is the development-cohort input of 35_external_features.py).
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import FAMILIES3, PROJECT, OBSERVER_RUN_TAGS, now_utc, write_json, write_tsv  # noqa: E402
from labels import detect_scan, o_det  # noqa: E402
from lesion_map import id_map_to_grid, map_lesions, native_components  # noqa: E402
from preprocess import PreprocParams, process_case  # noqa: E402

VARIANTS = {
    "control": {},  # primary parameters through the same code path (reproduces the primary labels)
    "grid_fine": {"spacing_xyz": (0.8, 0.8, 2.0)}, "grid_coarse": {"spacing_xyz": (1.5, 1.5, 3.0)}, "bspline": {"image_interp": "bspline"},
    "hu_wide": {"hu_min": -200.0, "hu_max": 300.0}, "hu_narrow": {"hu_min": -100.0, "hu_max": 200.0}, "znorm_crop": {"norm_region": "crop"},
    "margin20": {"margin_mm": 20.0}, "tsliver": {"liver_source": "totalsegmentator"},
}
VDIR = PROJECT / "data_processed/preprocessing_variants"


def params(v: str) -> tuple[PreprocParams, str]:
    d = dict(VARIANTS[v]); src = d.pop("liver_source", "dataset")
    return PreprocParams(**d), src


def prep_one(task):
    v, r = task
    p, src = params(v)
    img = sitk.ReadImage(str(PROJECT / r["source_image_path"]))
    tum = sitk.ReadImage(str(PROJECT / r["source_tumor_mask_path"]))
    liv = sitk.ReadImage(str(PROJECT / r["source_liver_mask_path"])) if src == "dataset" else \
        sitk.ReadImage(str(PROJECT / f"data_processed/liver_masks/TCIA_CRLM/{r['scan_id']}.nii.gz"))
    if src != "dataset":
        liv.CopyInformation(img)
    out_dir = VDIR / v / r["patient_id"] / r["scan_id"]
    out = process_case(img, liv, {"tumor_mask": tum}, p, out_dir)
    nid, nn = native_components(tum)
    gl, ng, rows = map_lesions(nid, nn, id_map_to_grid(nid, img, liv, p))
    # primary-grid (default params, dataset liver) mapping of native components -> the 510 lesion ids
    p0 = PreprocParams(); liv0 = sitk.ReadImage(str(PROJECT / r["source_liver_mask_path"]))
    g0, n0, rows0 = map_lesions(nid, nn, id_map_to_grid(nid, img, liv0, p0))
    o_comp = {rr["native_index"]: rr["grid_components"] for rr in rows0}
    v_comp = {rr["native_index"]: rr["grid_components"] for rr in rows}
    # each original lesion (grid comp in g0) -> set of native ids -> variant grid comps (by voxel share of native ids)
    gid_v = sitk.GetArrayFromImage(id_map_to_grid(nid, img, liv, p)).astype(np.int32)
    maps = []
    for oc in range(1, n0 + 1):
        natives = [n for n, c in o_comp.items() if str(oc) in c.split(";")]
        vc = {}
        for n in natives:
            labs = gl[gid_v == n]
            for lab, cnt in zip(*np.unique(labs[labs > 0], return_counts=True)):
                vc[int(lab)] = vc.get(int(lab), 0) + int(cnt)
        main = max(vc, key=vc.get) if vc else 0
        maps.append({"variant": v, "scan_id": r["scan_id"], "patient_id": r["patient_id"],
                     "lesion_id": f"TCIA_CRLM:{r['patient_id']}:{r['scan_id']}:stage3cc{oc:03d}",
                     "native_ids": ";".join(map(str, natives)), "variant_components": ";".join(map(str, sorted(vc))),
                     "variant_main_component": main, "status": "vanished" if main == 0 else ("split" if len(vc) > 1 else "mapped")})
    shared = pd.Series([m["variant_main_component"] for m in maps if m["variant_main_component"]]).value_counts()
    for m in maps:
        if m["variant_main_component"] and shared.get(m["variant_main_component"], 0) > 1:
            m["status"] = "merged_in_variant"
    np.save(out_dir / "grid_components.npy", gl.astype(np.int16))
    return maps, {"variant": v, "scan_id": r["scan_id"], "n_native": nn, "n_variant_grid": ng, "n_original_grid": n0,
                  "shape": "x".join(map(str, out["image"].GetSize()))}


def infer(v: str, fam: str, fold: int) -> None:
    import torch
    from infer import load_model, predict_prob, save_outputs
    dev = torch.device("cuda")
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet")
    man = man[man.fold.astype(int) == fold]
    model = load_model(fam, PROJECT / f"models/observer_bank/{fam}/fold_{fold}/{OBSERVER_RUN_TAGS[fam][fold]}/best.pt", dev)
    for _, r in man.iterrows():
        ip = VDIR / v / r["patient_id"] / r["scan_id"] / "image.nii.gz"
        img = sitk.ReadImage(str(ip))
        prob = predict_prob(model, sitk.GetArrayFromImage(img).astype(np.float32), dev)
        save_outputs(prob, img, PROJECT / f"raw_outputs/preprocessing_variants_prob/{v}/{fam}/{r['scan_id']}.npz",
                     PROJECT / f"raw_outputs/preprocessing_variants/{v}/{fam}/{r['scan_id']}.nii.gz")
    print(now_utc(), v, fam, fold, "done", flush=True)


def label_one(task):
    v, r = task
    d = VDIR / v / r["patient_id"] / r["scan_id"]
    img = sitk.ReadImage(str(d / "tumor_mask.nii.gz"))
    gt = sitk.GetArrayFromImage(img) > 0
    sx = img.GetSpacing(); sp = (sx[2], sx[1], sx[0])
    gl = np.load(d / "grid_components.npy").astype(np.int32)
    preds = {f: sitk.GetArrayFromImage(sitk.ReadImage(str(PROJECT / f"raw_outputs/preprocessing_variants/{v}/{f}/{r['scan_id']}.nii.gz"))) > 0 for f in FAMILIES3}
    _, ng, res, acc = detect_scan(gt, sp, preds, compute_seg=False, gt_labels=gl, n_gt=int(gl.max()))
    return [{"variant": v, "scan_id": r["scan_id"], "variant_component": g, **{f"{f}_detected": res[f][g]["detected"] for f in FAMILIES3}}
            for g in range(1, ng + 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--label", action="store_true")
    ap.add_argument("--family")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet").sort_values(["patient_id", "scan_id"])
    out = PROJECT / "outputs/preprocessing_variants"
    if a.prepare:
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(prep_one, [(a.variant, r) for r in man.to_dict("records")]))
        write_tsv(out / f"lesion_map_{a.variant}.tsv", [m for ms, _ in res for m in ms])
        write_tsv(out / f"scan_grid_{a.variant}.tsv", [s for _, s in res])
    if a.infer:
        infer(a.variant, a.family, a.fold)
    if a.label:
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(label_one, [(a.variant, r) for r in man.to_dict("records")]))
        comp = pd.DataFrame([x for part in res for x in part])
        lm = pd.read_csv(out / f"lesion_map_{a.variant}.tsv", sep="\t")
        lm = lm.merge(comp, left_on=["scan_id", "variant_main_component"], right_on=["scan_id", "variant_component"], how="left")
        for f in FAMILIES3:
            lm[f"{f}_detected"] = lm[f"{f}_detected"].fillna(0).astype(int)  # vanished lesions cannot be detected
        lm["k"] = lm[[f"{f}_detected" for f in FAMILIES3]].sum(axis=1)
        lm["O"] = lm["k"].map(lambda k: o_det(k, 3))
        write_tsv(out / f"labels_{a.variant}.tsv", lm.to_dict("records"))
        print({"variant": a.variant, "n": len(lm), "status": lm["status"].value_counts().to_dict(), "k": lm["k"].value_counts().sort_index().to_dict()})


if __name__ == "__main__":
    main()

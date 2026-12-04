#!/usr/bin/env python3
"""Detection performance in the development cohort (out-of-fold predictions).

Systems: SegResNet / DynUNet / SwinUNETR (the 15 ensemble models, OOF), soft ensemble (mean of the 3 OOF probability
maps), bank rules at 0.5 (union / majority >=2 / intersection), nnU-Net reference (own 5-fold OOF softmax,
linearly resampled onto the observer grid through the identical crop/resample chain).
Rules: primary hungarian + 2 mm GT dilation + 10 mm3 min component; secondary any-overlap.
FROC: thresholds 0.05..0.95 (19); CPM at LUNA16 points. CIs: patient-clustered bootstrap B=2000.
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
from common import BOOT_B, FAMILIES3, PROJECT, now_utc, seed_stream, write_json, write_tsv  # noqa: E402
from detection_eval import THRESHOLDS, eval_scan, froc_table, summarize  # noqa: E402
from infer import load_prob  # noqa: E402
from preprocess import PreprocParams, bbox_with_margin, crop_image  # noqa: E402
from stats import ClusterBootstrap, ci  # noqa: E402

OUT = PROJECT / "outputs/detection"


def nnunet_prob_on_grid(rec: dict) -> tuple[np.ndarray, int]:
    """nnU-Net tumour probability (native geometry) -> observer grid via the identical crop + linear resampling.
    Returns grid probability and the voxel mismatch of the same chain applied to the native GT (nearest) vs stored grid GT."""
    z = np.load(PROJECT / f"predictions/reference_softmax/{rec['scan_id']}.npz")
    prob = z["probabilities"][1].astype(np.float32)
    ref = sitk.ReadImage(str(PROJECT / rec["source_image_path"]))
    liv = sitk.ReadImage(str(PROJECT / rec["source_liver_mask_path"]))
    if prob.shape != sitk.GetArrayFromImage(ref).shape:
        raise RuntimeError(f"nnU-Net prob shape {prob.shape} != native {sitk.GetArrayFromImage(ref).shape}")
    pimg = sitk.GetImageFromArray(prob); pimg.CopyInformation(ref)
    p = PreprocParams()
    lo, hi = bbox_with_margin(sitk.GetArrayFromImage(liv), ref.GetSpacing(), p.margin_mm)
    crop = crop_image(pimg, lo, hi)
    rs = sitk.ResampleImageFilter()
    osz = np.array(crop.GetSize(), float); osp = np.array(crop.GetSpacing(), float); tsp = np.array(p.spacing_xyz, float)
    rs.SetOutputSpacing(list(tsp)); rs.SetSize([int(x) for x in np.maximum(np.round(osz * osp / tsp).astype(int), 1)])
    rs.SetOutputOrigin(crop.GetOrigin()); rs.SetOutputDirection(crop.GetDirection()); rs.SetTransform(sitk.Transform())
    rs.SetInterpolator(sitk.sitkLinear); rs.SetDefaultPixelValue(0)
    grid = sitk.GetArrayFromImage(rs.Execute(crop)).astype(np.float32)
    # positive control: same chain (nearest) on the native GT must reproduce the stored observer-grid GT
    gt_nat = sitk.ReadImage(str(PROJECT / rec["source_tumor_mask_path"]))
    rs.SetInterpolator(sitk.sitkNearestNeighbor)
    gt_grid = sitk.GetArrayFromImage(rs.Execute(crop_image(gt_nat, lo, hi))) > 0
    stored = sitk.GetArrayFromImage(sitk.ReadImage(str(PROJECT / rec["tumor_mask_path"]))) > 0
    # nnU-Net internal consistency: prob>0.5 vs its own exported segmentation (native)
    seg = sitk.GetArrayFromImage(sitk.ReadImage(str(PROJECT / f"predictions/reference/{rec['scan_id']}.nii.gz"))) > 0
    return grid, int((gt_grid != stored).sum()), int(((prob > 0.5) != seg).sum())


def work(rec: dict) -> tuple[list[dict], list[dict], dict]:
    img = sitk.ReadImage(str(PROJECT / rec["tumor_mask_path"]))
    gt = sitk.GetArrayFromImage(img) > 0
    sx = img.GetSpacing(); sp = (sx[2], sx[1], sx[0])
    fold = int(rec["fold"])
    probs = {f: load_prob(PROJECT / f"raw_outputs/oof_prob/primary/{f}/fold_{fold}/{rec['scan_id']}.npz") for f in FAMILIES3}
    bins = {f: sitk.GetArrayFromImage(sitk.ReadImage(str(PROJECT / f"raw_outputs/oof_bin/primary/{f}/fold_{fold}/{rec['scan_id']}.nii.gz"))) > 0
            for f in FAMILIES3}
    nn_grid, gt_chain_diff, nn_seg_diff = nnunet_prob_on_grid(rec)
    prob_systems = {**probs, "soft_ensemble": np.mean([probs[f] for f in FAMILIES3], axis=0), "nnUNet_reference": nn_grid}
    l1, s1 = eval_scan(gt, sp, prob_systems, THRESHOLDS)
    stack = np.stack([bins[f] for f in FAMILIES3])
    bin_systems = {**{f"{f}_bin0.5": bins[f] for f in FAMILIES3}, "bank_union": stack.any(0),
                   "bank_majority": stack.sum(0) >= 2, "bank_intersection": stack.all(0),
                   "nnUNet_reference_bin0.5": nn_grid >= 0.5}
    l2, s2 = eval_scan(gt, sp, bin_systems, None)
    for r in l1 + l2 + s1 + s2:
        r["scan_id"] = rec["scan_id"]
    for r in l1 + l2:
        r["lesion_id"] = f"TCIA_CRLM:{rec['patient_id']}:{rec['scan_id']}:stage3cc{r['gt_index']:03d}"
    qc = {"scan_id": rec["scan_id"], "nnunet_chain_gt_vox_diff": gt_chain_diff, "nnunet_prob_vs_seg_native_vox_diff": nn_seg_diff}
    return l1 + l2, s1 + s2, qc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=36)
    ap.add_argument("--from-parquet", action="store_true", help="reuse det_*_level_all.parquet (skip per-scan evaluation)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet").sort_values(["patient_id", "scan_id"])
    if args.from_parquet:
        les = pd.read_parquet(OUT / "det_lesion_level_all.parquet")
        scn = pd.read_parquet(OUT / "det_scan_level_all.parquet")
        qc = pd.read_csv(OUT / "nnunet_grid_chain_qc.tsv", sep="\t")
    else:
        with ProcessPoolExecutor(args.jobs) as ex:
            res = list(ex.map(work, man.to_dict("records"), chunksize=2))
        les = pd.DataFrame([r for a, _, _ in res for r in a])
        scn = pd.DataFrame([r for _, b, _ in res for r in b])
        qc = pd.DataFrame([c for _, _, c in res])
        les.to_parquet(OUT / "det_lesion_level_all.parquet", index=False)
        scn.to_parquet(OUT / "det_scan_level_all.parquet", index=False)
        write_tsv(OUT / "nnunet_grid_chain_qc.tsv", qc.to_dict("records"))
    pos = dict(zip(man["scan_id"], man["patient_id"]))
    patients = sorted(man["patient_id"].unique())
    cb = ClusterBootstrap(patients, seed_stream("stage2_detection_patient_bootstrap"), B=BOOT_B)
    # ---- operating point table ----
    op_rows = []
    # The 0.5 operating point of the ensemble models uses the exported nii binaries (thresholded in float32);
    # float16 probability maps are used only for threshold sweeps (FROC).
    op_sel = [(s, 0.5) for s in ["soft_ensemble", "nnUNet_reference"]] + \
             [(s, "binary") for s in [f"{f}_bin0.5" for f in FAMILIES3] + ["bank_union", "bank_majority", "bank_intersection"]]
    # nnUNet_reference_bin0.5 (= nnU-Net grid prob >= 0.5) is identical to nnUNet_reference @0.5; kept in parquet only
    for sysn, t in op_sel:
        for rule in ["hungarian", "any_overlap"]:
            sd = scn[(scn.system == sysn) & (scn.threshold.astype(str) == str(t)) & (scn.rule == rule)]
            ld = les[(les.system == sysn) & (les.threshold.astype(str) == str(t)) & (les.rule == rule)]
            m = summarize(sd, ld, pos, cb, patients)
            for k, v in m.items():
                if isinstance(v, dict):
                    op_rows.append({"system": sysn, "threshold": t, "rule": rule, "metric": k, **v,
                                    "n_lesions": m["n_lesions"], "n_patients": m["n_patients"], "n_exams": m["n_exams"], "refit": False})
    write_tsv(OUT / "det_metrics_operating_point.tsv", op_rows)
    # ---- per-patient table and merge/split events at the operating point ----
    prow, mrow = [], []
    for sysn, t in op_sel:
        for rule in ["hungarian", "any_overlap"]:
            sd = scn[(scn.system == sysn) & (scn.threshold.astype(str) == str(t)) & (scn.rule == rule)].copy()
            ld = les[(les.system == sysn) & (les.threshold.astype(str) == str(t)) & (les.rule == rule)].copy()
            sd["patient_id"] = sd["scan_id"].map(pos); ld["patient_id"] = ld["scan_id"].map(pos)
            pp = sd.groupby("patient_id").agg(n_exams=("scan_id", "nunique"), n_gt=("n_gt", "sum"), n_tp=("n_tp", "sum"),
                                              n_pred=("n_pred", "sum"), fp_strict=("n_unmatched_pred", "sum"),
                                              fp_disjoint=("n_pred_touching_no_gt", "sum"))
            dl = ld.groupby("patient_id")["detected"].agg(n_lesion_rows="count", n_detected="sum")
            pp = pp.join(dl)
            pp["ge1_detected"] = pp["n_detected"] >= 1
            pp["all_detected"] = pp["n_detected"] == pp["n_lesion_rows"]
            for pid, r in pp.iterrows():
                prow.append({"system": sysn, "threshold": t, "rule": rule, "patient_id": pid, **r.to_dict()})
            mrow.append({"system": sysn, "threshold": t, "rule": rule, "n_exams": int(sd["scan_id"].nunique()),
                         "n_pred_components": int(sd["n_pred"].sum()), "merge_events": int(sd["n_merge_pred"].sum()),
                         "exams_with_merge": int((sd["n_merge_pred"] > 0).sum()), "split_events": int(sd["n_split_gt"].sum()),
                         "exams_with_split": int((sd["n_split_gt"] > 0).sum()),
                         "definition": "merge = one predicted component overlapping >=2 dilated GT lesions; split = one GT overlapped by >=2 predicted components"})
    write_tsv(OUT / "det_patient_level.tsv", prow)
    write_tsv(OUT / "det_merge_split_events.tsv", mrow)
    # ---- FROC ----
    curves, cpms = [], []
    for sysn in FAMILIES3 + ["soft_ensemble", "nnUNet_reference"]:
        for rule in ["hungarian", "any_overlap"]:
            for fpcol in ["n_unmatched_pred", "n_pred_touching_no_gt"]:
                sd = scn[(scn.system == sysn) & (scn.rule == rule) & (scn.threshold.astype(str) != "binary")]
                cur, cp = froc_table(sd, pos, patients, cb, fp_col=fpcol)
                cur["system"], cur["rule"], cur["fp_definition"] = sysn, rule, fpcol
                curves.append(cur)
                for k, v in cp.items():
                    cpms.append({"system": sysn, "rule": rule, "fp_definition": fpcol, "metric": k, **v})
    write_tsv(OUT / "det_froc_curves.tsv", pd.concat(curves).to_dict("records"))
    write_tsv(OUT / "det_froc_cpm.tsv", cpms)
    # ---- stratified recall (size, k) at operating point, primary rule ----
    obs = pd.read_parquet(PROJECT / "results/observability/observability_scores_current.parquet")[["lesion_id", "n_detected"]]
    feats = pd.read_parquet(PROJECT / "results/features/features_lesion_current.parquet")[["lesion_id", "lesion_equivalent_diameter_mm", "lesion_long_axis_bbox_mm"]]
    strat = []
    base = les[(les.rule == "hungarian") & (((les.threshold.astype(str) == "0.5") & les.system.isin(["soft_ensemble", "nnUNet_reference"])) |
                                            ((les.threshold.astype(str) == "binary") & (les.system.str.startswith("bank_") |
                                                                                         les.system.isin([f"{f}_bin0.5" for f in FAMILIES3]))))]
    base = base.merge(obs, on="lesion_id").merge(feats, on="lesion_id")
    base["patient_id"] = base["scan_id"].map(pos)
    bins_ = [0, 5, 10, 20, np.inf]; labs = ["<5", "5-<10", "10-<20", ">=20"]
    for sizecol in ["lesion_equivalent_diameter_mm", "lesion_long_axis_bbox_mm"]:
        base[f"bin_{sizecol}"] = pd.cut(base[sizecol], bins_, labels=labs, right=False)
    rng = seed_stream("stage2_stratified_recall")
    for sysn, g in base.groupby("system"):
        for stratcol in ["bin_lesion_equivalent_diameter_mm", "bin_lesion_long_axis_bbox_mm", "n_detected"]:
            for lev, gg in g.groupby(stratcol, observed=True):
                cbs = ClusterBootstrap(gg["patient_id"].to_numpy(), rng, B=BOOT_B)
                det = gg["detected"].to_numpy()
                lo, hi, nb = ci(cbs.run(lambda idx: det[idx].mean()))
                strat.append({"system": sysn, "stratifier": stratcol, "level": str(lev), "n_lesions": len(gg),
                              "n_patients": gg["patient_id"].nunique(), "recall": det.mean(), "n_fn": int((det == 0).sum()),
                              "ci_low": lo, "ci_high": hi, "refit": False, "analysis_type": "exploratory subgroup"})
    write_tsv(OUT / "det_by_size_and_k.tsv", strat)
    write_json(OUT / "specificity_npv_status.json", {
        "TCIA_CRLM": {"specificity": "not_estimable", "npv": "not_estimable",
                      "reason": "all 197 development patients have >=1 annotated CRLM; no lesion-free patients (negative population) exist in the development cohort"},
        "external": "see pipeline/36_external_analysis.py (BARTS_CRL contains lesion-free patients)",
        "radiologist_comparison": "not computable: no reader data exist in any public cohort used"})
    write_json(OUT / "detection_summary.json", {"created_at": now_utc(), "n_scans": len(man), "n_lesion_rows": len(les), "n_scan_rows": len(scn),
                                             "nnunet_chain_gt_vox_diff_total": int(qc["nnunet_chain_gt_vox_diff"].sum()),
                                             "nnunet_prob_vs_seg_native_vox_diff_total": int(qc["nnunet_prob_vs_seg_native_vox_diff"].sum())})
    print("done")


if __name__ == "__main__":
    main()

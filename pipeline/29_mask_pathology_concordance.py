#!/usr/bin/env python3
"""Agreement between the public CT reference masks and surgical-pathology fields (development cohort, TCIA CRLM).

Patient level: mask lesion count (>1) vs pathology `multiple_metastases`; mask largest-lesion size vs pathology
`max_tumor_size` (cm -> mm). Mask sizes on the NATIVE grid: 3D maximal Feret diameter and bbox long axis of the
largest component. Lesion counting uses (i) all 26-connected components and (ii) components >= 10 mm3 (the
prediction-side minimum size used in the labels). Stratified by chemotherapy before resection. -999 = missing.
Patient bootstrap (B=2000, seed stream 'stage1_concordance').
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import BOOT_B, PROJECT, now_utc, seed_stream, write_json, write_tsv  # noqa: E402
from lesion_map import native_components  # noqa: E402


def feret(coords_mm: np.ndarray) -> float:
    if len(coords_mm) < 2:
        return 0.0
    try:
        hull = ConvexHull(coords_mm)
        pts = coords_mm[hull.vertices]
    except Exception:
        pts = coords_mm
    if len(pts) > 4000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 4000, replace=False)]
    return float(pdist(pts).max())


def work(r: dict) -> dict:
    img = sitk.ReadImage(str(PROJECT / r["source_tumor_mask_path"]))
    lab, n = native_components(img)
    sx = img.GetSpacing()
    vox = float(np.prod(sx))
    sizes, ferets, laxes = [], [], []
    for i in range(1, n + 1):
        c = np.argwhere(lab == i)
        sizes.append(len(c) * vox)
        mm = c[:, ::-1] * np.array(sx)  # zyx -> xyz mm
        ext = (c.max(0) - c.min(0) + 1) * np.array([sx[2], sx[1], sx[0]])
        laxes.append(float(ext.max()))
        ferets.append(feret(mm.astype(float)) + float(min(sx)))  # + one voxel to measure edge-to-edge
    sizes = np.array(sizes)
    j = int(np.argmax(sizes)) if n else -1
    return {"patient_id": r["patient_id"], "scan_id": r["scan_id"], "n_components_all": n,
            "n_components_ge10mm3": int((sizes >= 10).sum()) if n else 0,
            "largest_volume_mm3": float(sizes.max()) if n else np.nan,
            "largest_feret_mm": ferets[j] if n else np.nan, "largest_bbox_long_axis_mm": laxes[j] if n else np.nan,
            "max_feret_any_mm": float(max(ferets)) if n else np.nan}


def kappa2(a: np.ndarray, b: np.ndarray) -> float:
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def main() -> None:
    man = pd.read_parquet(PROJECT / "metadata/stage3_tcia_crlm_observer_manifest_current.parquet")
    with ProcessPoolExecutor(24) as ex:
        rows = list(ex.map(work, man.to_dict("records")))
    m = pd.DataFrame(rows)
    clin = pd.read_parquet(PROJECT / "data_raw/IDC_clinical_tables/relevant/colorectal_liver_metastases_clinical.parquet")
    clin = clin.replace(-999, np.nan)
    d = m.merge(clin[["patient_id", "multiple_metastases", "max_tumor_size", "chemo_before_liver_resection"]], on="patient_id", how="left")
    d["path_max_mm"] = pd.to_numeric(d["max_tumor_size"], errors="coerce") * 10
    write_tsv(PROJECT / "outputs/cohorts/tcia_mask_pathology_patient_table.tsv", d.to_dict("records"))
    rng = seed_stream("stage1_concordance")
    out = []
    strata = {"all": d, "chemo_yes": d[d["chemo_before_liver_resection"] == 1], "chemo_no": d[d["chemo_before_liver_resection"] == 0]}
    for sname, sd in strata.items():
        for cnt in ["n_components_all", "n_components_ge10mm3"]:
            x = sd.dropna(subset=["multiple_metastases"])
            a = (x[cnt] > 1).astype(int).to_numpy(); b = x["multiple_metastases"].astype(int).to_numpy()
            tab = {"mask_multi_path_multi": int(((a == 1) & (b == 1)).sum()), "mask_multi_path_single": int(((a == 1) & (b == 0)).sum()),
                   "mask_single_path_multi": int(((a == 0) & (b == 1)).sum()), "mask_single_path_single": int(((a == 0) & (b == 0)).sum())}
            agr, kap = float(np.mean(a == b)), kappa2(a, b)
            bs = []
            for _ in range(BOOT_B):
                idx = rng.integers(0, len(a), len(a))
                bs.append((np.mean(a[idx] == b[idx]), kappa2(a[idx], b[idx])))
            bs = np.array(bs, dtype=float)
            out.append({"stratum": sname, "comparison": f"multiplicity({cnt}>1) vs pathology multiple_metastases", "n": len(a),
                        **tab, "agreement": agr, "agreement_ci_low": np.nanpercentile(bs[:, 0], 2.5), "agreement_ci_high": np.nanpercentile(bs[:, 0], 97.5),
                        "kappa": kap, "kappa_ci_low": np.nanpercentile(bs[:, 1], 2.5), "kappa_ci_high": np.nanpercentile(bs[:, 1], 97.5)})
        for meas in ["largest_feret_mm", "max_feret_any_mm", "largest_bbox_long_axis_mm"]:
            x = sd.dropna(subset=["path_max_mm", meas])
            if len(x) < 3:
                continue
            u, v = x[meas].to_numpy(float), x["path_max_mm"].to_numpy(float)
            diff = u - v
            rho = spearmanr(u, v).statistic
            bs = []
            for _ in range(BOOT_B):
                idx = rng.integers(0, len(u), len(u))
                dd = diff[idx]
                bs.append((spearmanr(u[idx], v[idx]).statistic, dd.mean(), dd.mean() - 1.96 * dd.std(ddof=1), dd.mean() + 1.96 * dd.std(ddof=1)))
            bs = np.array(bs, dtype=float)
            out.append({"stratum": sname, "comparison": f"{meas} (CT mask) vs pathology max_tumor_size (mm)", "n": len(u),
                        "spearman": rho, "spearman_ci_low": np.nanpercentile(bs[:, 0], 2.5), "spearman_ci_high": np.nanpercentile(bs[:, 0], 97.5),
                        "bland_altman_mean_diff_mm": float(diff.mean()), "mean_diff_ci_low": np.nanpercentile(bs[:, 1], 2.5),
                        "mean_diff_ci_high": np.nanpercentile(bs[:, 1], 97.5),
                        "loa_low_mm": float(diff.mean() - 1.96 * diff.std(ddof=1)), "loa_high_mm": float(diff.mean() + 1.96 * diff.std(ddof=1)),
                        "loa_low_ci": f"{np.nanpercentile(bs[:, 2], 2.5):.2f}..{np.nanpercentile(bs[:, 2], 97.5):.2f}",
                        "loa_high_ci": f"{np.nanpercentile(bs[:, 3], 2.5):.2f}..{np.nanpercentile(bs[:, 3], 97.5):.2f}",
                        "frac_mask_smaller_than_pathology": float(np.mean(diff < 0))})
    write_tsv(PROJECT / "outputs/cohorts/tcia_mask_pathology_concordance.tsv", out)
    write_json(PROJECT / "outputs/cohorts/tcia_concordance_summary.json", {"created_at": now_utc(), "n_patients": len(d),
               "n_multiple_nonmissing": int(d["multiple_metastases"].notna().sum()), "n_path_size_nonmissing": int(d["path_max_mm"].notna().sum()),
               "native_components_total": int(d["n_components_all"].sum())})
    print("done", len(out))


if __name__ == "__main__":
    main()

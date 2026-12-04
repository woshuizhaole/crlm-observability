#!/usr/bin/env python3
"""Dependence of each of the 70 lesion-model features on the reference lesion mask -> outputs/lesion_model/feature_provenance.tsv.

Categories: gt_lesion_mask (needs the reference lesion mask), centroid_only (needs only the lesion centroid),
scan_gt_derived (scan-level quantity derived from the reference tumour masks), gt_independent (no reference lesion
information; acquisition metadata and liver-mask intensity statistics; note: the liver mask is a dataset annotation).
Classification follows the extraction code; each row cites the line(s) of pipeline/18_extract_lesion_features.py where
the feature is assigned or its helper is defined.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from common import PIPELINE, PROJECT, write_tsv  # noqa: E402
import predictor as PR  # noqa: E402

SRC = PIPELINE / "18_extract_lesion_features.py"

RULES = [
    (r"^lesion_(voxels|volume_mm3|log10_volume_mm3|equivalent_diameter_mm|long_axis_bbox_mm|bbox_extent_.*|surface_area_mm2|sphericity|surface_to_volume)$",
     "gt_lesion_mask", "computed from the voxels of the reference lesion component (gt_labels == component)"),
    (r"^(lesion_mean_minus_shell_mean|lesion_abs_contrast_to_shell|lesion_shell_noise_sd|lesion_cnr_proxy|lesion_shell_js_divergence)$",
     "gt_lesion_mask", "lesion intensities inside the reference mask vs the 5 mm peri-lesional liver shell built by dilating the reference mask "
     "(the 3 mm fallback never triggers because shell3 is a subset of shell5)"),
    (r"^lesion_boundary_gradient_.*$", "gt_lesion_mask", "image gradient on the boundary band (dilation XOR erosion of the reference mask)"),
    (r"^lesion_intensity_.*$", "gt_lesion_mask", "histogram of image values inside the reference mask (histogram_features)"),
    (r"^shell5mm_intensity_.*$", "gt_lesion_mask", "histogram of the 5 mm shell around the reference mask (histogram_features)"),
    (r"^(glcm_.*|glrlm_.*)$", "gt_lesion_mask", "texture proxies computed within the reference mask (glcm_glrlm_proxy)"),
    (r"^(distance_to_liver_capsule_mm|subcapsular_lt5mm)$", "gt_lesion_mask", "minimum liver-EDT over all reference-mask voxels (not centroid)"),
    (r"^(distance_to_vessel_mm|vessel_adjacent_lt3mm)$", "gt_lesion_mask", "minimum vessel-EDT over all reference-mask voxels (vessel mask = TCIA DICOM-SEG)"),
    (r"^(lesion_center_liver_rel_.*|lesion_liver_half_x|lesion_liver_level_z)$", "centroid_only", "position of the lesion centroid relative to the liver bounding box"),
    (r"^scan_(lesion_count|total_tumor_volume_mm3|largest_lesion_volume_mm3|log10_total_tumor_volume_mm3)$", "scan_gt_derived",
     "scan tumour burden aggregated from the observability label table, which enumerates every reference-mask component of the scan"),
    (r"^scan_liver_(median_intensity|noise_sd)$", "gt_independent", "liver-mask intensity statistics (no lesion reference; liver mask is a dataset annotation)"),
    (r"^acq_.*$", "gt_independent", "DICOM acquisition metadata (build_scan_metadata)"),
]
# computation lines (where the GT dependence arises)
COMPUTE_LINES = [(r"^lesion_(voxels|volume_mm3|log10_volume_mm3|equivalent_diameter_mm|long_axis_bbox_mm|bbox_extent_.*|surface_area_mm2|sphericity|surface_to_volume)$", [358, 378, 383, 384, 385, 386, 387, 388, 389, 390, 391]),
                 (r"^(lesion_mean_minus_shell_mean|lesion_abs_contrast_to_shell|lesion_shell_noise_sd|lesion_cnr_proxy|lesion_shell_js_divergence)$", [358, 378, 382, 392, 393, 395, 396, 397, 398, 399, 400, 401]),
                 (r"^lesion_boundary_gradient_.*$", [358, 378, 394]),
                 (r"^lesion_intensity_.*$", [358, 378, 382, 450]), (r"^shell5mm_intensity_.*$", [358, 378, 392, 393, 395, 451]),
                 (r"^(glcm_.*|glrlm_.*)$", [358, 378, 452]), (r"^(distance_to_liver_capsule_mm|subcapsular_lt5mm)$", [358, 366, 378, 408]),
                 (r"^(distance_to_vessel_mm|vessel_adjacent_lt3mm)$", [358, 367, 368, 378, 409]),
                 (r"^(lesion_center_liver_rel_.*|lesion_liver_half_x|lesion_liver_level_z)$", [369, 370, 371, 406, 407]),
                 (r"^scan_(lesion_count|total_tumor_volume_mm3|largest_lesion_volume_mm3|log10_total_tumor_volume_mm3)$", [453, 494, 495, 496, 497, 499]),
                 (r"^scan_liver_(median_intensity|noise_sd)$", [372, 373, 374])]
ALSO = [(r"^(distance_to_vessel_mm|vessel_adjacent_lt3mm)$", "liver annotation; vessel annotation (TCIA DICOM-SEG)"),
        (r"^acq_.*$", "")]
CONSTANT = {"scan_liver_median_intensity": "constant 0 in all 510 lesions (robust-z normalisation subtracts the liver median)",
            "acq_phase": "single value in TCIA (hard-coded portal venous)"}
HELPERS = {"lesion_intensity_": "histogram_features", "shell5mm_intensity_": "histogram_features", "glcm_": "glcm_glrlm_proxy",
           "glrlm_": "glcm_glrlm_proxy", "acq_": "build_scan_metadata"}


def main() -> None:
    import argparse
    argparse.ArgumentParser(description="Reference-mask dependence of the lesion-model features.").parse_args()
    src = SRC.read_text().splitlines()
    fF, cF = PR.feature_sets()["full"]
    rows = []
    for f in fF:
        cat, why = next(((c, w) for rx, c, w in RULES if re.match(rx, f)), (None, None))
        if cat is None:
            raise ValueError(f"unclassified feature {f}")
        lines = [i + 1 for i, l in enumerate(src) if (f'"{f}"' in l or re.search(rf"\b{f}=", l)) and i + 1 < 519]
        helper = next((h for p_, h in HELPERS.items() if f.startswith(p_)), "")
        if helper:
            lines += [i + 1 for i, l in enumerate(src) if l.startswith(f"def {helper}(")]
        comp = next((v for rx, v in COMPUTE_LINES if re.match(rx, f)), [])
        lines = sorted(set(lines) | set(comp))
        also = next((v for rx, v in ALSO if re.match(rx, f)), "liver annotation (crop, robust-z normalisation, liver-restricted shell/boundary, liver bbox/EDT)")
        rows.append({"feature": f, "categorical": f in cF, "gt_dependence": cat, "rationale": why,
                     "also_requires": also, "note": CONSTANT.get(f, ""),
                     "code_lines_18_extract_lesion_features_py": ";".join(map(str, lines)), "helper": helper})
    write_tsv(PROJECT / "outputs/lesion_model/feature_provenance.tsv", rows)
    from collections import Counter
    print(len(rows), Counter(r["gt_dependence"] for r in rows))
    assert len(rows) == 70


if __name__ == "__main__":
    main()

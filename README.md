# Lesion observability of colorectal liver metastases on contrast-enhanced CT

Code for an ensemble-based measure of lesion observability: three segmentation families (SegResNet, DynUNet, SwinUNETR; MONAI) trained with five-fold patient-level cross-validation score every reference lesion strictly out of fold; observability O = (k + 0.5)/(n + 1), with k of n = 3 families detecting the lesion (2 mm dilated reference component, predicted components >= 10 mm3, one-to-one matching). The code covers detection metrics, lesion features, a gradient-boosted lesion-feature model (CatBoost, fixed iterations, patient-grouped CV) with size-only baselines and a mixed-model variance decomposition, external testing in three colorectal-metastasis cohorts, a multiphase comparison (conditions A, B, C1, C2) and a phenotype map.

## Data (public)
- Development cohort: TCIA Colorectal-Liver-Metastases via NCI Imaging Data Commons, doi:10.7937/QXK2-QG03 (`01_download_idc.py --steps crlm clinical`).
- COALA test subset: Zenodo record 14858922 (files into `data_raw/COALA/`).
- Barts cohort: Zenodo record 14004841 (archives and `metadata_published.xlsx` into `data_raw/BARTS_CRL/`).
- Four-phase cohort MCT-LTDiag: doi:10.1038/s41597-025-06343-4 (`02_download_mct_dataverse.py`).
- Hepatocellular-carcinoma cohort WAW-TACE: Zenodo record 12741586 (archives into `data_raw/WAW_TACE/`).

Four COALA images (CAESAR541_0/_1, CAESAR555_0/_1) are uncompressed NIfTI files with a `.nii.gz` name; place gzip copies at `data_processed/coala_regz/<case>/image.nii.gz`.

## Layout and environment
`CRLM_DATA_ROOT` (default `./data`) holds `data_raw/`, `data_processed/`, `metadata/`; `CRLM_WORK_ROOT` (default `./work`) holds all computed outputs. Shared modules are in `observability/` (`paths.py` resolves the two roots). Python 3.10; `pip install -r requirements.txt`. Training and inference need a CUDA GPU (24 GB was used); set `OMP_NUM_THREADS=1` for multi-process CPU steps.

## Run order (`pipeline/`)
1. `01`-`06`: download, index, DICOM-SEG to NIfTI conversion, NIfTI linking and database tables (`04 --tag full_run`, `05 --datasets COALA --tag coala_run`, `05 --datasets BARTS_CRL WAW_TACE MCT_LTDiag --tag archive_full`, then `06`).
2. `07`: observer inputs (liver box + 10 mm, HU -150..250, liver robust z-score, 1 x 1 x 2.5 mm) and 5-fold split.
3. `08` (per family x fold, `--amp`, batch/workers SegResNet 2/4, DynUNet 1/3, SwinUNETR 1/2) and `09`: training and out-of-fold export.
4. `10`, then nnU-Net v2 (`nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres`, `nnUNetv2_train 501 3d_fullres <fold> --npz` with nnUNet_raw/preprocessed under `data_processed/`, nnUNet_results=`models/nnunet_reference`), then `11`: reference model.
5. `12`-`16`: pairwise agreement, observability labels (`13 --write-current`), score robustness, detection metrics, candidate-level FROC.
6. `18` (`--write-current`), `19`-`21`: lesion features, mask dependence, lesion-feature model, model performance.
7. `22`-`29`: TotalSegmentator liver masks, external inputs, Barts class masks, acquisition metadata, scan status, mask-pathology concordance.
8. `30 --prepare --variant tsliver`: development cohort with TotalSegmentator liver (transfer features); `31`: variance decomposition.
9. `32`: nested-CV observers (development cohort; phase-specific C1/C2 with the manifests of `37`); outputs under `checkpoints/{nested_cv,multiphase}/` and `raw_outputs/{nested_cv,multiphase}/`.
10. `34`-`36`: external inference (per family x fold), features, analysis (`--compute`, `--analyze`, `--varpart`).
11. `37`-`41`: multiphase inputs, condition B inference, per-phase features (`--mct-diagnoses CRLM`), scoring with the lesion-feature model (condition A, WAW-TACE, synthetic sections), analysis (`--compute`, `--analyze`).
12. `42` (`--bootstrap 100 --write-current`), `43`, `44`: phenotype map and clinical associations, size-only logistic baseline, follow-up analyses.

Random seeds are fixed in the scripts (training 20260609 + fold; lesion model 20260612 + fold; bootstrap streams derived from 20260619).

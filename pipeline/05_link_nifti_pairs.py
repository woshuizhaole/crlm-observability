#!/usr/bin/env python3
"""Link/extract native image-label pairs into processed layout and extract lesions.

The script is intentionally resumable. Archive members are copied to a temporary
file first and then atomically renamed, so interrupted runs can be resumed by
checking the final file size against the archive member size.
"""

from __future__ import annotations

import sys
import argparse
import csv
import json
import os
import shutil
import tarfile
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cc3d
import numpy as np
import pandas as pd
import SimpleITK as sitk


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observability"))
from paths import DATA_ROOT, PROJECT_ROOT, WORK_ROOT, rel_path  # noqa: E402,F401
METADATA = PROJECT_ROOT / "metadata"
PROCESSED = PROJECT_ROOT / "data_processed" / "master_native"
REPORTS = PROJECT_ROOT / "reports" / "qc"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    return rel_path(path)


def force_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.relpath(src, start=dst.parent), dst)


def archive_rel(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def same_size(path: Path, size: int) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size == int(size)


def atomic_copy_stream(src: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    with tmp.open("wb") as out:
        shutil.copyfileobj(src, out, length=1024 * 1024)
    os.replace(tmp, dst)


def extract_zip_member(archive_path: Path, member: str, dst: Path, expected_size: int | None = None) -> str:
    if expected_size is not None and same_size(dst, expected_size):
        return "reused"
    with zipfile.ZipFile(archive_path) as zf:
        info = zf.getinfo(member)
        with zf.open(info) as src:
            atomic_copy_stream(src, dst)
        if dst.stat().st_size != info.file_size:
            raise IOError(f"size mismatch for {member}: {dst.stat().st_size} != {info.file_size}")
    return "extracted"


def extract_tar_member(archive_path: Path, member: str, dst: Path, expected_size: int | None = None) -> str:
    if expected_size is not None and same_size(dst, expected_size):
        return "reused"
    with tarfile.open(archive_path) as tf:
        actual_member = member
        try:
            info = tf.getmember(actual_member)
        except KeyError:
            actual_member = f"./{member}"
            info = tf.getmember(actual_member)
        src = tf.extractfile(info)
        if src is None:
            raise IOError(f"cannot extract regular file from {archive_path}::{member}")
        with src:
            atomic_copy_stream(src, dst)
        if dst.stat().st_size != info.size:
            raise IOError(f"size mismatch for {member}: {dst.stat().st_size} != {info.size}")
    return "extracted"


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_tables(path: Path, rows: list[dict[str, Any]]) -> None:
    write_tsv(path, rows)
    if rows:
        pd.DataFrame(rows).to_parquet(path.with_suffix(".parquet"), index=False)


def fmt_tuple(values: Iterable[Any]) -> str:
    return "x".join(str(x) for x in values)


def fmt_float_tuple(values: Iterable[Any]) -> str:
    return "x".join(f"{float(x):.6g}" for x in values)


def image_info(path: Path) -> dict[str, str]:
    img = sitk.ReadImage(str(path))
    return {
        "image_shape": fmt_tuple(img.GetSize()),
        "image_zooms": fmt_float_tuple(img.GetSpacing()),
        "image_origin": fmt_float_tuple(img.GetOrigin()),
        "image_direction": fmt_float_tuple(img.GetDirection()),
    }


def geometry_matches(a: sitk.Image, b: sitk.Image, ndigits: int = 6) -> bool:
    return (
        tuple(a.GetSize()) == tuple(b.GetSize())
        and tuple(round(float(x), ndigits) for x in a.GetSpacing()) == tuple(round(float(x), ndigits) for x in b.GetSpacing())
        and tuple(round(float(x), ndigits) for x in a.GetOrigin()) == tuple(round(float(x), ndigits) for x in b.GetOrigin())
    )


def component_rows_from_array(
    img: sitk.Image,
    arr: np.ndarray,
    base: dict[str, Any],
    start_component: int = 1,
) -> list[dict[str, Any]]:
    spacing = img.GetSpacing()
    voxel_volume = float(np.prod(spacing))
    rows: list[dict[str, Any]] = []
    next_component = start_component
    label_values = [x for x in np.unique(arr) if float(x) > 0]
    for label_value in label_values:
        mask = arr == label_value
        labeled, count = cc3d.connected_components(mask.astype(np.uint8), connectivity=26, return_N=True)
        for component in range(1, count + 1):
            coords = np.argwhere(labeled == component)
            if coords.size == 0:
                continue
            zmin, ymin, xmin = coords.min(axis=0)
            zmax, ymax, xmax = coords.max(axis=0)
            center_zyx = coords.mean(axis=0)
            center_index_xyz = (int(round(center_zyx[2])), int(round(center_zyx[1])), int(round(center_zyx[0])))
            center_world = img.TransformIndexToPhysicalPoint(center_index_xyz)
            voxels = int(coords.shape[0])
            rows.append(
                {
                    **base,
                    "component_index": next_component,
                    "mask_value": float(label_value),
                    "voxels": voxels,
                    "volume_mm3": voxels * voxel_volume,
                    "bbox_xyz_min": f"{int(xmin)},{int(ymin)},{int(zmin)}",
                    "bbox_xyz_max": f"{int(xmax)},{int(ymax)},{int(zmax)}",
                    "center_index_xyz": ",".join(str(x) for x in center_index_xyz),
                    "center_world": ",".join(f"{float(x):.6g}" for x in center_world[:3]),
                }
            )
            next_component += 1
    return rows


def lesion_components(label_path: Path, base: dict[str, Any], start_component: int = 1) -> list[dict[str, Any]]:
    img = sitk.ReadImage(str(label_path))
    arr = sitk.GetArrayFromImage(img)
    return component_rows_from_array(img, arr, base, start_component=start_component)


def process_coala(tag: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    df = pd.read_csv(METADATA / "stage2_coala_pair_index.tsv", sep="\t").fillna("")
    rows: list[dict[str, Any]] = []
    lesions: list[dict[str, Any]] = []
    for record in df.to_dict("records"):
        scan_id = record["scan_id"]
        out_dir = PROCESSED / "COALA" / scan_id
        status = {
            "dataset": "COALA",
            "patient_id": record.get("patient_id", ""),
            "scan_id": scan_id,
            "source_status": record.get("status", ""),
            "out_dir": rel(out_dir),
        }
        if record.get("status") != "OK":
            status["status"] = "SKIPPED_MISSING_PAIR"
            rows.append(status)
            continue
        image_src = PROJECT_ROOT / record["image_path"]
        label_src = PROJECT_ROOT / record["label_path"]
        image_dst = out_dir / "image.nii.gz"
        label_dst = out_dir / "tumor_mask.nii.gz"
        force_symlink(image_src, image_dst)
        force_symlink(label_src, label_dst)
        img = sitk.ReadImage(str(image_src))
        lab = sitk.ReadImage(str(label_src))
        same_shape = tuple(img.GetSize()) == tuple(lab.GetSize())
        same_zooms = tuple(round(float(x), 6) for x in img.GetSpacing()) == tuple(round(float(x), 6) for x in lab.GetSpacing())
        status.update(
            {
                "status": "OK" if same_shape and same_zooms else "GEOMETRY_WARNING",
                "image_path": rel(image_dst),
                "tumor_mask_path": rel(label_dst),
                "image_shape": "x".join(str(x) for x in img.GetSize()),
                "label_shape": "x".join(str(x) for x in lab.GetSize()),
                "image_zooms": "x".join(f"{float(x):.6g}" for x in img.GetSpacing()),
                "label_zooms": "x".join(f"{float(x):.6g}" for x in lab.GetSpacing()),
            }
        )
        comp = lesion_components(
            label_src,
            {
                "dataset": "COALA",
                "patient_id": record.get("patient_id", ""),
                "scan_id": scan_id,
            },
        )
        status["lesion_components"] = len(comp)
        lesions.extend(comp)
        rows.append(status)
    return rows, lesions


def process_barts_one(record: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scan_id = record["scan_id"]
    out_dir = PROCESSED / "BARTS_CRL" / record.get("patient_id", "") / scan_id
    status: dict[str, Any] = {
        "dataset": "BARTS_CRL",
        "patient_id": record.get("patient_id", ""),
        "scan_id": scan_id,
        "source": "ZIP_NIFTI_PAIR",
        "source_status": record.get("status", ""),
        "out_dir": rel(out_dir),
        "image_archive": record.get("image_archive", ""),
        "image_member": record.get("image_member", ""),
        "label_archive": record.get("label_archive", ""),
        "label_member": record.get("label_member", ""),
    }
    if record.get("status") != "OK":
        status["status"] = "SKIPPED_MISSING_PAIR"
        return status, []
    image_dst = out_dir / "image.nii.gz"
    label_dst = out_dir / "tumor_mask.nii.gz"
    try:
        extract_zip_member(archive_rel(record["image_archive"]), record["image_member"], image_dst)
        extract_zip_member(archive_rel(record["label_archive"]), record["label_member"], label_dst)
        img = sitk.ReadImage(str(image_dst))
        lab = sitk.ReadImage(str(label_dst))
        same_geom = geometry_matches(img, lab)
        label_arr = sitk.GetArrayFromImage(lab)
        label_values = [float(x) for x in np.unique(label_arr) if float(x) > 0]
        lesions = component_rows_from_array(
            lab,
            label_arr,
            {
                "dataset": "BARTS_CRL",
                "patient_id": record.get("patient_id", ""),
                "scan_id": scan_id,
            },
        )
        status.update(
            {
                "status": "OK" if same_geom else "GEOMETRY_WARNING",
                "image_path": rel(image_dst),
                "tumor_mask_path": rel(label_dst),
                "image_shape": fmt_tuple(img.GetSize()),
                "label_shape": fmt_tuple(lab.GetSize()),
                "image_zooms": fmt_float_tuple(img.GetSpacing()),
                "label_zooms": fmt_float_tuple(lab.GetSpacing()),
                "label_values": ",".join(f"{x:g}" for x in label_values),
                "lesion_components": len(lesions),
            }
        )
        return status, lesions
    except Exception as exc:  # noqa: BLE001
        status.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        return status, []


def process_barts(limit: int | None, jobs: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    df = pd.read_csv(METADATA / "stage2_barts_pair_index.tsv", sep="\t").fillna("")
    if limit:
        df = df.head(limit)
    return run_parallel_records(df.to_dict("records"), process_barts_one, jobs, "BARTS_CRL")


def process_waw_one(task: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scan = task["scan"]
    masks = task["masks"]
    patient = str(scan["patient_id"])
    phase = str(scan["phase"])
    scan_id = f"{patient}_phase{phase}"
    out_dir = PROCESSED / "WAW_TACE" / patient / scan_id
    status: dict[str, Any] = {
        "dataset": "WAW_TACE",
        "patient_id": patient,
        "scan_id": scan_id,
        "phase": phase,
        "source": "ZIP_NIFTI_NRRD",
        "source_status": "ARCHIVE_INDEXED",
        "out_dir": rel(out_dir),
        "image_archive": scan.get("archive_path", ""),
        "image_member": scan.get("member", ""),
        "tumor_mask_count": len(masks),
    }
    try:
        image_dst = out_dir / "image.nii.gz"
        extract_zip_member(archive_rel(scan["archive_path"]), scan["member"], image_dst, int(scan.get("member_size", 0) or 0))
        image = sitk.ReadImage(str(image_dst))
        status.update(
            {
                "image_path": rel(image_dst),
                "image_shape": fmt_tuple(image.GetSize()),
                "image_zooms": fmt_float_tuple(image.GetSpacing()),
            }
        )
        if not masks:
            status.update({"status": "IMAGE_ONLY_PHASE", "lesion_components": 0})
            return status, []

        combined_arr: np.ndarray | None = None
        combined_ref: sitk.Image | None = None
        lesions: list[dict[str, Any]] = []
        geometry_warning = False
        next_component = 1
        mask_paths: list[str] = []
        for mask in sorted(masks, key=lambda x: int(x.get("lesion_index", 0) or 0)):
            mask_dst = out_dir / "lesion_masks" / Path(mask["member"]).name
            extract_zip_member(archive_rel(mask["archive_path"]), mask["member"], mask_dst, int(mask.get("member_size", 0) or 0))
            mask_img = sitk.ReadImage(str(mask_dst))
            mask_arr = sitk.GetArrayFromImage(mask_img)
            if not geometry_matches(image, mask_img):
                geometry_warning = True
            if combined_arr is None:
                combined_arr = np.zeros_like(mask_arr, dtype=np.uint8)
                combined_ref = mask_img
            elif combined_arr.shape != mask_arr.shape:
                geometry_warning = True
                continue
            combined_arr |= (mask_arr > 0).astype(np.uint8)
            comp = component_rows_from_array(
                mask_img,
                mask_arr,
                {
                    "dataset": "WAW_TACE",
                    "patient_id": patient,
                    "scan_id": scan_id,
                    "phase": phase,
                    "source_lesion_index": mask.get("lesion_index", ""),
                    "source_mask_path": rel(mask_dst),
                },
                start_component=next_component,
            )
            next_component += len(comp)
            lesions.extend(comp)
            mask_paths.append(rel(mask_dst))

        if combined_arr is not None and combined_ref is not None:
            combined_img = sitk.GetImageFromArray(combined_arr.astype(np.uint8))
            combined_img.CopyInformation(combined_ref)
            combined_path = out_dir / "tumor_mask.nii.gz"
            sitk.WriteImage(combined_img, str(combined_path), True)
            status["tumor_mask_path"] = rel(combined_path)
        status.update(
            {
                "status": "GEOMETRY_WARNING" if geometry_warning else "OK",
                "individual_mask_paths": ";".join(mask_paths),
                "lesion_components": len(lesions),
            }
        )
        return status, lesions
    except Exception as exc:  # noqa: BLE001
        status.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        return status, []


def process_waw(limit: int | None, jobs: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    df = pd.read_csv(METADATA / "stage2_waw_phase_index.tsv", sep="\t", dtype=str).fillna("")
    scans = df[df["record_type"] == "scan"].copy()
    masks = df[df["record_type"] == "tumor_mask"].copy()
    tasks: list[dict[str, Any]] = []
    for scan in scans.to_dict("records"):
        key = (str(scan["patient_id"]), str(scan["phase"]))
        matching = masks[(masks["patient_id"].astype(str) == key[0]) & (masks["phase"].astype(str) == key[1])]
        tasks.append({"scan": scan, "masks": matching.to_dict("records")})
    tasks = sorted(tasks, key=lambda x: (int(x["scan"]["patient_id"]), int(x["scan"]["phase"])))
    if limit:
        tasks = tasks[:limit]
    return run_parallel_records(tasks, process_waw_one, jobs, "WAW_TACE")


def read_mct_table(name: str) -> pd.DataFrame:
    candidates = [
        PROJECT_ROOT / "data_raw" / "MCT_LTDiag" / "dataverse_archives" / name,
        PROJECT_ROOT / "data_raw" / "MCT_LTDiag" / name,
    ]
    candidates.extend(sorted((PROJECT_ROOT / "data_raw" / "MCT_LTDiag").glob(f"*/{name}")))
    for path in candidates:
        if not path.exists():
            continue
        for kwargs in ({"sep": "\t"}, {"sep": ","}, {"sep": None, "engine": "python"}):
            try:
                df = pd.read_csv(path, **kwargs)
            except Exception:  # noqa: BLE001
                continue
            if len(df.columns) > 1 and "ID" in df.columns:
                return df.fillna("")
    return pd.DataFrame()


def mct_metadata() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    patient = read_mct_table("meta_info_patient.tab")
    tumor = read_mct_table("meta_info_tumor.tab")
    patient_map = {str(r["ID"]): r for r in patient.to_dict("records")} if not patient.empty else {}
    tumor_map = {str(r["ID"]): r for r in tumor.to_dict("records")} if not tumor.empty else {}
    return patient_map, tumor_map


MCT_TARGETS = {
    "NIFTI/nc.nii.gz": "nc.nii.gz",
    "NIFTI/art.nii.gz": "art.nii.gz",
    "NIFTI/pvp.nii.gz": "pvp.nii.gz",
    "NIFTI/delay.nii.gz": "delay.nii.gz",
    "mask_pvp.nii.gz": "tumor_mask_pvp.nii.gz",
    "liver_mask_pvp.nii.gz": "liver_mask_pvp.nii.gz",
}


def process_mct_one(task: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    archive_path = archive_rel(task["archive_path"])
    patient = archive_path.stem
    patient_meta = task.get("patient_meta", {})
    tumor_meta = task.get("tumor_meta", {})
    member_rows = {row["member"]: row for row in task["members"]}
    out_dir = PROCESSED / "MCT_LTDiag" / patient
    status: dict[str, Any] = {
        "dataset": "MCT_LTDiag",
        "patient_id": patient,
        "scan_id": f"{patient}_pvp",
        "phase": "pvp",
        "source": "TAR_NIFTI_MULTIPHASE",
        "source_status": "ARCHIVE_INDEXED",
        "out_dir": rel(out_dir),
        "archive_path": task["archive_path"],
        "diagnosis_type": patient_meta.get("type", ""),
        "patient_sex": patient_meta.get("patient_sex", ""),
        "patient_age": patient_meta.get("patient_age", ""),
        "mct_max3d_diameter_mm": tumor_meta.get("Max3D_Diameter_mm", ""),
    }
    missing = sorted(set(MCT_TARGETS) - set(member_rows))
    if missing:
        status.update({"status": "MISSING_NIFTI_MEMBER", "missing_members": ";".join(missing)})
        return status, []
    try:
        extracted: dict[str, Path] = {}
        for member, target_name in MCT_TARGETS.items():
            row = member_rows[member]
            dst = out_dir / target_name
            extract_tar_member(archive_path, member, dst, int(row.get("member_size", 0) or 0))
            extracted[member] = dst
        pvp = sitk.ReadImage(str(extracted["NIFTI/pvp.nii.gz"]))
        mask = sitk.ReadImage(str(extracted["mask_pvp.nii.gz"]))
        liver = sitk.ReadImage(str(extracted["liver_mask_pvp.nii.gz"]))
        same_mask = geometry_matches(pvp, mask)
        same_liver = geometry_matches(pvp, liver)
        mask_arr = sitk.GetArrayFromImage(mask)
        lesions = component_rows_from_array(
            mask,
            mask_arr,
            {
                "dataset": "MCT_LTDiag",
                "patient_id": patient,
                "scan_id": f"{patient}_pvp",
                "phase": "pvp",
                "diagnosis_type": patient_meta.get("type", ""),
                "mct_max3d_diameter_mm": tumor_meta.get("Max3D_Diameter_mm", ""),
            },
        )
        status.update(
            {
                "status": "OK" if same_mask and same_liver else "GEOMETRY_WARNING",
                "image_path": rel(extracted["NIFTI/pvp.nii.gz"]),
                "tumor_mask_path": rel(extracted["mask_pvp.nii.gz"]),
                "liver_mask_path": rel(extracted["liver_mask_pvp.nii.gz"]),
                "phase_nc_path": rel(extracted["NIFTI/nc.nii.gz"]),
                "phase_art_path": rel(extracted["NIFTI/art.nii.gz"]),
                "phase_pvp_path": rel(extracted["NIFTI/pvp.nii.gz"]),
                "phase_delay_path": rel(extracted["NIFTI/delay.nii.gz"]),
                "image_shape": fmt_tuple(pvp.GetSize()),
                "label_shape": fmt_tuple(mask.GetSize()),
                "image_zooms": fmt_float_tuple(pvp.GetSpacing()),
                "label_zooms": fmt_float_tuple(mask.GetSpacing()),
                "lesion_components": len(lesions),
            }
        )
        return status, lesions
    except Exception as exc:  # noqa: BLE001
        status.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        return status, []


def process_mct(limit: int | None, jobs: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    members = pd.read_csv(METADATA / "stage2_archive_members.tsv.gz", sep="\t", dtype=str).fillna("")
    members = members[(members["dataset"] == "MCT_LTDiag") & (members["member"].isin(MCT_TARGETS))]
    patient_map, tumor_map = mct_metadata()
    tasks: list[dict[str, Any]] = []
    for archive_path, group in members.groupby("archive_path", sort=True):
        patient = Path(str(archive_path)).stem
        tasks.append(
            {
                "archive_path": archive_path,
                "members": group.to_dict("records"),
                "patient_meta": patient_map.get(patient, {}),
                "tumor_meta": tumor_map.get(patient, {}),
            }
        )
    if limit:
        tasks = tasks[:limit]
    return run_parallel_records(tasks, process_mct_one, jobs, "MCT_LTDiag")


def run_parallel_records(
    records: list[dict[str, Any]],
    fn: Any,
    jobs: int,
    label: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    status_rows: list[dict[str, Any]] = []
    lesion_rows: list[dict[str, Any]] = []
    total = len(records)
    if total == 0:
        return status_rows, lesion_rows
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = [pool.submit(fn, record) for record in records]
        for future in as_completed(futures):
            status, lesions = future.result()
            status_rows.append(status)
            lesion_rows.extend(lesions)
            done += 1
            if done == 1 or done == total or done % 25 == 0:
                print(f"[{utc_now()}] {label}: {done}/{total} records processed", flush=True)
    status_rows.sort(key=lambda r: (str(r.get("dataset", "")), str(r.get("patient_id", "")), str(r.get("scan_id", ""))))
    lesion_rows.sort(
        key=lambda r: (
            str(r.get("dataset", "")),
            str(r.get("patient_id", "")),
            str(r.get("scan_id", "")),
            int(r.get("component_index", 0) or 0),
        )
    )
    return status_rows, lesion_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["COALA"])
    parser.add_argument("--tag", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    limit = args.limit or None
    status_rows: list[dict[str, Any]] = []
    lesion_rows: list[dict[str, Any]] = []
    if "COALA" in args.datasets:
        rows, lesions = process_coala(tag)
        status_rows.extend(rows)
        lesion_rows.extend(lesions)
    if "BARTS_CRL" in args.datasets:
        rows, lesions = process_barts(limit, args.jobs)
        status_rows.extend(rows)
        lesion_rows.extend(lesions)
    if "WAW_TACE" in args.datasets:
        rows, lesions = process_waw(limit, args.jobs)
        status_rows.extend(rows)
        lesion_rows.extend(lesions)
    if "MCT_LTDiag" in args.datasets:
        rows, lesions = process_mct(limit, args.jobs)
        status_rows.extend(rows)
        lesion_rows.extend(lesions)

    status_path = METADATA / f"stage2_nifti_link_status_{tag}.tsv"
    lesion_path = METADATA / f"stage2_nifti_lesion_components_{tag}.tsv"
    write_tables(status_path, status_rows)
    write_tables(lesion_path, lesion_rows)
    counts = pd.Series([r["status"] for r in status_rows]).value_counts().to_dict() if status_rows else {}
    warning_statuses = {"SKIPPED_MISSING_PAIR", "GEOMETRY_WARNING", "IMAGE_ONLY_PHASE"}
    failed_statuses = {"FAILED", "MISSING_NIFTI_MEMBER"}
    summary = {
        "created_at": utc_now(),
        "tag": tag,
        "datasets": args.datasets,
        "limit": limit or "",
        "jobs": args.jobs,
        "status_counts": {str(k): int(v) for k, v in counts.items()},
        "status_rows": len(status_rows),
        "lesion_components": len(lesion_rows),
        "status_path": rel(status_path),
        "lesion_path": rel(lesion_path),
        "overall_status": "FAILED"
        if any(counts.get(x, 0) for x in failed_statuses)
        else ("PASS_WITH_WARNINGS" if any(counts.get(x, 0) for x in warning_statuses) else "PASS"),
        "notes": [
            "COALA pairs are symlinked instead of copied.",
            "BARTS, WAW and MCT archive members are extracted selectively and resumably into data_processed/master_native.",
            "WAW IMAGE_ONLY_PHASE rows are expected for non-best-visible phases without tumor masks.",
        ],
    }
    summary_path = REPORTS / f"stage2_nifti_link_summary_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

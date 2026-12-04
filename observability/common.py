"""Shared constants and small utilities (paths, TSV/JSON writers, seeded random streams)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from paths import CONFIGS, DATA_ROOT, PIPELINE, PROJECT_ROOT, WORK_ROOT, project_path, rel_path  # noqa: F401

PROJECT = PROJECT_ROOT

FAMILIES3 = ["SegResNet", "DynUNet", "SwinUNETR"]
ADDITIONAL_FAMILIES = ["UNet", "AttentionUnet", "BasicUNetPlusPlus", "UNETR"]
FAMILIES7 = FAMILIES3 + ADDITIONAL_FAMILIES

# Checkpoint sub-directory (models/observer_bank/<family>/fold_<k>/<tag>/best.pt) of the 15 observer-ensemble models
# trained by pipeline/08_train_observer.py (its --tag argument).
OBSERVER_RUN_TAGS = {fam: {k: "primary" for k in range(5)} for fam in FAMILIES3}

BOOT_SEED = 20260619
BOOT_B = 2000


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S%z")


def md5sum(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for k in row:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: _fmt(row.get(k, "")) for k in fieldnames})


def _fmt(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "NA"
        return f"{float(v):.6g}"
    if isinstance(v, (list, tuple)):
        return json.dumps(list(v))
    return v


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def seed_stream(analysis_id: str) -> np.random.Generator:
    """Independent random stream per analysis id, derived from BOOT_SEED and a hash of the id string."""
    entropy = int(hashlib.sha256(analysis_id.encode()).hexdigest()[:8], 16)
    return seed_stream_entropy(entropy)


def seed_stream_entropy(entropy: int) -> np.random.Generator:
    """Random stream for an explicit 32-bit stream key (seed_stream(id) == seed_stream_entropy(sha256(id)[:8]))."""
    return np.random.default_rng(np.random.SeedSequence([BOOT_SEED, int(entropy)]))


def load_step(filename: str, name: str | None = None):
    """Import a pipeline script (pipeline/<filename>) as a module, e.g. to reuse its functions."""
    path = PIPELINE / filename
    mod_name = name or ("step_" + Path(filename).stem.replace("-", "_"))
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def fixed_image_path(cohort: str, scan_id: str, default: str | Path) -> str:
    """Four COALA images (CAESAR541_0/_1, CAESAR555_0/_1) are uncompressed NIfTI files named .nii.gz, which nibabel cannot
    read; byte-identical gzip copies are expected at data_processed/coala_regz/<scan>/image.nii.gz (see README)."""
    if cohort == "COALA":
        q = PROJECT / "data_processed/coala_regz" / scan_id / "image.nii.gz"
        if q.exists():
            return str(q)
    return str(default)

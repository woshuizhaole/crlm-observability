"""Directory layout of the pipeline.

Two roots are configured with environment variables:

  CRLM_DATA_ROOT  raw downloads (data_raw/), converted and preprocessed images (data_processed/) and the cohort
                  tables written by the conversion steps (metadata/). Default: ./data
  CRLM_WORK_ROOT  everything computed from them (splits/, models/, predictions/, results/, outputs/, raw_outputs/,
                  checkpoints/, reports/, logs/, external_models/, tmp/). Default: ./work

Tables written by the pipeline store paths relative to these roots. project_path() resolves such a relative path:
paths whose first component is data_raw/, data_processed/ or metadata/ are taken relative to CRLM_DATA_ROOT, all
others relative to CRLM_WORK_ROOT; absolute paths are returned unchanged. rel_path() is the inverse.
PROJECT_ROOT supports the `PROJECT_ROOT / "relative/path"` idiom with the same resolution rule.
"""
from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CRLM_DATA_ROOT", "data")).expanduser().resolve()
WORK_ROOT = Path(os.environ.get("CRLM_WORK_ROOT", "work")).expanduser().resolve()
CODE_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = CODE_ROOT / "configs"
PIPELINE = CODE_ROOT / "pipeline"
DATA_TOP_LEVEL = ("data_raw", "data_processed", "metadata")


def project_path(p: str | os.PathLike) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    top = q.parts[0] if q.parts else ""
    return (DATA_ROOT if top in DATA_TOP_LEVEL else WORK_ROOT) / q


def rel_path(p: str | os.PathLike) -> str:
    """Path relative to the most specific matching root (DATA_ROOT or WORK_ROOT); absolute string otherwise."""
    q = Path(p)
    best_root: Path | None = None
    best_rel = q
    for root in (DATA_ROOT, WORK_ROOT):
        try:
            r = q.relative_to(root)
        except ValueError:
            continue
        if best_root is None or len(root.parts) > len(best_root.parts):
            best_root, best_rel = root, r
    return str(best_rel)


class ProjectLayout:
    """`PROJECT_ROOT / "metadata/x.parquet"` -> CRLM_DATA_ROOT/metadata/x.parquet; `PROJECT_ROOT / "results"` -> CRLM_WORK_ROOT/results."""

    def __truediv__(self, other: str | os.PathLike) -> Path:
        return project_path(other)

    def __repr__(self) -> str:
        return f"ProjectLayout(data={DATA_ROOT}, work={WORK_ROOT})"


PROJECT_ROOT = ProjectLayout()

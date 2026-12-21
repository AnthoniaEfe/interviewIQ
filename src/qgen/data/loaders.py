"""Read-only loaders for the Phase 0.2 raw datasets.

Serves: RO1, RO3.

These functions only *read* files under ``data/raw/``. They do not filter,
anonymise, pair, or otherwise transform records. A *loader* is a small helper
that turns files on disk into Python objects so later code does not hard-code
paths. ``data/raw/`` is treated as immutable after download.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from qgen.config import find_project_root

# Hugging Face / GitHub sources recorded here so download and load stay aligned.
DJINNI_CV_REPO = "lang-uk/recruitment-dataset-candidate-profiles-english"
DJINNI_JD_REPO = "lang-uk/recruitment-dataset-job-descriptions-english"
JOBFIT_REPO = "gw0/jobfit-jevbench"
# Official SkillSpan release (NAACL 2022). The task asked for a user-supplied URL;
# none was provided, so this canonical repository is used.
SKILLSPAN_REPO_URL = "https://github.com/kris927b/SkillSpan"
SKILLSPAN_ZIP_URL = "https://github.com/kris927b/SkillSpan/archive/refs/heads/main.zip"

RAW_SUBDIRS = {
    "djinni_cv": "djinni_cv",
    "djinni_jd": "djinni_jd",
    "jobfit_jevbench": "jobfit_jevbench",
    "skillspan": "skillspan",
}


def raw_root(project_root: Path | None = None) -> Path:
    """Return ``<project>/data/raw``."""
    root = project_root or find_project_root()
    return Path(root) / "data" / "raw"


def dataset_dir(name: str, project_root: Path | None = None) -> Path:
    if name not in RAW_SUBDIRS:
        raise KeyError(f"Unknown raw dataset {name!r}. Expected one of {sorted(RAW_SUBDIRS)}.")
    return raw_root(project_root) / RAW_SUBDIRS[name]


def _require_dir(path: Path) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {path}. Run scripts/download_data.py first."
        )
    return path


def _parquet_files(directory: Path) -> list[Path]:
    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {directory}")
    return files


def load_djinni_cvs(project_root: Path | None = None) -> pd.DataFrame:
    """Load the English Djinni candidate-profile table. Serves: RO1."""
    directory = _require_dir(dataset_dir("djinni_cv", project_root))
    frames = [pd.read_parquet(path) for path in _parquet_files(directory)]
    return pd.concat(frames, ignore_index=True)


def load_djinni_jds(project_root: Path | None = None) -> pd.DataFrame:
    """Load the English Djinni job-description table. Serves: RO1."""
    directory = _require_dir(dataset_dir("djinni_jd", project_root))
    frames = [pd.read_parquet(path) for path in _parquet_files(directory)]
    return pd.concat(frames, ignore_index=True)


def load_skillspan_json(split: str, project_root: Path | None = None) -> list[dict[str, Any]]:
    """Load one SkillSpan JSON split (``train``, ``dev``, or ``test``). Serves: RO1."""
    if split not in {"train", "dev", "test"}:
        raise ValueError("SkillSpan split must be train, dev, or test.")
    path = dataset_dir("skillspan", project_root) / "json" / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"SkillSpan JSON split not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    # Some releases store a JSON array rather than JSON Lines.
    if len(rows) == 1 and isinstance(rows[0], list):
        return list(rows[0])
    if not rows:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload
    return rows


def load_skillspan_conll(
    source: str, split: str, project_root: Path | None = None
) -> list[dict[str, Any]]:
    """Load one SkillSpan CoNLL file as sentence records. Serves: RO1.

    Each sentence is ``{tokens, tags_skill, tags_knowledge}``. Blank lines
    separate sentences. Columns are token, skill tag, knowledge tag.
    """
    if source not in {"house", "tech"}:
        raise ValueError("SkillSpan source must be 'house' or 'tech'.")
    if split not in {"train", "dev", "test"}:
        raise ValueError("SkillSpan split must be train, dev, or test.")
    path = (
        dataset_dir("skillspan", project_root)
        / "conll"
        / f"skillspan_{source}_{split}.conll"
    )
    if not path.is_file():
        raise FileNotFoundError(f"SkillSpan CoNLL file not found: {path}")
    sentences: list[dict[str, Any]] = []
    tokens: list[str] = []
    skills: list[str] = []
    knowledge: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line.strip():
                if tokens:
                    sentences.append(
                        {
                            "tokens": tokens,
                            "tags_skill": skills,
                            "tags_knowledge": knowledge,
                            "source": source,
                        }
                    )
                    tokens, skills, knowledge = [], [], []
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(f"Malformed CoNLL line in {path}: {line!r}")
            tokens.append(parts[0])
            skills.append(parts[1])
            knowledge.append(parts[2])
    if tokens:
        sentences.append(
            {
                "tokens": tokens,
                "tags_skill": skills,
                "tags_knowledge": knowledge,
                "source": source,
            }
        )
    return sentences


def jobfit_root(project_root: Path | None = None) -> Path:
    return _require_dir(dataset_dir("jobfit_jevbench", project_root))


def load_jobfit_questions(project_root: Path | None = None) -> dict[str, Any]:
    path = jobfit_root(project_root) / "questions.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_jobfit_jsonl(relative_path: str, project_root: Path | None = None) -> list[dict[str, Any]]:
    path = jobfit_root(project_root) / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"JobFit file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def list_jobfit_cvs(project_root: Path | None = None) -> list[Path]:
    return sorted((jobfit_root(project_root) / "cvs").glob("*.md"))


def list_jobfit_jobs(project_root: Path | None = None) -> list[Path]:
    return sorted((jobfit_root(project_root) / "jobs").rglob("*.md"))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")

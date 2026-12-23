"""Filter and anonymise Djinni CVs and job descriptions.

Serves: RO1, RO3 | Phase 0.3.

The raw tables stay read-only. This module keeps IT-role rows, drops short CVs,
anonymises free text, and writes processed parquet files plus a cleaning report.
A *filter* is a rule that removes a row; every drop is counted so the data card
can report what was excluded and why.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from qgen.config import ConfigError, find_project_root, is_unset, load_yaml, require_set
from qgen.data.anonymise import anonymise_text
from qgen.data.loaders import load_djinni_cvs, load_djinni_jds

CV_OUTPUT_COLUMNS = [
    "id",
    "cv_text",
    "primary_keyword",
    "experience_years",
    "english_level",
    "n_chars",
    "source_id",
]
JD_OUTPUT_COLUMNS = [
    "id",
    "jd_text",
    "primary_keyword",
    "experience_years",
    "n_chars",
    "source_id",
]


def processed_dir(project_root: Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else find_project_root()
    path = root / "data" / "processed"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_djinni_clean_config(project_root: Path | None = None) -> dict[str, Any]:
    """Read cleaning parameters from ``configs/data.yaml``. TBD values are rejected."""
    root = Path(project_root) if project_root is not None else find_project_root()
    raw = load_yaml(root / "configs" / "data.yaml")
    djinni = raw.get("djinni")
    if not isinstance(djinni, dict):
        raise ConfigError("configs/data.yaml is missing a djinni mapping.")
    keywords = require_set(djinni.get("it_keywords"), "data.djinni.it_keywords")
    if not isinstance(keywords, list) or not keywords:
        raise ConfigError("data.djinni.it_keywords must be a non-empty list of Primary Keyword values.")
    seed = require_set(raw.get("seed"), "data.seed")
    return {
        "seed": int(seed),
        "min_cv_chars": int(require_set(djinni.get("min_cv_chars"), "data.djinni.min_cv_chars")),
        "it_keywords": [str(item) for item in keywords],
        "anonymise": bool(djinni.get("anonymise", True)),
    }


def processed_id(kind: str, source_id: str) -> str:
    """Stable local id derived from the original Djinni id. The source id stays in ``source_id``."""
    digest = hashlib.sha256(f"{kind}:{source_id}".encode()).hexdigest()[:16]
    return f"{kind}_{digest}"


def _as_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if pd.isna(value):
        return ""
    return str(value)


def _keyword(value: Any) -> str | None:
    text = _as_text(value).strip()
    return text or None


def _drop(counts: dict[str, int], reason: str) -> None:
    counts[reason] = counts.get(reason, 0) + 1


def clean_cv_frame(
    frame: pd.DataFrame,
    *,
    it_keywords: list[str],
    min_cv_chars: int,
    anonymise: bool,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter and optionally anonymise the raw CV table."""
    allowed = set(it_keywords)
    dropped: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        source_id = _as_text(record.get("id")).strip()
        if not source_id:
            _drop(dropped, "missing_id")
            continue
        keyword = _keyword(record.get("Primary Keyword"))
        if keyword is None:
            _drop(dropped, "missing_primary_keyword")
            continue
        if keyword not in allowed:
            _drop(dropped, "not_it_keyword")
            continue
        raw_text = _as_text(record.get("CV")).strip()
        if not raw_text:
            _drop(dropped, "empty_cv_text")
            continue
        if len(raw_text) < min_cv_chars:
            _drop(dropped, "below_min_cv_chars")
            continue
        text = anonymise_text(raw_text) if anonymise else raw_text
        if not text.strip():
            _drop(dropped, "empty_after_anonymise")
            continue
        english = _keyword(record.get("English Level"))
        years = record.get("Experience Years")
        rows.append(
            {
                "id": processed_id("cv", source_id),
                "cv_text": text,
                "primary_keyword": keyword,
                "experience_years": None if years is None or pd.isna(years) else float(years),
                "english_level": english,
                "n_chars": len(text),
                "source_id": source_id,
            }
        )
    out = pd.DataFrame(rows, columns=CV_OUTPUT_COLUMNS)
    return out, dropped


def _jd_text(record: dict[str, Any]) -> str:
    position = _as_text(record.get("Position")).strip()
    body = _as_text(record.get("Long Description")).strip()
    if position and body:
        return f"{position}\n\n{body}"
    return position or body


def clean_jd_frame(
    frame: pd.DataFrame,
    *,
    it_keywords: list[str],
    anonymise: bool,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter and optionally anonymise the raw JD table. Company names are redacted."""
    allowed = set(it_keywords)
    dropped: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        source_id = _as_text(record.get("id")).strip()
        if not source_id:
            _drop(dropped, "missing_id")
            continue
        keyword = _keyword(record.get("Primary Keyword"))
        if keyword is None:
            _drop(dropped, "missing_primary_keyword")
            continue
        if keyword not in allowed:
            _drop(dropped, "not_it_keyword")
            continue
        raw_text = _jd_text(record)
        if not raw_text:
            _drop(dropped, "empty_jd_text")
            continue
        company = _as_text(record.get("Company Name")).strip()
        text = (
            anonymise_text(raw_text, extra_literals=[company] if company else None)
            if anonymise
            else raw_text
        )
        if not text.strip():
            _drop(dropped, "empty_after_anonymise")
            continue
        rows.append(
            {
                "id": processed_id("jd", source_id),
                "jd_text": text,
                "primary_keyword": keyword,
                "experience_years": _keyword(record.get("Exp Years")),
                "n_chars": len(text),
                "source_id": source_id,
            }
        )
    out = pd.DataFrame(rows, columns=JD_OUTPUT_COLUMNS)
    return out, dropped


def audit_sample(
    cvs: pd.DataFrame,
    jds: pd.DataFrame,
    *,
    seed: int,
    n: int = 50,
) -> pd.DataFrame:
    """Draw a seeded mixed sample for manual PII review."""
    n_cv = min(len(cvs), n // 2)
    n_jd = min(len(jds), n - n_cv)
    cv_part = cvs.sample(n=n_cv, random_state=seed) if n_cv else cvs.iloc[0:0]
    jd_part = jds.sample(n=n_jd, random_state=seed) if n_jd else jds.iloc[0:0]
    rows: list[dict[str, Any]] = []
    for record in cv_part.to_dict(orient="records"):
        rows.append(
            {
                "kind": "cv",
                "id": record["id"],
                "source_id": record["source_id"],
                "primary_keyword": record["primary_keyword"],
                "text": record["cv_text"],
            }
        )
    for record in jd_part.to_dict(orient="records"):
        rows.append(
            {
                "kind": "jd",
                "id": record["id"],
                "source_id": record["source_id"],
                "primary_keyword": record["primary_keyword"],
                "text": record["jd_text"],
            }
        )
    return pd.DataFrame(rows)


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write a parquet file through a sibling temp file so an interrupted write cannot truncate it."""
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(path)


def run_djinni_cleaning(project_root: Path | None = None) -> dict[str, Any]:
    """Clean raw Djinni tables and write processed artifacts. No LLM calls."""
    root = Path(project_root) if project_root is not None else find_project_root()
    cfg = load_djinni_clean_config(root)
    if is_unset(cfg["it_keywords"]):
        raise ConfigError("data.djinni.it_keywords is TBD.")
    raw_cvs = load_djinni_cvs(root)
    raw_jds = load_djinni_jds(root)
    cvs, cv_dropped = clean_cv_frame(
        raw_cvs,
        it_keywords=cfg["it_keywords"],
        min_cv_chars=cfg["min_cv_chars"],
        anonymise=cfg["anonymise"],
    )
    jds, jd_dropped = clean_jd_frame(
        raw_jds,
        it_keywords=cfg["it_keywords"],
        anonymise=cfg["anonymise"],
    )
    out_dir = processed_dir(root)
    cv_path = out_dir / "djinni_cvs.parquet"
    jd_path = out_dir / "djinni_jds.parquet"
    from qgen.data.step_b import apply_step_b, step_b_approved, write_step_b_report

    step_b_report = None
    if step_b_approved(root):
        cvs, jds, step_b_report = apply_step_b(cvs, jds, root)
        write_step_b_report(step_b_report, root)
    _write_parquet_atomic(cvs, cv_path)
    _write_parquet_atomic(jds, jd_path)
    sample = audit_sample(cvs, jds, seed=cfg["seed"], n=50)
    sample_path = out_dir / "pii_audit_sample.jsonl"
    with sample_path.open("w", encoding="utf-8") as handle:
        for record in sample.to_dict(orient="records"):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "seed": cfg["seed"],
        "min_cv_chars": cfg["min_cv_chars"],
        "it_keywords": cfg["it_keywords"],
        "anonymise": cfg["anonymise"],
        "cv": {
            "raw_rows": len(raw_cvs),
            "kept_rows": len(cvs),
            "dropped": cv_dropped,
            "dropped_total": int(sum(cv_dropped.values())),
        },
        "jd": {
            "raw_rows": len(raw_jds),
            "kept_rows": len(jds),
            "dropped": jd_dropped,
            "dropped_total": int(sum(jd_dropped.values())),
        },
        "audit_sample": {
            "path": str(sample_path.relative_to(root)),
            "n": len(sample),
            "n_cv": int((sample["kind"] == "cv").sum()) if len(sample) else 0,
            "n_jd": int((sample["kind"] == "jd").sum()) if len(sample) else 0,
            "seed": cfg["seed"],
        },
        "outputs": {
            "cvs": str(cv_path.relative_to(root)),
            "jds": str(jd_path.relative_to(root)),
        },
    }
    if step_b_report is not None:
        report["cv"]["kept_rows"] = int(step_b_report["cv"]["input_rows"])
        report["jd"]["kept_rows"] = int(step_b_report["jd"]["input_rows"])
        report["step_b"] = {
            "cv_kept_rows": step_b_report["cv"]["kept_rows"],
            "jd_kept_rows": step_b_report["jd"]["kept_rows"],
            "cv_frozen_exceptions": step_b_report["cv"].get("frozen_near_duplicate_exceptions", []),
            "jd_frozen_exceptions": sorted(
                set(step_b_report["jd"].get("frozen_repost_exceptions", []))
                | set(step_b_report["jd"].get("frozen_near_duplicate_exceptions", []))
            ),
        }
    report_path = out_dir / "cleaning_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

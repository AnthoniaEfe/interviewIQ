"""Inspect and convert JobFit-JevBench pairs.

Serves: RO1, RO3 | Phase 0 preprocessing.

JobFit-JevBench stores synthetic CVs, public job posts, LLM-judge fit scores,
and official train/val/test/calib splits. This module reads those files only.
It does not copy code from the dataset repository (AGPL-3.0).

*Spearman correlation* compares the rank order of two score lists. *Quadratic
weighted kappa* is an ordinal agreement score that penalises large disagreements
more than near-misses. Both are computed on the double-rated subset and treated
as a ceiling: a later method cannot be expected to agree with the primary judge
more closely than a second judge already does.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from qgen.config import find_project_root
from qgen.data.loaders import (
    jobfit_root,
    list_jobfit_cvs,
    list_jobfit_jobs,
    load_jobfit_jsonl,
    load_jobfit_questions,
    read_text,
)
from qgen.data.prep.manifest import write_manifest
from qgen.data.prep.pii import scan_for_pii
from qgen.data.prep.text import normalise_unicode

SPLITS = ("train", "val", "test", "calib")
SCORE_DIMENSIONS = (
    "skills_match",
    "experience_level_match",
    "responsibilities_overlap",
    "soft_skills_match",
    "overall_fit",
)
# Data-card sizes measured in Phase 0.2 and reconfirmed by this conversion.
EXPECTED_SPLIT_SIZES = {"train": 3500, "val": 500, "test": 500, "calib": 500}
EXPECTED_TEST_CVS = 25
TEXT_FIX_RULE = (
    "NFKC and mojibake repair, unify newlines to LF, strip trailing spaces on "
    "each line, then strip the document. Markdown and frontmatter are kept."
)
CV_HEADING_NAME_RE = re.compile(r"^#{1,2}\s+(.+)$")
JOBFIT_ROLE_EMPLOYER_RE = re.compile(
    r"(?m)^(#{2,4}\s+[^\n—–|]+?\s+[—–]\s+)([A-Z][^\n(]*)",
)
EMAIL_PLACEHOLDER_RE = re.compile(r"\[email\s+protected\]", re.IGNORECASE)

PAIR_COLUMNS = [
    "pair_id",
    "cv_id",
    "job_id",
    "split",
    "cv_text",
    "job_text",
    *[
        column
        for dim in SCORE_DIMENSIONS
        for column in (dim, f"{dim}_norm", f"{dim}_r2", f"{dim}_r2_norm")
    ],
    "is_double_rated",
    "is_tfidf_nearest_pair",
]


class JobFitJoinError(ValueError):
    """Raised when labels, splits, and document files do not join cleanly."""


def processed_dir(project_root: Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else find_project_root()
    path = root / "data" / "processed"
    path.mkdir(parents=True, exist_ok=True)
    return path


def interim_dir(project_root: Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else find_project_root()
    path = root / "data" / "interim"
    path.mkdir(parents=True, exist_ok=True)
    return path


def fix_jobfit_text(text: str | None) -> str:
    """Apply the documented encoding and whitespace fixes only."""
    value = normalise_unicode("" if text is None else str(text))
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = "\n".join(line.rstrip() for line in value.split("\n"))
    return value.strip()


def anonymised_jobfit_id(relative: str) -> str:
    """Stable processed identifier. Official paths contain person and company names."""
    digest = hashlib.sha256(str(relative).encode("utf-8")).hexdigest()[:16]
    kind = "cv" if str(relative).startswith("cvs/") else "job"
    return f"jobfit_{kind}_{digest}"


def pair_id_for(cv_id: str, job_id: str) -> str:
    return f"{cv_id}::{job_id}"


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[index]


def _is_missing_score(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, float) and math.isnan(value)


def _score_summary(rows: Sequence[Mapping[str, Any]], question_ids: Sequence[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for question_id in question_ids:
        key = f"{question_id}_score"
        missing_key = 0
        none_count = 0
        numbers: list[float] = []
        for row in rows:
            if key not in row:
                missing_key += 1
                continue
            value = row[key]
            if _is_missing_score(value):
                none_count += 1
                continue
            numbers.append(float(value))
        unique = sorted(set(numbers))
        summary[question_id] = {
            "missing_key": missing_key,
            "none": none_count,
            "n": len(numbers),
            "min": min(numbers) if numbers else None,
            "max": max(numbers) if numbers else None,
            "unique_n": len(unique),
            "unique_values": unique,
        }
    return summary


def _cv_heading_name(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = CV_HEADING_NAME_RE.match(stripped)
        return match.group(1).strip() if match else None
    return None


def _redact_jobfit_header_name(text: str) -> str:
    """Replace the CV heading name, and later copies of that name, with [NAME]."""
    lines = text.splitlines()
    name = ""
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        match = CV_HEADING_NAME_RE.match(stripped)
        if match is None:
            break
        heading = match.group(1).strip()
        candidate = re.split(r"\s+[|·—-]\s+", heading, maxsplit=1)[0].strip()
        words = candidate.split()
        if 1 <= len(words) <= 4 and all(word[:1].isupper() for word in words):
            name = candidate
            lines[index] = line.replace(candidate, "[NAME]", 1)
        break
    value = "\n".join(lines)
    if name:
        value = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "[NAME]", value)
    value = JOBFIT_ROLE_EMPLOYER_RE.sub(lambda m: f"{m.group(1)}[COMPANY]", value)
    return value


def _redact_jobfit_company(text: str) -> str:
    """Replace the company named in a JobFit job front-matter block."""
    match = re.search(r"(?m)^company:\s*(.+?)\s*$", text)
    if match is None:
        return text
    company = match.group(1).strip().strip("'\"")
    if len(company) < 2:
        return text
    value = re.sub(rf"(?<!\w){re.escape(company)}(?!\w)", "[COMPANY]", text, flags=re.IGNORECASE)
    first = company.split()[0]
    if len(first) >= 3 and first.lower() not in {"the", "and"}:
        value = re.sub(rf"(?<!\w){re.escape(first)}(?!\w)", "[COMPANY]", value)
    return value


def _pii_report(texts: Sequence[str], *, kind: str) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    docs_with_any = 0
    heading_names = 0
    email_placeholders = 0
    for text in texts:
        scan = scan_for_pii(text, use_spacy=False)
        totals.update(scan["counts"])
        if scan["total"]:
            docs_with_any += 1
        if kind == "cv" and _cv_heading_name(text):
            heading_names += 1
        email_placeholders += len(EMAIL_PLACEHOLDER_RE.findall(text))
    report = {
        "documents": len(texts),
        "documents_with_regex_hit": docs_with_any,
        "regex_counts": dict(totals),
        "email_placeholders": email_placeholders,
        "spacy_available": False,
    }
    if kind == "cv":
        report["markdown_heading_names"] = heading_names
        report["note"] = (
            "Regex NAME matches were counted with spaCy disabled. CV person names "
            "usually sit in a Markdown heading, so heading-name counts are reported "
            "separately."
        )
    return report


def _load_split_map(project_root: Path) -> dict[tuple[str, str], str]:
    mapping: dict[tuple[str, str], str] = {}
    for split in SPLITS:
        for row in load_jobfit_jsonl(f"splits/{split}.jsonl", project_root):
            key = (str(row["cv"]), str(row["job"]))
            if key in mapping:
                raise JobFitJoinError(f"Pair {key} appears in more than one official split.")
            mapping[key] = split
    return mapping


def inspect_jobfit(project_root: Path | None = None) -> dict[str, Any]:
    """Measure JobFit layout, links, scores, lengths, and PII. No writes except caller."""
    root = Path(project_root) if project_root is not None else find_project_root()
    raw = jobfit_root(root)
    questions = load_jobfit_questions(root)
    pairs = load_jobfit_jsonl("labels/pairs.jsonl", root)
    pairs_double = load_jobfit_jsonl("labels/pairs_double.jsonl", root)
    cvs_labels = load_jobfit_jsonl("labels/cvs.jsonl", root)
    jobs_labels = load_jobfit_jsonl("labels/jobs.jsonl", root)
    cvs_double = load_jobfit_jsonl("labels/cvs_double.jsonl", root)
    jobs_double = load_jobfit_jsonl("labels/jobs_double.jsonl", root)
    split_rows = {split: load_jobfit_jsonl(f"splits/{split}.jsonl", root) for split in SPLITS}

    pairwise_ids = [qid for qid, spec in questions.items() if spec.get("scope") == "pairwise"]
    cv_ids = [qid for qid, spec in questions.items() if spec.get("scope") == "cv"]
    job_qids = [qid for qid, spec in questions.items() if spec.get("scope") == "job"]

    pair_keys = [(str(row["cv"]), str(row["job"])) for row in pairs]
    pair_key_set = set(pair_keys)
    split_map = _load_split_map(root)
    cv_files = {f"cvs/{path.name}" for path in list_jobfit_cvs(root)}
    job_files = {str(path.relative_to(raw)) for path in list_jobfit_jobs(root)}

    split_stats: dict[str, Any] = {}
    cv_sets: dict[str, set[str]] = {}
    job_sets: dict[str, set[str]] = {}
    for split, rows in split_rows.items():
        cvs = {str(row["cv"]) for row in rows}
        jobs = {str(row["job"]) for row in rows}
        cv_sets[split] = cvs
        job_sets[split] = jobs
        split_stats[split] = {
            "pairs": len(rows),
            "distinct_cvs": len(cvs),
            "distinct_jobs": len(jobs),
            "jobs_per_cv": dict(Counter(Counter(str(row["cv"]) for row in rows).values())),
        }

    cv_overlap = {
        f"{a}&{b}": len(cv_sets[a] & cv_sets[b])
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1 :]
    }
    job_overlap = {
        f"{a}&{b}": len(job_sets[a] & job_sets[b])
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1 :]
    }

    double_keys = {(str(row["cv"]), str(row["job"])) for row in pairs_double}
    double_by_split = Counter(split_map[key] for key in double_keys if key in split_map)
    double_cvs = {key[0] for key in double_keys}

    cv_texts = [read_text(path) for path in list_jobfit_cvs(root)]
    job_texts = [read_text(path) for path in list_jobfit_jobs(root)]
    cv_lens = [len(text) for text in cv_texts]
    job_lens = [len(text) for text in job_texts]

    pair_fields = sorted({key for row in pairs for key in row})
    sampling_fields = [
        field
        for field in pair_fields
        if any(token in field.lower() for token in ("tfidf", "nearest", "sample", "random"))
    ]

    return {
        "layout": {
            "questions": "questions.json",
            "cvs": "cvs/*.md",
            "jobs": "jobs/<company>/*.md",
            "labels": [
                "labels/pairs.jsonl",
                "labels/pairs_double.jsonl",
                "labels/cvs.jsonl",
                "labels/cvs_double.jsonl",
                "labels/jobs.jsonl",
                "labels/jobs_double.jsonl",
            ],
            "splits": [f"splits/{split}.jsonl" for split in SPLITS],
        },
        "id_fields": {
            "pair": ["cv", "job"],
            "split": ["cv", "job"],
            "cv_label": ["cv"],
            "job_label": ["job"],
            "note": "Paths are relative to the corpus root, for example cvs/<name>.md.",
        },
        "link_rule": "Join labels and splits on the (cv, job) path pair. Document text is read from those paths.",
        "questions": {
            qid: {
                "name": spec.get("name"),
                "scope": spec.get("scope"),
                "type": spec.get("type"),
                "n_criteria": len(spec.get("criteria") or []),
                "criteria": spec.get("criteria"),
            }
            for qid, spec in questions.items()
        },
        "score_scale_note": (
            "questions.json describes five ordinal criteria. Measured pair scores "
            "already lie on [0, 1] but use a finer grid than 0, 0.25, 0.5, 0.75, 1."
        ),
        "counts": {
            "cv_files": len(cv_files),
            "job_files": len(job_files),
            "pairs": len(pairs),
            "unique_pairs": len(pair_key_set),
            "pairs_double": len(pairs_double),
            "cv_labels": len(cvs_labels),
            "job_labels": len(jobs_labels),
            "cv_labels_double": len(cvs_double),
            "job_labels_double": len(jobs_double),
            "unused_jobs": sorted(job_files - {str(row["job"]) for row in pairs}),
        },
        "splits": split_stats,
        "cv_overlap": cv_overlap,
        "job_overlap": job_overlap,
        "test_distinct_cvs": split_stats["test"]["distinct_cvs"],
        "pair_scores": _score_summary(pairs, pairwise_ids),
        "pair_double_scores": _score_summary(pairs_double, pairwise_ids),
        "cv_scores": _score_summary(cvs_labels, cv_ids),
        "job_scores": _score_summary(jobs_labels, job_qids),
        "double_rated": {
            "pairs": len(double_keys),
            "orphan_pairs": len(double_keys - pair_key_set),
            "cvs": len(double_cvs),
            "jobs": len({key[1] for key in double_keys}),
            "by_split": dict(double_by_split),
            "cvs_equal_test_cvs": double_cvs == cv_sets["test"],
            "pairs_per_cv": {
                "min": min(Counter(key[0] for key in double_keys).values()) if double_keys else 0,
                "max": max(Counter(key[0] for key in double_keys).values()) if double_keys else 0,
            },
        },
        "labeling_method": {
            "pairs": dict(Counter(str(row.get("labeling_method")) for row in pairs)),
            "pairs_double": dict(Counter(str(row.get("labeling_method")) for row in pairs_double)),
        },
        "sampling": {
            "dataset_exposes_per_pair_flag": bool(sampling_fields),
            "fields": sampling_fields,
            "readme_construction": (
                "The dataset README states that each CV is paired with 20 jobs, "
                "half nearest by TF-IDF and half random. No per-pair flag is stored."
            ),
        },
        "text": {
            "cv_format": "Markdown CV; most files start with a name heading.",
            "job_format": "Markdown job post with YAML frontmatter (company, title, location, url, posted_at).",
            "cv_chars": {
                "min": min(cv_lens) if cv_lens else None,
                "median": _quantile(cv_lens, 0.5),
                "p95": _quantile(cv_lens, 0.95),
                "max": max(cv_lens) if cv_lens else None,
            },
            "job_chars": {
                "min": min(job_lens) if job_lens else None,
                "median": _quantile(job_lens, 0.5),
                "p95": _quantile(job_lens, 0.95),
                "max": max(job_lens) if job_lens else None,
            },
        },
        "pii": {
            "cv": _pii_report(cv_texts, kind="cv"),
            "job": _pii_report(job_texts, kind="job"),
            "text_rewritten": False,
        },
        "join_preview": {
            "duplicate_pair_keys": len(pair_keys) - len(pair_key_set),
            "split_pairs": len(split_map),
            "labelled_pairs_missing_from_splits": len(pair_key_set - set(split_map)),
            "split_pairs_missing_labels": len(set(split_map) - pair_key_set),
            "pair_cvs_missing_files": sorted({cv for cv, _ in pair_key_set} - cv_files),
            "pair_jobs_missing_files": sorted({job for _, job in pair_key_set} - job_files),
        },
        "cv_double_missing_fields": sorted(
            {key for row in cvs_labels for key in row} - {key for row in cvs_double for key in row}
        ),
        "job_double_missing_fields": sorted(
            {key for row in jobs_labels for key in row} - {key for row in jobs_double for key in row}
        ),
    }


def _rankdata(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start
        while end + 1 < len(indexed) and indexed[end + 1][1] == indexed[start][1]:
            end += 1
        average = (start + end) / 2.0 + 1.0
        for index in range(start, end + 1):
            ranks[indexed[index][0]] = average
        start = end + 1
    return ranks


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    n = len(left)
    if n == 0:
        return float("nan")
    mean_left = sum(left) / n
    mean_right = sum(right) / n
    num = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right))
    den_left = math.sqrt(sum((a - mean_left) ** 2 for a in left))
    den_right = math.sqrt(sum((b - mean_right) ** 2 for b in right))
    if den_left == 0.0 or den_right == 0.0:
        return float("nan")
    return num / (den_left * den_right)


def spearman_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    """Spearman rank correlation with average ranks for ties."""
    if len(left) != len(right):
        raise ValueError("Spearman inputs must have the same length.")
    if not left:
        return float("nan")
    return _pearson(_rankdata(left), _rankdata(right))


def quadratic_weighted_kappa(left: Sequence[float], right: Sequence[float]) -> float:
    """Quadratic weighted kappa on the ordered unique scores observed in either list."""
    if len(left) != len(right):
        raise ValueError("Kappa inputs must have the same length.")
    if not left:
        return float("nan")
    categories = sorted(set(left) | set(right))
    k = len(categories)
    if k == 1:
        return 1.0
    index = {value: i for i, value in enumerate(categories)}
    n = len(left)
    observed = [[0.0] * k for _ in range(k)]
    for a, b in zip(left, right):
        observed[index[a]][index[b]] += 1.0
    hist_left = [sum(observed[i][j] for j in range(k)) for i in range(k)]
    hist_right = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    numerator = 0.0
    denominator = 0.0
    scale = float(k - 1)
    for i in range(k):
        for j in range(k):
            weight = ((i - j) / scale) ** 2
            numerator += weight * (observed[i][j] / n)
            denominator += weight * (hist_left[i] / n) * (hist_right[j] / n)
    if denominator == 0.0:
        return 1.0 if numerator == 0.0 else 0.0
    return 1.0 - (numerator / denominator)


def inter_rater_agreement(frame: pd.DataFrame) -> dict[str, Any]:
    """Agreement on the double-rated subset. Serves as a later evaluation ceiling."""
    subset = frame.loc[frame["is_double_rated"]].copy()
    by_dimension: dict[str, Any] = {}
    for dim in SCORE_DIMENSIONS:
        primary = [float(v) for v in subset[dim].tolist()]
        second = [float(v) for v in subset[f"{dim}_r2"].tolist()]
        exact = (
            sum(1 for a, b in zip(primary, second) if a == b) / len(primary) if primary else float("nan")
        )
        mae = (
            sum(abs(a - b) for a, b in zip(primary, second)) / len(primary) if primary else float("nan")
        )
        by_dimension[dim] = {
            "n": len(primary),
            "spearman": spearman_correlation(primary, second),
            "quadratic_weighted_kappa": quadratic_weighted_kappa(primary, second),
            "exact_agreement": exact,
            "mean_absolute_error": mae,
            "primary_mean": (sum(primary) / len(primary)) if primary else None,
            "second_mean": (sum(second) / len(second)) if second else None,
        }
    return {
        "n_double_rated_pairs": len(subset),
        "n_double_rated_cvs": int(subset["cv_id"].nunique()) if len(subset) else 0,
        "raters": {
            "primary": "llm-judge:claude-sonnet-5",
            "second": "llm-judge:claude-opus-5-5",
        },
        "note": (
            "These agreement figures are the ceiling for any later method scored "
            "against the primary JobFit labels. The labels are LLM-judge scores, "
            "not human recruiter ratings."
        ),
        "dimensions": by_dimension,
    }


def _normalise_score(value: float) -> float:
    """Original JobFit pair scores already lie on [0, 1], so the copy is identity."""
    number = float(value)
    if number < 0.0 or number > 1.0:
        raise JobFitJoinError(f"Score {number} is outside the documented [0, 1] range.")
    return number


def _require_score(row: Mapping[str, Any], question_id: str, source: str) -> float:
    key = f"{question_id}_score"
    if key not in row or _is_missing_score(row[key]):
        raise JobFitJoinError(f"Missing {key} in {source} for {(row.get('cv'), row.get('job'))}.")
    return float(row[key])


def validate_join_integrity(
    frame: pd.DataFrame,
    *,
    labels: Sequence[Mapping[str, Any]],
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    expected_split_sizes: Mapping[str, int] | None = None,
    expected_test_cvs: int | None = None,
) -> None:
    """Fail loudly if labels, splits, and processed rows do not match one-to-one."""
    label_keys = [(str(row["cv"]), str(row["job"])) for row in labels]
    if len(label_keys) != len(set(label_keys)):
        raise JobFitJoinError("Primary labels contain duplicate (cv, job) keys.")
    split_keys: list[tuple[str, str]] = []
    split_of: dict[tuple[str, str], str] = {}
    for split, rows in splits.items():
        for row in rows:
            key = (anonymised_jobfit_id(str(row["cv"])), anonymised_jobfit_id(str(row["job"])))
            if key in split_of:
                raise JobFitJoinError(f"Split key {key} is not unique.")
            split_of[key] = split
            split_keys.append(key)
    label_set = {(anonymised_jobfit_id(cv), anonymised_jobfit_id(job)) for cv, job in label_keys}
    split_set = set(split_keys)
    if label_set != split_set:
        missing = sorted(label_set - split_set)[:5]
        extra = sorted(split_set - label_set)[:5]
        raise JobFitJoinError(
            f"Labels and splits do not match. labels-not-in-splits={missing}; "
            f"splits-not-in-labels={extra}."
        )
    processed_keys = list(zip(frame["cv_id"].astype(str), frame["job_id"].astype(str)))
    if len(processed_keys) != len(set(processed_keys)):
        raise JobFitJoinError("Processed table contains duplicate pair keys.")
    if set(processed_keys) != label_set:
        raise JobFitJoinError("Processed table does not contain exactly one row per label.")
    if int(frame["pair_id"].nunique()) != len(frame):
        raise JobFitJoinError("pair_id is not unique.")
    for cv_id, job_id, split in zip(frame["cv_id"], frame["job_id"], frame["split"]):
        if split_of[(str(cv_id), str(job_id))] != str(split):
            raise JobFitJoinError(f"Processed split mismatch for {(cv_id, job_id)}.")
    if expected_split_sizes is not None:
        observed = frame["split"].value_counts().to_dict()
        for split, expected in expected_split_sizes.items():
            if int(observed.get(split, 0)) != int(expected):
                raise JobFitJoinError(
                    f"Split {split} has {observed.get(split, 0)} rows; data card expects {expected}."
                )
    if expected_test_cvs is not None:
        test_cvs = int(frame.loc[frame["split"] == "test", "cv_id"].nunique())
        if test_cvs != expected_test_cvs:
            raise JobFitJoinError(
                f"Test split has {test_cvs} distinct CVs; data card expects {expected_test_cvs}."
            )


def build_jobfit_pairs(project_root: Path | None = None) -> pd.DataFrame:
    """Join official JobFit labels, splits, and document text into one table."""
    root = Path(project_root) if project_root is not None else find_project_root()
    raw = jobfit_root(root)
    labels = load_jobfit_jsonl("labels/pairs.jsonl", root)
    doubles = {
        (str(row["cv"]), str(row["job"])): row
        for row in load_jobfit_jsonl("labels/pairs_double.jsonl", root)
    }
    split_map = _load_split_map(root)
    text_cache: dict[str, str] = {}

    def document_text(relative: str) -> str:
        if relative not in text_cache:
            path = raw / relative
            if not path.is_file():
                raise JobFitJoinError(f"Document file missing for id {relative}.")
            from qgen.data.prep.pii import scrub_pii

            cleaned = scrub_pii(fix_jobfit_text(read_text(path)), use_spacy=False)[0]
            if relative.startswith("cvs/"):
                cleaned = _redact_jobfit_header_name(cleaned)
            elif relative.startswith("jobs/"):
                cleaned = _redact_jobfit_company(cleaned)
            text_cache[relative] = cleaned
        return text_cache[relative]

    records: list[dict[str, Any]] = []
    for row in labels:
        cv_id = str(row["cv"])
        job_id = str(row["job"])
        key = (cv_id, job_id)
        if key not in split_map:
            raise JobFitJoinError(f"Label {key} is not in any official split.")
        second = doubles.get(key)
        public_cv = anonymised_jobfit_id(cv_id)
        public_job = anonymised_jobfit_id(job_id)
        record: dict[str, Any] = {
            "pair_id": pair_id_for(public_cv, public_job),
            "cv_id": public_cv,
            "job_id": public_job,
            "split": split_map[key],
            "cv_text": document_text(cv_id),
            "job_text": document_text(job_id),
            "is_double_rated": second is not None,
            "is_tfidf_nearest_pair": pd.NA,
        }
        for dim in SCORE_DIMENSIONS:
            score = _require_score(row, dim, "labels/pairs.jsonl")
            record[dim] = score
            record[f"{dim}_norm"] = _normalise_score(score)
            if second is None:
                record[f"{dim}_r2"] = pd.NA
                record[f"{dim}_r2_norm"] = pd.NA
            else:
                score_r2 = _require_score(second, dim, "labels/pairs_double.jsonl")
                record[f"{dim}_r2"] = score_r2
                record[f"{dim}_r2_norm"] = _normalise_score(score_r2)
        records.append(record)

    unused_double = set(doubles) - {(str(row["cv"]), str(row["job"])) for row in labels}
    if unused_double:
        raise JobFitJoinError(f"Double-rated pairs missing from primary labels: {sorted(unused_double)[:5]}")

    frame = pd.DataFrame.from_records(records, columns=PAIR_COLUMNS)
    frame["is_tfidf_nearest_pair"] = frame["is_tfidf_nearest_pair"].astype("boolean")
    frame["is_double_rated"] = frame["is_double_rated"].astype(bool)
    return frame


def convert_jobfit(project_root: Path | None = None) -> dict[str, Any]:
    """Inspect, convert, validate, and write JobFit processed artefacts."""
    root = Path(project_root) if project_root is not None else find_project_root()
    inspect_report = inspect_jobfit(root)
    inspect_path = interim_dir(root) / "jobfit_inspect.json"
    inspect_path.write_text(json.dumps(inspect_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    frame = build_jobfit_pairs(root)
    labels = load_jobfit_jsonl("labels/pairs.jsonl", root)
    splits = {split: load_jobfit_jsonl(f"splits/{split}.jsonl", root) for split in SPLITS}
    raw_present = (root / "data" / "raw" / "jobfit_jevbench" / "labels" / "pairs.jsonl").is_file()
    expected_sizes = EXPECTED_SPLIT_SIZES if raw_present and len(frame) == 5000 else None
    expected_test_cvs = EXPECTED_TEST_CVS if expected_sizes is not None else None
    validate_join_integrity(
        frame,
        labels=labels,
        splits=splits,
        expected_split_sizes=expected_sizes,
        expected_test_cvs=expected_test_cvs,
    )

    out_dir = processed_dir(root)
    pairs_path = out_dir / "jobfit_pairs.parquet"
    frame.to_parquet(pairs_path, index=False)

    agreement = inter_rater_agreement(frame)
    agreement_path = out_dir / "jobfit_agreement.json"
    agreement_path.write_text(json.dumps(agreement, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    raw = jobfit_root(root)
    input_files = [
        raw / "questions.json",
        raw / "labels" / "pairs.jsonl",
        raw / "labels" / "pairs_double.jsonl",
        *[raw / "splits" / f"{split}.jsonl" for split in SPLITS],
    ]
    output_files = [pairs_path, agreement_path, inspect_path]
    step_counts = [
        {
            "step": "inspect",
            "pairs": inspect_report["counts"]["pairs"],
            "test_cvs": inspect_report["test_distinct_cvs"],
        },
        {
            "step": "convert",
            "pairs": len(frame),
            "split_sizes": {split: int((frame["split"] == split).sum()) for split in SPLITS},
            "double_rated": int(frame["is_double_rated"].sum()),
            "text_fix_rule": TEXT_FIX_RULE,
            "pii_rewritten": True,
            "id_rule": "sha256 of the official relative path; official paths contain names",
        },
        {
            "step": "agreement",
            "n_double_rated_pairs": agreement["n_double_rated_pairs"],
        },
    ]
    manifest = write_manifest(
        out_dir / "jobfit.manifest.json",
        project_root=root,
        input_files=input_files,
        output_files=output_files,
        config={
            "splits": list(SPLITS),
            "score_dimensions": list(SCORE_DIMENSIONS),
            "text_fix_rule": TEXT_FIX_RULE,
            "normalisation": "identity; original pair scores already lie on [0, 1]",
            "is_tfidf_nearest_pair": "null; dataset does not expose a per-pair sampling flag",
            "bootstrap_group": "cv_id",
        },
        step_counts=step_counts,
        extra={
            "sampling_exposed": inspect_report["sampling"]["dataset_exposes_per_pair_flag"],
            "pii_scan": inspect_report["pii"],
            "agreement_overall_fit": agreement["dimensions"]["overall_fit"],
        },
    )
    return {
        "inspect": inspect_report,
        "n_pairs": len(frame),
        "split_sizes": {split: int((frame["split"] == split).sum()) for split in SPLITS},
        "test_cvs": int(frame.loc[frame["split"] == "test", "cv_id"].nunique()),
        "double_rated": int(frame["is_double_rated"].sum()),
        "agreement": agreement,
        "manifest": manifest,
        "outputs": [
            str(path.relative_to(root))
            for path in [pairs_path, agreement_path, inspect_path, out_dir / "jobfit.manifest.json"]
        ],
    }

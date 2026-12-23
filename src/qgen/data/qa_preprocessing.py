"""Quality checks for Phase 0 preprocessing.

Serves: RO3 | Phase 0 preprocessing.

This module reads processed artefacts and manifests. It does not construct
CV–JD pairs. A *funnel* is the row count after each cleaning step. A
*near-duplicate* is a different document whose token-shingle Jaccard similarity
is at least the configured threshold. Pairwise TF-IDF over the full Djinni
tables is not used here because a dense similarity matrix would not fit in
memory; MinHash locality-sensitive hashing finds candidate pairs, then exact
Jaccard verifies them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.config import find_project_root, is_unset, load_yaml
from qgen.data.anonymise import _header_name_candidate
from qgen.data.freeze import write_freeze
from qgen.data.loaders import load_djinni_cvs, load_djinni_jds
from qgen.data.prep.manifest import file_sha256
from qgen.data.prep.pii import scan_for_pii
from qgen.data.prep.text import lexical_form
from qgen.data.prep.tokens import count_tokens, tokenizer_name
from qgen.llm.tokens import encoding_for_model

SEED = 42
AUDIT_N = 50
NEAR_DUP_PERMUTATIONS = 64
NEAR_DUP_BANDS = 16
BASELINE_PROMPT_PREFIX = (
    "Write interview questions for this candidate and job.\n"
    "Use only the CV and job description below.\n"
    "CV:\n"
)
BASELINE_PROMPT_MID = "\nJOB DESCRIPTION:\n"
TREATMENT_PROMPT_PREFIX = (
    "Write interview questions from extracted profile fields and a gap matrix.\n"
    "CV FIELDS:\n"
)
TREATMENT_PROMPT_MID = "\nJOB FIELDS:\n"
TREATMENT_PROMPT_GAP = "\nGAP MATRIX:\n"

PROCESSED_FREEZE_FILES = (
    "data/processed/djinni_cvs.parquet",
    "data/processed/djinni_jds.parquet",
    "data/processed/cleaning_report.json",
    "data/processed/pii_audit_sample.jsonl",
    "data/processed/skillspan_train.jsonl",
    "data/processed/skillspan_dev.jsonl",
    "data/processed/skillspan_test.jsonl",
    "data/processed/skillspan_lexicon.json",
    "data/processed/skillspan_dev_slice50.jsonl",
    "data/processed/skillspan.manifest.json",
    "data/processed/jobfit_pairs.parquet",
    "data/processed/jobfit_agreement.json",
    "data/processed/jobfit.manifest.json",
    "data/processed/step_b_report.json",
    "data/splits/pair_llm_texts.parquet",
    "data/splits/pair_llm_texts.manifest.json",
)

PREP_SCRIPTS = (
    ("scripts/clean_djinni.py", (
        "data/processed/djinni_cvs.parquet",
        "data/processed/djinni_jds.parquet",
        "data/processed/cleaning_report.json",
        "data/processed/pii_audit_sample.jsonl",
        "data/processed/step_b_report.json",
    )),
    ("scripts/prep_djinni_cv.py", (
        "data/interim/djinni_cv_inspect.json",
        "data/interim/djinni_cv_inspect_examples.json",
    )),
    ("scripts/prep_djinni_jd.py", (
        "data/interim/djinni_jd_inspect.json",
        "data/interim/djinni_jd_inspect_examples.json",
    )),
    ("scripts/prep_skillspan.py", (
        "data/processed/skillspan_train.jsonl",
        "data/processed/skillspan_dev.jsonl",
        "data/processed/skillspan_test.jsonl",
        "data/processed/skillspan_lexicon.json",
        "data/processed/skillspan_dev_slice50.jsonl",
        "data/processed/skillspan.manifest.json",
    )),
    ("scripts/prep_jobfit.py", (
        "data/processed/jobfit_pairs.parquet",
        "data/processed/jobfit_agreement.json",
        "data/processed/jobfit.manifest.json",
    )),
)


def _root(project_root: Path | None) -> Path:
    return Path(project_root) if project_root is not None else find_project_root()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _quantile_map(values: Sequence[float]) -> dict[str, float | None]:
    if not len(values):
        return {key: None for key in ("min", "p25", "median", "p75", "p95", "max", "mean")}
    array = np.asarray(values, dtype=float)
    return {
        "min": float(np.min(array)),
        "p25": float(np.quantile(array, 0.25)),
        "median": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def _share_table(series: pd.Series) -> list[dict[str, Any]]:
    counts = series.fillna("(missing)").astype(str).value_counts(dropna=False)
    total = int(counts.sum()) or 1
    return [
        {"value": str(value), "n": int(count), "share": float(count) / total}
        for value, count in counts.items()
    ]


def cv_seniority(years: Any) -> str:
    if years is None or (isinstance(years, float) and np.isnan(years)) or pd.isna(years):
        return "unknown"
    value = float(years)
    if value < 2:
        return "junior"
    if value < 5:
        return "middle"
    return "senior"


def jd_seniority(label: Any) -> str:
    text = "" if label is None or (isinstance(label, float) and np.isnan(label)) else str(label).strip()
    mapping = {
        "no_exp": "junior",
        "1y": "junior",
        "2y": "middle",
        "3y": "middle",
        "5y": "senior",
    }
    return mapping.get(text, "unknown" if not text else text)


def _count_tokens_many(texts: Sequence[str], model: str = "gpt-6-luna") -> np.ndarray:
    encoding, _ = encoding_for_model(model)
    if encoding is not None and hasattr(encoding, "encode_ordinary_batch"):
        encoded = encoding.encode_ordinary_batch(list(texts))
        return np.array([len(item) for item in encoded], dtype=int)
    if encoding is not None and hasattr(encoding, "encode_batch"):
        encoded = encoding.encode_batch(list(texts))
        return np.array([len(item) for item in encoded], dtype=int)
    return np.array([count_tokens(text, model=model) for text in texts], dtype=int)


def collect_funnel(project_root: Path | None = None) -> dict[str, Any]:
    root = _root(project_root)
    cleaning = _read_json(root / "data" / "processed" / "cleaning_report.json")
    skillspan = _read_json(root / "data" / "processed" / "skillspan.manifest.json")
    jobfit = _read_json(root / "data" / "processed" / "jobfit.manifest.json")

    def drop_share(raw: int, dropped: Mapping[str, int]) -> dict[str, Any]:
        return {
            reason: {"n": int(count), "share_of_raw": (int(count) / raw) if raw else 0.0}
            for reason, count in dropped.items()
        }

    cv_raw = int(cleaning["cv"]["raw_rows"])
    jd_raw = int(cleaning["jd"]["raw_rows"])
    skill_steps = {step["step"]: step for step in skillspan["steps"]}
    jobfit_steps = {step["step"]: step for step in jobfit["steps"]}
    return {
        "djinni_cv": {
            "source": "data/processed/cleaning_report.json",
            "steps": [
                {"step": "raw", "rows": cv_raw},
                {"step": "phase_0_3_filter_anonymise", "rows": int(cleaning["cv"]["kept_rows"])},
                {
                    "step": "step_b_approved_preprocess",
                    "rows": (cleaning.get("step_b") or {}).get("cv_kept_rows"),
                    "status": "applied" if cleaning.get("step_b") else "not_run_awaiting_approval",
                },
            ],
            "dropped": drop_share(cv_raw, cleaning["cv"]["dropped"]),
            "dropped_total": int(cleaning["cv"]["dropped_total"]),
            "kept_share": int(cleaning["cv"]["kept_rows"]) / cv_raw,
        },
        "djinni_jd": {
            "source": "data/processed/cleaning_report.json",
            "steps": [
                {"step": "raw", "rows": jd_raw},
                {"step": "phase_0_3_filter_anonymise", "rows": int(cleaning["jd"]["kept_rows"])},
                {
                    "step": "step_b_approved_preprocess",
                    "rows": (cleaning.get("step_b") or {}).get("jd_kept_rows"),
                    "status": "applied" if cleaning.get("step_b") else "not_run_awaiting_approval",
                },
            ],
            "dropped": drop_share(jd_raw, cleaning["jd"]["dropped"]),
            "dropped_total": int(cleaning["jd"]["dropped_total"]),
            "kept_share": int(cleaning["jd"]["kept_rows"]) / jd_raw,
        },
        "skillspan": {
            "source": "data/processed/skillspan.manifest.json",
            "steps": [
                {"step": "official_json", "rows": skill_steps["inspect"]["sentences"]},
                {"step": "convert_keep_official_splits", "rows": skill_steps["convert"]["sentences"]},
            ],
            "dropped_total": 0,
            "note": "No SkillSpan sentences were dropped, deduplicated, or filtered.",
        },
        "jobfit": {
            "source": "data/processed/jobfit.manifest.json",
            "steps": [
                {"step": "labelled_pairs", "rows": jobfit_steps["inspect"]["pairs"]},
                {"step": "join_official_splits", "rows": jobfit_steps["convert"]["pairs"]},
            ],
            "dropped_total": 0,
            "note": "Official JobFit splits were kept. No pairs were dropped.",
        },
    }


def collect_distributions(project_root: Path | None = None) -> dict[str, Any]:
    root = _root(project_root)
    raw_cvs = load_djinni_cvs(root)
    raw_jds = load_djinni_jds(root)
    cvs = pd.read_parquet(root / "data" / "processed" / "djinni_cvs.parquet")
    jds = pd.read_parquet(root / "data" / "processed" / "djinni_jds.parquet")
    keywords = set(load_yaml(root / "configs" / "data.yaml")["djinni"]["it_keywords"])

    raw_cv_text = raw_cvs["CV"].fillna("").astype(str)
    raw_jd_text = (
        raw_jds["Position"].fillna("").astype(str).str.strip()
        + "\n\n"
        + raw_jds["Long Description"].fillna("").astype(str).str.strip()
    ).str.strip()
    cv_tokens = _count_tokens_many(cvs["cv_text"].fillna("").astype(str).tolist())
    jd_tokens = _count_tokens_many(jds["jd_text"].fillna("").astype(str).tolist())

    raw_cv_it = raw_cvs[raw_cvs["Primary Keyword"].isin(keywords)]
    raw_jd_it = raw_jds[raw_jds["Primary Keyword"].isin(keywords)]
    jd_english_after = raw_jds.set_index(raw_jds["id"].astype(str)).loc[
        jds["source_id"].astype(str), "English Level"
    ]

    prep = load_yaml(root / "configs" / "prep.yaml")
    cv_cap = (prep.get("truncation") or {}).get("cv_max_tokens")
    jd_cap = (prep.get("truncation") or {}).get("jd_max_tokens")

    def truncation_block(tokens: np.ndarray, cap: Any) -> dict[str, Any]:
        if is_unset(cap):
            return {
                "cap": "TBD",
                "applied": False,
                "truncated_rows": 0,
                "truncation_rate": 0.0,
                "note": "Truncation was not applied because the token cap is still TBD.",
            }
        cap_n = int(cap)
        n_trunc = int((tokens > cap_n).sum())
        return {
            "cap": cap_n,
            "applied": True,
            "truncated_rows": n_trunc,
            "truncation_rate": n_trunc / len(tokens) if len(tokens) else 0.0,
        }

    return {
        "seniority_rule": {
            "cv": "junior: years < 2; middle: 2 <= years < 5; senior: years >= 5; unknown if missing",
            "jd": "no_exp/1y → junior; 2y/3y → middle; 5y → senior",
        },
        "djinni_cv": {
            "before_all": {
                "n": len(raw_cvs),
                "n_chars": _quantile_map(raw_cv_text.str.len().tolist()),
                "primary_keyword": _share_table(raw_cvs["Primary Keyword"]),
                "english_level": _share_table(raw_cvs["English Level"]),
                "seniority": _share_table(raw_cvs["Experience Years"].map(cv_seniority)),
            },
            "before_it_keyword": {
                "n": len(raw_cv_it),
                "english_level": _share_table(raw_cv_it["English Level"]),
                "seniority": _share_table(raw_cv_it["Experience Years"].map(cv_seniority)),
                "primary_keyword": _share_table(raw_cv_it["Primary Keyword"]),
            },
            "after": {
                "n": len(cvs),
                "n_chars": _quantile_map(cvs["n_chars"].tolist()),
                "n_tokens": _quantile_map(cv_tokens.tolist()),
                "primary_keyword": _share_table(cvs["primary_keyword"]),
                "english_level": _share_table(cvs["english_level"]),
                "seniority": _share_table(cvs["experience_years"].map(cv_seniority)),
            },
            "truncation": truncation_block(cv_tokens, cv_cap),
        },
        "djinni_jd": {
            "before_all": {
                "n": len(raw_jds),
                "n_chars": _quantile_map(raw_jd_text.str.len().tolist()),
                "primary_keyword": _share_table(raw_jds["Primary Keyword"]),
                "english_level": _share_table(raw_jds["English Level"]),
                "seniority": _share_table(raw_jds["Exp Years"].map(jd_seniority)),
            },
            "before_it_keyword": {
                "n": len(raw_jd_it),
                "english_level": _share_table(raw_jd_it["English Level"]),
                "seniority": _share_table(raw_jd_it["Exp Years"].map(jd_seniority)),
                "primary_keyword": _share_table(raw_jd_it["Primary Keyword"]),
            },
            "after": {
                "n": len(jds),
                "n_chars": _quantile_map(jds["n_chars"].tolist()),
                "n_tokens": _quantile_map(jd_tokens.tolist()),
                "primary_keyword": _share_table(jds["primary_keyword"]),
                "english_level": _share_table(pd.Series(jd_english_after.to_numpy())),
                "seniority": _share_table(jds["experience_years"].map(jd_seniority)),
            },
            "truncation": truncation_block(jd_tokens, jd_cap),
        },
        "tokenizer": tokenizer_name("gpt-6-luna"),
        "_cv_tokens": cv_tokens,
        "_jd_tokens": jd_tokens,
    }


def _scan_text(text: str) -> dict[str, Any]:
    """Official regex scan. Header-name heuristic is stored separately."""
    scan = scan_for_pii(text, use_spacy=False)
    first = next((line for line in str(text).splitlines() if line.strip()), "")
    scan["header_name"] = first.strip() if _header_name_candidate(first) else None
    return scan


def scan_processed_pii(project_root: Path | None = None) -> dict[str, Any]:
    root = _root(project_root)
    columns: dict[str, Any] = {}

    def scan_series(name: str, texts: Sequence[str], ids: Sequence[str]) -> dict[str, Any]:
        totals: Counter[str] = Counter()
        docs_with_hits = 0
        header_name_hits = 0
        examples: list[dict[str, Any]] = []
        for doc_id, text in zip(ids, texts):
            scan = _scan_text("" if text is None else str(text))
            totals.update(scan["counts"])
            if scan["header_name"]:
                header_name_hits += 1
            if scan["total"]:
                docs_with_hits += 1
                if len(examples) < 8:
                    examples.append(
                        {
                            "id": str(doc_id),
                            "counts": scan["counts"],
                            "findings": {k: v[:3] for k, v in scan["findings"].items() if v},
                        }
                    )
        return {
            "documents": len(texts),
            "documents_with_hits": docs_with_hits,
            "hit_total": int(sum(totals.values())),
            "counts": dict(totals),
            "header_name_heuristic_hits": header_name_hits,
            "examples": examples,
            "zero_hits": docs_with_hits == 0,
        }

    cvs = pd.read_parquet(root / "data" / "processed" / "djinni_cvs.parquet")
    jds = pd.read_parquet(root / "data" / "processed" / "djinni_jds.parquet")
    columns["djinni_cvs.cv_text"] = scan_series("cv", cvs["cv_text"].tolist(), cvs["id"].tolist())
    columns["djinni_jds.jd_text"] = scan_series("jd", jds["jd_text"].tolist(), jds["id"].tolist())
    if "cv_text_llm" in cvs.columns:
        columns["djinni_cvs.cv_text_llm"] = scan_series("cv_llm", cvs["cv_text_llm"].tolist(), cvs["id"].tolist())
    if "jd_text_llm" in jds.columns:
        columns["djinni_jds.jd_text_llm"] = scan_series("jd_llm", jds["jd_text_llm"].tolist(), jds["id"].tolist())

    skill_texts: list[str] = []
    skill_ids: list[str] = []
    for split in ("train", "dev", "test"):
        path = root / "data" / "processed" / f"skillspan_{split}.jsonl"
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                skill_texts.append(str(row["text"]))
                skill_ids.append(str(row["id"]))
    columns["skillspan.text"] = scan_series("skillspan", skill_texts, skill_ids)

    jobfit = pd.read_parquet(root / "data" / "processed" / "jobfit_pairs.parquet")
    cv_docs = jobfit.drop_duplicates("cv_id")
    job_docs = jobfit.drop_duplicates("job_id")
    columns["jobfit.cv_text"] = scan_series("jobfit_cv", cv_docs["cv_text"].tolist(), cv_docs["cv_id"].tolist())
    columns["jobfit.job_text"] = scan_series(
        "jobfit_job", job_docs["job_text"].tolist(), job_docs["job_id"].tolist()
    )
    zero = all(item["zero_hits"] for item in columns.values())
    return {"columns": columns, "zero_hits_required": True, "passed": zero}


def write_pii_audit_csv(project_root: Path | None = None, *, n: int = AUDIT_N, seed: int = SEED) -> Path:
    """Write a seeded 50-row sample for manual review of names, employers, and identifiers."""
    root = _root(project_root)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    def take(frame: pd.DataFrame, k: int) -> pd.DataFrame:
        if frame.empty or k <= 0:
            return frame.iloc[0:0]
        index = rng.choice(len(frame), size=min(k, len(frame)), replace=False)
        return frame.iloc[sorted(int(i) for i in index)]

    cvs = pd.read_parquet(root / "data" / "processed" / "djinni_cvs.parquet")
    jds = pd.read_parquet(root / "data" / "processed" / "djinni_jds.parquet")
    jobfit = pd.read_parquet(root / "data" / "processed" / "jobfit_pairs.parquet")
    skill_rows: list[dict[str, Any]] = []
    for split in ("train", "dev", "test"):
        with (root / "data" / "processed" / f"skillspan_{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    skill_rows.append(json.loads(line))
    skill = pd.DataFrame(skill_rows)

    allocations = [
        ("djinni_cv", take(cvs, 15), "id", "cv_text", "primary_keyword"),
        ("djinni_jd", take(jds, 15), "id", "jd_text", "primary_keyword"),
        ("jobfit_cv", take(jobfit.drop_duplicates("cv_id"), 8), "cv_id", "cv_text", None),
        ("jobfit_job", take(jobfit.drop_duplicates("job_id"), 7), "job_id", "job_text", None),
        ("skillspan", take(skill, 5), "id", "text", "source"),
    ]
    for dataset, frame, id_col, text_col, extra_col in allocations:
        for record in frame.to_dict(orient="records"):
            text = str(record[text_col])
            scan = _scan_text(text)
            rows.append(
                {
                    "dataset": dataset,
                    "id": record[id_col],
                    "extra": "" if extra_col is None else record.get(extra_col, ""),
                    "regex_hit_total": scan["total"],
                    "regex_counts": json.dumps(scan["counts"], ensure_ascii=False),
                    "text_excerpt": text[:500].replace("\r\n", " | ").replace("\n", " | ").replace("\r", " | "),
                    "review_names": "",
                    "review_employers": "",
                    "review_unusual_identifiers": "",
                    "review_notes": "",
                }
            )
    rows = rows[:n]
    path = root / "data" / "interim" / "pii_audit.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    previous: dict[tuple[str, str], dict[str, str]] = {}
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            for old in csv.DictReader(handle):
                previous[(str(old.get("dataset") or ""), str(old.get("id") or ""))] = old
    review_fields = ("review_names", "review_employers", "review_unusual_identifiers", "review_notes")
    for row in rows:
        old = previous.get((str(row["dataset"]), str(row["id"])))
        if old is None:
            continue
        if str(old.get("text_excerpt") or "") != str(row["text_excerpt"]):
            continue
        for field in review_fields:
            row[field] = str(old.get(field) or "")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["dataset"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def _shingles(text: str, size: int = 3) -> set[str]:
    tokens = lexical_form(text, aliases={}).split()
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


_MINHASH_CONST = np.uint64(0x9E3779B97F4A7C15)


def _minhash(shingles: set[str], permutations: int, seed: int) -> np.ndarray:
    if not shingles:
        return np.full(permutations, np.iinfo(np.uint64).max, dtype=np.uint64)
    bases = np.empty(len(shingles), dtype=np.uint64)
    for index, shingle in enumerate(shingles):
        digest = hashlib.blake2b(f"{seed}:{shingle}".encode(), digest_size=8).digest()
        bases[index] = int.from_bytes(digest, "little")
    perm_ids = np.arange(1, permutations + 1, dtype=np.uint64)
    mixed = bases[:, None] ^ (perm_ids[None, :] * _MINHASH_CONST)
    return mixed.min(axis=0)


def near_duplicate_report(
    ids: Sequence[str],
    texts: Sequence[str],
    *,
    threshold: float,
    seed: int = SEED,
) -> dict[str, Any]:
    n = len(ids)
    shingle_sets = [_shingles(text) for text in texts]
    exact_groups: dict[str, list[int]] = defaultdict(list)
    for index, shingles in enumerate(shingle_sets):
        digest = hashlib.sha256("||".join(sorted(shingles)).encode()).hexdigest()
        exact_groups[digest].append(index)
    exact_clusters = [members for members in exact_groups.values() if len(members) > 1]

    signatures = [_minhash(shingles, NEAR_DUP_PERMUTATIONS, seed) for shingles in shingle_sets]
    rows_per_band = NEAR_DUP_PERMUTATIONS // NEAR_DUP_BANDS
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for index, signature in enumerate(signatures):
        for band in range(NEAR_DUP_BANDS):
            start = band * rows_per_band
            key = (band, tuple(int(v) for v in signature[start : start + rows_per_band]))
            buckets[key].append(index)

    candidates: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        uniq = sorted(set(members))
        for i, left in enumerate(uniq):
            for right in uniq[i + 1 :]:
                candidates.add((left, right))

    verified: list[tuple[int, int, float]] = []
    for left, right in candidates:
        a = shingle_sets[left]
        b = shingle_sets[right]
        if not a and not b:
            score = 1.0
        elif not a or not b:
            score = 0.0
        else:
            score = len(a & b) / len(a | b)
        if score >= threshold:
            verified.append((left, right, score))

    parent = list(range(n))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        root_l, root_r = find(left), find(right)
        if root_l != root_r:
            parent[root_r] = root_l

    for left, right, _ in verified:
        union(left, right)
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(n):
        groups[find(index)].append(index)
    near_clusters = [members for members in groups.values() if len(members) > 1]
    extra_rows = sum(len(cluster) - 1 for cluster in near_clusters)
    examples = []
    for cluster in sorted(near_clusters, key=len, reverse=True)[:15]:
        examples.append(
            {
                "size": len(cluster),
                "member_ids": [str(ids[i]) for i in cluster[:8]],
            }
        )
    return {
        "n_documents": n,
        "threshold": threshold,
        "method": "minhash_lsh_then_exact_jaccard",
        "exact_duplicate_clusters": len(exact_clusters),
        "exact_duplicate_extra_rows": int(sum(len(c) - 1 for c in exact_clusters)),
        "candidate_pairs": len(candidates),
        "verified_near_dup_pairs": len(verified),
        "near_dup_clusters": len(near_clusters),
        "near_dup_extra_rows": int(extra_rows),
        "examples": examples,
        "note": "Rows were not dropped. Step 0.4 group split must keep near-duplicate CVs or JDs together.",
    }


def collect_leakage(project_root: Path | None = None) -> dict[str, Any]:
    root = _root(project_root)
    prep = load_yaml(root / "configs" / "prep.yaml")
    threshold = float((prep.get("near_dup") or {}).get("threshold", 0.90))
    cvs = pd.read_parquet(root / "data" / "processed" / "djinni_cvs.parquet")
    jds = pd.read_parquet(root / "data" / "processed" / "djinni_jds.parquet")
    cv_near = near_duplicate_report(
        cvs["id"].astype(str).tolist(),
        cvs["cv_text"].fillna("").astype(str).tolist(),
        threshold=threshold,
    )
    jd_near = near_duplicate_report(
        jds["id"].astype(str).tolist(),
        jds["jd_text"].fillna("").astype(str).tolist(),
        threshold=threshold,
    )

    lexicon = _read_json(root / "data" / "processed" / "skillspan_lexicon.json")
    train_keys: set[str] = set()
    heldout_keys: set[str] = set()
    for split, bucket in (("train", train_keys), ("dev", heldout_keys), ("test", heldout_keys)):
        with (root / "data" / "processed" / f"skillspan_{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                for span in row.get("spans", []):
                    key = lexical_form(str(span["text"]), aliases={})
                    if key:
                        bucket.add(key)
    lexicon_keys = set(lexicon)
    leaked = sorted(lexicon_keys - train_keys)
    heldout_only = sorted((heldout_keys - train_keys) & lexicon_keys)

    jobfit = pd.read_parquet(root / "data" / "processed" / "jobfit_pairs.parquet")
    djinni_ids = set(cvs["id"].astype(str)) | set(jds["id"].astype(str)) | set(cvs["source_id"].astype(str)) | set(
        jds["source_id"].astype(str)
    )
    jobfit_ids = set(jobfit["cv_id"].astype(str)) | set(jobfit["job_id"].astype(str)) | set(jobfit["pair_id"].astype(str))
    mixed_pair_files = [
        str(path.relative_to(root))
        for path in (root / "data" / "processed").glob("*pair*")
        if "jobfit" not in path.name
    ]
    return {
        "djinni_cv_near_dup": cv_near,
        "djinni_jd_near_dup": jd_near,
        "skillspan_lexicon": {
            "lexicon_entries": len(lexicon_keys),
            "train_span_keys": len(train_keys),
            "lexicon_keys_not_in_train": leaked,
            "heldout_only_keys_in_lexicon": heldout_only,
            "passed": not leaked and not heldout_only,
        },
        "jobfit_djinni_separation": {
            "id_overlap": sorted(djinni_ids & jobfit_ids),
            "mixed_processed_pair_files": mixed_pair_files,
            "passed": not (djinni_ids & jobfit_ids) and not mixed_pair_files,
            "note": "JobFit and Djinni stay separate. Pair construction was not started.",
        },
    }


def _price_or_tbd(pricing: Mapping[str, Any], model: str, key: str) -> Any:
    block = pricing.get(model) or {}
    value = block.get(key)
    return "TBD" if is_unset(value) else value


def token_budget_preview(
    project_root: Path | None = None,
    distributions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    root = _root(project_root)
    cvs = pd.read_parquet(root / "data" / "processed" / "djinni_cvs.parquet")
    jds = pd.read_parquet(root / "data" / "processed" / "djinni_jds.parquet")
    dist = distributions or collect_distributions(root)
    cv_tokens = np.asarray(dist["_cv_tokens"], dtype=int)
    jd_tokens = np.asarray(dist["_jd_tokens"], dtype=int)
    pricing = load_yaml(root / "configs" / "pricing.yaml")
    budget = load_yaml(root / "configs" / "budget.yaml")
    models = load_yaml(root / "configs" / "models.yaml")
    gen_model = str(models["generation"]["model"])

    prefix_tokens = count_tokens(BASELINE_PROMPT_PREFIX + BASELINE_PROMPT_MID, model=gen_model)
    # Unpaired preview: pair construction has not started, so CV and JD lengths are combined by quantile.
    baseline_median = int(prefix_tokens + np.quantile(cv_tokens, 0.5) + np.quantile(jd_tokens, 0.5))
    baseline_p95 = int(prefix_tokens + np.quantile(cv_tokens, 0.95) + np.quantile(jd_tokens, 0.95))

    cv_field_tokens = _count_tokens_many(
        [
            f"primary_keyword: {row.primary_keyword}\nexperience_years: {row.experience_years}\nenglish_level: {row.english_level}"
            for row in cvs.itertuples(index=False)
        ]
    )
    jd_field_tokens = _count_tokens_many(
        [
            f"primary_keyword: {row.primary_keyword}\nexperience_years: {row.experience_years}"
            for row in jds.itertuples(index=False)
        ]
    )
    treatment_prefix = count_tokens(
        TREATMENT_PROMPT_PREFIX + TREATMENT_PROMPT_MID + TREATMENT_PROMPT_GAP,
        model=gen_model,
    )
    treatment_known_median = int(
        treatment_prefix + np.quantile(cv_field_tokens, 0.5) + np.quantile(jd_field_tokens, 0.5)
    )

    input_price = _price_or_tbd(pricing, gen_model, "input_per_1m")
    output_price = _price_or_tbd(pricing, gen_model, "output_per_1m")
    n_pairs = load_yaml(root / "configs" / "data.yaml")["pairs"]["total"]
    planned_pairs = "TBD" if is_unset(n_pairs) else int(n_pairs)

    def usd_for_input(tokens: int) -> Any:
        if input_price == "TBD" or planned_pairs == "TBD":
            return "TBD"
        return round((tokens * int(planned_pairs) / 1_000_000) * float(input_price), 6)

    return {
        "tokenizer": tokenizer_name(gen_model),
        "generation_model": gen_model,
        "pricing_source": "configs/pricing.yaml",
        "input_per_1m": input_price,
        "output_per_1m": output_price,
        "max_tokens": models["generation"].get("max_tokens", "TBD"),
        "budget_caps": {
            "per_run_cap": budget.get("per_run_cap", "TBD"),
            "phase_caps": budget.get("phase_caps", "TBD"),
        },
        "per_cv_tokens": _quantile_map(cv_tokens.tolist()),
        "per_jd_tokens": _quantile_map(jd_tokens.tolist()),
        "pair_construction": "not_started",
        "pair_preview_note": (
            "Pair construction has not started. Per-pair figures add CV and JD "
            "quantiles; they are not measurements on constructed pairs."
        ),
        "baseline_prompt": {
            "rule": "instruction stub + processed CV text + processed JD text",
            "instruction_tokens": prefix_tokens,
            "median_input_tokens": baseline_median,
            "p95_input_tokens": baseline_p95,
            "planned_pairs": planned_pairs,
            "median_input_usd_for_planned_pairs": usd_for_input(baseline_median),
            "output_usd": "TBD",
        },
        "treatment_prompt": {
            "rule": (
                "instruction stub + currently available structured fields only. "
                "Extracted skills and the gap matrix do not exist yet."
            ),
            "known_fields_median_input_tokens": treatment_known_median,
            "extracted_fields": "TBD",
            "gap_matrix": "TBD",
            "total_input_tokens": "TBD",
            "input_usd": "TBD",
            "output_usd": "TBD",
        },
        "note": "These figures are a budget preview. configs/budget.yaml caps remain TBD until approved.",
    }


def _hash_outputs(root: Path, relatives: Sequence[str]) -> dict[str, str | None]:
    return {
        relative: file_sha256(root / relative) if (root / relative).is_file() else None
        for relative in relatives
    }


def _stable_output_hashes(root: Path, relatives: Sequence[str]) -> dict[str, str | None]:
    """Hash outputs, ignoring manifest git metadata that is not preprocessing content."""
    hashes: dict[str, str | None] = {}
    for relative in relatives:
        path = root / relative
        if not path.is_file():
            hashes[relative] = None
            continue
        if path.name.endswith(".manifest.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload.pop("git_commit", None)
            hashes[relative] = hashlib.sha256(
                json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
        else:
            hashes[relative] = file_sha256(path)
    return hashes


def _prep_code_hash(root: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted((root / "src" / "qgen" / "data").rglob("*.py"))
    paths += sorted((root / "configs").glob("*.yaml"))
    paths += [root / script for script, _ in PREP_SCRIPTS]
    for path in paths:
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def run_reproducibility(project_root: Path | None = None) -> dict[str, Any]:
    root = _root(project_root)
    results = []
    all_match = True
    progress_path = root / "data" / "interim" / "qa_checkpoints" / "reproducibility_progress.json"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.is_file() else {}
    for script, outputs in PREP_SCRIPTS:
        print(f"QA: reproducibility {script}", flush=True)
        saved = progress.get(script)
        current = _stable_output_hashes(root, outputs)
        code_hash = _prep_code_hash(root)
        if saved and saved.get("passed") and saved.get("run2") == current and saved.get("code_hash") == code_hash:
            results.append(saved)
            print(f"QA: reuse reproducibility {script}", flush=True)
            continue
        run_hashes = []
        for _ in range(2):
            completed = subprocess.run(
                [sys.executable, str(root / script)],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                all_match = False
                results.append(
                    {
                        "script": script,
                        "passed": False,
                        "error": completed.stderr[-2000:] or completed.stdout[-2000:],
                    }
                )
                break
            run_hashes.append(_stable_output_hashes(root, outputs))
        else:
            matched = run_hashes[0] == run_hashes[1]
            all_match = all_match and matched
            results.append(
                {
                    "script": script,
                    "passed": matched,
                    "run1": run_hashes[0],
                    "run2": run_hashes[1],
                    "code_hash": code_hash,
                }
            )
            progress[script] = results[-1]
            progress_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    return {"passed": all_match, "scripts": results}


def freeze_processed_outputs(project_root: Path | None = None, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    root = _root(project_root)
    files = [root / relative for relative in PROCESSED_FREEZE_FILES]
    return write_freeze(root, files=files, extra=dict(extra or {}))


def _step_b_complete(root: Path) -> bool:
    """True when approved Step B outputs exist on both Djinni tables."""
    from qgen.data.step_b import step_b_approved

    if not step_b_approved(root):
        return False
    cv_path = root / "data" / "processed" / "djinni_cvs.parquet"
    jd_path = root / "data" / "processed" / "djinni_jds.parquet"
    report_path = root / "data" / "processed" / "step_b_report.json"
    if not (cv_path.is_file() and jd_path.is_file() and report_path.is_file()):
        return False
    cvs = pd.read_parquet(cv_path)
    jds = pd.read_parquet(jd_path)
    return "cv_text_llm" in cvs.columns and "jd_text_llm" in jds.columns


def _audit_complete(path: Path) -> bool:
    """True when every audit row has a completed review."""
    if not path.is_file():
        return False
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return False
    fields = ("review_names", "review_employers", "review_unusual_identifiers")
    return all(all(str(row.get(field) or "").strip() for field in fields) for row in rows)


def _checkpoint(root: Path, name: str, compute):
    """Reuse a finished QA stage when the processed inputs have not changed."""
    folder = root / "data" / "interim" / "qa_checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    fingerprint = {
        relative: file_sha256(root / relative) if (root / relative).is_file() else None
        for relative in PROCESSED_FREEZE_FILES
        if relative != "data/processed/PREPROCESSING_FREEZE.json"
    }
    fingerprint["configs/prep.yaml"] = file_sha256(root / "configs" / "prep.yaml")
    fingerprint["prep_code"] = _prep_code_hash(root)
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("fingerprint") == fingerprint:
            print(f"QA: reuse checkpoint {name}", flush=True)
            return saved["payload"]
    payload = compute()
    stored = {
        key: (value.tolist() if isinstance(value, np.ndarray) else value)
        for key, value in payload.items()
    } if isinstance(payload, dict) else payload
    path.write_text(
        json.dumps({"fingerprint": fingerprint, "payload": stored}, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return payload


def run_qa(
    project_root: Path | None = None,
    *,
    rerun_prep: bool = True,
    write_freeze_file: bool | None = None,
) -> dict[str, Any]:
    root = _root(project_root)
    print("QA: funnel", flush=True)
    funnel = collect_funnel(root)
    print("QA: distributions and token counts", flush=True)
    distributions = _checkpoint(root, "distributions", lambda: collect_distributions(root))
    print("QA: PII scan", flush=True)
    pii = _checkpoint(root, "pii", lambda: scan_processed_pii(root))
    audit_path = write_pii_audit_csv(root)
    print("QA: leakage and near-duplicates", flush=True)
    leakage = _checkpoint(root, "leakage", lambda: collect_leakage(root))
    print("QA: token budget preview", flush=True)
    tokens = _checkpoint(root, "tokens", lambda: token_budget_preview(root, distributions))
    print("QA: reproducibility" if rerun_prep else "QA: reproducibility skipped", flush=True)
    if rerun_prep:
        repro = _checkpoint(root, "reproducibility", lambda: run_reproducibility(root))
    else:
        repro = {"passed": None, "skipped": True}

    public_distributions = {
        key: value for key, value in distributions.items() if not str(key).startswith("_")
    }
    checks = {
        "pii_zero_hits": bool(pii["passed"]),
        "skillspan_lexicon_train_only": bool(leakage["skillspan_lexicon"]["passed"]),
        "jobfit_djinni_separate": bool(leakage["jobfit_djinni_separation"]["passed"]),
        "reproducibility": bool(repro.get("passed")) if rerun_prep else False,
        "cv_jd_step_b_complete": _step_b_complete(root),
        "manual_pii_audit_complete": _audit_complete(audit_path),
        "pair_construction_started": (root / "data" / "splits" / "pairs.parquet").is_file(),
    }
    gate_passed = all(
        [
            checks["pii_zero_hits"],
            checks["skillspan_lexicon_train_only"],
            checks["jobfit_djinni_separate"],
            checks["reproducibility"],
            checks["cv_jd_step_b_complete"],
            checks["manual_pii_audit_complete"],
        ]
    )
    report = {
        "funnel": funnel,
        "distributions": public_distributions,
        "pii": pii,
        "pii_audit_csv": str(audit_path.relative_to(root)),
        "leakage": leakage,
        "token_budget_preview": tokens,
        "reproducibility": repro,
        "checks": checks,
        "preprocessing_gate_passed": gate_passed,
        "pair_construction": "frozen" if checks["pair_construction_started"] else "not_started",
    }
    interim = root / "data" / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    (interim / "preprocessing_qa.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    should_freeze = gate_passed if write_freeze_file is None else write_freeze_file
    if should_freeze:
        freeze = freeze_processed_outputs(
            root,
            extra={
                "preprocessing_gate_passed": gate_passed,
                "checks": checks,
                "note": "Later scripts must verify these hashes and fail on mismatch.",
            },
        )
        report["freeze"] = freeze
    else:
        report["freeze"] = {"written": False, "reason": "preprocessing gate has not passed"}
    return report

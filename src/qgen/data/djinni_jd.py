"""Inspect and later preprocess Djinni English job descriptions.

Serves: RO1, RO3 | Phase 0 preprocessing.

Step A is inspect-only: it reads the raw JD table, measures structure and
quality, and writes a report. A *heading* is a short line that names a JD
section such as requirements or benefits. A *repost* is a later vacancy from
the same company with the same title; the description text may have changed.
Filtering and section splitting wait for user approval of the proposed rules.
"""

from __future__ import annotations

import json
from functools import lru_cache
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.config import find_project_root, load_yaml
from qgen.data.anonymise import anonymise_text
from qgen.data.loaders import load_djinni_jds
from qgen.data.prep.dedupe import _tfidf_matrix
from qgen.data.prep.lang import detect_language
from qgen.data.prep.pii import scrub_pii
from qgen.data.prep.tokens import tokenizer_name
from qgen.llm.tokens import encoding_for_model

QUANTILES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)
EXAMPLE_N = 15
LANG_SAMPLE_N = 2000
NEAR_DUP_SAMPLE_N = 400
TOKEN_MODEL = "gpt-6-luna"
NON_IT_KEYWORDS = (
    "Artist",
    "Design",
    "HR",
    "Lead Generation",
    "Marketing",
    "Other",
    "Recruiter",
    "Sales",
    "SEO",
    "Support",
)

HTML_RE = re.compile(r"<[^>]+>")
MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+\S")
MD_BOLD_RE = re.compile(r"\*\*[^*]+\*\*|__[^_]+__")
STAR_HEADING_RE = re.compile(r"(?m)^\s*\*[^*\n]{2,80}\*\s*$")
BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•‣▪]|\d+[.)])\s+\S")
CYRILLIC_RE = re.compile(r"[А-Яа-яІіЇїЄєҐґ]")
ENTITY_RE = re.compile(r"&(?:nbsp|amp|lt|gt|quot|#\d+);", re.IGNORECASE)
YEARS_RE = re.compile(
    r"\b(?:\d+\s*\+?\s*(?:years?|yrs?)|(?:years?|yrs?)\s+of\s+experience)\b",
    re.IGNORECASE,
)
SENIORITY_RE = re.compile(
    r"\b(?:intern(?:ship)?|junior|jr\.?|middle|mid[- ]level|senior|sr\.?|"
    r"lead|principal|staff|head of)\b",
    re.IGNORECASE,
)

# Candidate heading lexicon used only to measure how JDs are written.
HEADING_LEXICON: dict[str, tuple[str, ...]] = {
    "requirements": (
        "requirements",
        "requirement",
        "required skills",
        "must have",
        "must-have",
        "what we expect",
        "who we are looking for",
        "we're looking for",
        "you have",
        "your profile",
        "qualifications",
        "tech stack",
        "technical requirements",
        "hard skills",
        "кого шукаємо",
        "вимоги",
        "требования",
        "какого профессионала ищем",
    ),
    "responsibilities": (
        "responsibilities",
        "responsibility",
        "what you will do",
        "what you'll do",
        "your role",
        "the role",
        "duties",
        "tasks",
        "job responsibilities",
        "на какие задачи",
        "обов'язки",
        "обязанности",
    ),
    "nice_to_have": (
        "nice to have",
        "nice-to-have",
        "will be a plus",
        "bonus",
        "preferred",
        "optional",
        "будет плюсом",
        "буде плюсом",
    ),
    "benefits": (
        "benefits",
        "we offer",
        "what we offer",
        "our offer",
        "compensation",
        "perks",
        "why join",
        "условия",
        "ми пропонуємо",
        "мы предлагаем",
        "что мы предлагаем",
    ),
    "company_blurb": (
        "about us",
        "about the company",
        "about company",
        "about the project",
        "about project",
        "who we are",
        "company overview",
        "our company",
        "про компанію",
        "о компании",
        "о компании",
    ),
}


def interim_dir(project_root: Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else find_project_root()
    path = root / "data" / "interim"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_prep_config(project_root: Path | None = None) -> dict[str, Any]:
    root = Path(project_root) if project_root is not None else find_project_root()
    return load_yaml(root / "configs" / "prep.yaml")


def _as_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if pd.isna(value):
        return ""
    return str(value)


def _is_blank(value: Any) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    if pd.isna(value):
        return True
    return str(value).strip() == ""


def _quantile_map(values: np.ndarray) -> dict[str, float]:
    labels: list[str] = []
    for q in QUANTILES:
        if q == 0.0:
            labels.append("min")
        elif q == 1.0:
            labels.append("max")
        elif q == 0.50:
            labels.append("median")
        else:
            labels.append(f"p{round(q * 100):02d}")
    if values.size == 0:
        return {label: float("nan") for label in labels}
    computed = np.quantile(values.astype(float), QUANTILES)
    return {label: float(value) for label, value in zip(labels, computed, strict=True)}


def _value_counts(series: pd.Series) -> list[dict[str, Any]]:
    counts = series.fillna("(missing)").astype(str).replace({"": "(empty)", "nan": "(missing)"})
    table = counts.value_counts(dropna=False)
    return [{"value": str(index), "count": int(count)} for index, count in table.items()]


def _null_table(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = len(frame)
    for column in frame.columns:
        series = frame[column]
        nulls = int(series.isna().sum())
        if series.dtype == object or str(series.dtype) == "string":
            blanks = int(series.map(_is_blank).sum())
        else:
            blanks = nulls
        rows.append(
            {
                "column": str(column),
                "nulls": nulls,
                "null_or_empty": blanks,
                "null_or_empty_rate": (blanks / n) if n else 0.0,
            }
        )
    return rows


def _count_tokens_many(texts: list[str], *, model: str = TOKEN_MODEL) -> np.ndarray:
    encoding, _ = encoding_for_model(model)
    if encoding is None:
        from qgen.data.prep.tokens import count_tokens

        return np.array([count_tokens(text, model=model) for text in texts], dtype=int)
    if hasattr(encoding, "encode_ordinary_batch"):
        encoded = encoding.encode_ordinary_batch(texts)
        return np.array([len(item) for item in encoded], dtype=int)
    return np.array([len(encoding.encode(text)) for text in texts], dtype=int)


def _normalise_heading_line(line: str) -> str:
    value = line.strip().lower()
    value = value.replace("’", "'")
    value = re.sub(r"^[#*\-•>\s]+", "", value)
    value = re.sub(r"[*#:.\-–—]+$", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _classify_heading(line: str) -> str | None:
    return _classify_heading_cached(line)


@lru_cache(maxsize=200_000)
def _classify_heading_cached(line: str) -> str | None:
    raw = line.strip()
    if not raw or len(raw) > 80:
        return None
    key = _normalise_heading_line(raw)
    if not key:
        return None
    for section, phrases in HEADING_LEXICON.items():
        for phrase in phrases:
            if key == phrase or key.startswith(phrase + " ") or key.endswith(" " + phrase):
                return section
    # Djinni often wraps a heading as *Requirements* with no other words.
    if STAR_HEADING_RE.match(raw) and len(key.split()) <= 6:
        for section, phrases in HEADING_LEXICON.items():
            if any(phrase in key for phrase in phrases):
                return section
    return None


def _heading_scan(texts: pd.Series) -> dict[str, Any]:
    section_jd_counts: Counter[str] = Counter()
    heading_forms: Counter[str] = Counter()
    no_heading = 0
    bullets_only = 0
    any_bullet = 0
    for text in texts:
        found: set[str] = set()
        has_bullet = bool(BULLET_RE.search(text))
        if has_bullet:
            any_bullet += 1
        for line in text.splitlines():
            section = _classify_heading(line)
            if section is None:
                continue
            found.add(section)
            heading_forms[line.strip()[:80]] += 1
        if found:
            for section in found:
                section_jd_counts[section] += 1
        else:
            no_heading += 1
            if has_bullet:
                bullets_only += 1
    n = len(texts)
    return {
        "jd_with_section": {
            section: {
                "count": int(section_jd_counts[section]),
                "share": (section_jd_counts[section] / n) if n else 0.0,
            }
            for section in HEADING_LEXICON
        },
        "jd_with_no_detected_heading": no_heading,
        "jd_with_no_heading_but_bullets": bullets_only,
        "jd_with_any_bullet": any_bullet,
        "top_heading_lines": [
            {"line": line, "count": int(count)} for line, count in heading_forms.most_common(40)
        ],
    }


def _anonymise_jd_text(text: str, company: str) -> str:
    scrubbed, _ = scrub_pii(text)
    return anonymise_text(scrubbed, extra_literals=[company] if company else None)


def _example(record: dict[str, Any], *, n_chars: int, n_tokens: int, tag: str) -> dict[str, Any]:
    company = _as_text(record.get("Company Name"))
    description = _anonymise_jd_text(_as_text(record.get("Long Description")), company)
    position = _anonymise_jd_text(_as_text(record.get("Position")), company)
    headings = []
    for line in _as_text(record.get("Long Description")).splitlines():
        section = _classify_heading(line)
        if section:
            headings.append({"section": section, "line": line.strip()[:80]})
    return {
        "tag": tag,
        "id_prefix": _as_text(record.get("id"))[:8],
        "primary_keyword": _as_text(record.get("Primary Keyword")) or None,
        "exp_years": _as_text(record.get("Exp Years")) or None,
        "english_level": _as_text(record.get("English Level")) or None,
        "published": _as_text(record.get("Published")) or None,
        "n_chars": int(n_chars),
        "n_tokens": int(n_tokens),
        "position": position,
        "company": "[COMPANY]",
        "headings": headings[:12],
        "long_description": description,
    }


def _pick_examples(
    frame: pd.DataFrame,
    n_chars: np.ndarray,
    n_tokens: np.ndarray,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    desc = frame["Long Description"].map(_as_text)
    tags: list[tuple[str, np.ndarray]] = []

    star = np.flatnonzero(desc.map(lambda text: bool(STAR_HEADING_RE.search(text))).to_numpy())
    html = np.flatnonzero(desc.map(lambda text: bool(HTML_RE.search(text))).to_numpy())
    cyr = np.flatnonzero(desc.map(lambda text: bool(CYRILLIC_RE.search(text))).to_numpy())
    non_it = np.flatnonzero(frame["Primary Keyword"].isin(NON_IT_KEYWORDS).to_numpy())
    long_cut = float(np.quantile(n_chars.astype(float), 0.99)) if len(n_chars) else 0.0
    long_idx = np.flatnonzero(n_chars >= long_cut)
    no_heading = []
    bullets_only = []
    for index, text in enumerate(desc.tolist()):
        headings = any(_classify_heading(line) for line in text.splitlines())
        if not headings:
            no_heading.append(index)
            if BULLET_RE.search(text):
                bullets_only.append(index)
    tags.extend(
        [
            ("star_heading", star),
            ("html", html),
            ("cyrillic", cyr),
            ("non_it", non_it),
            ("long", long_idx),
            ("no_heading", np.array(no_heading, dtype=int)),
            ("bullets_only", np.array(bullets_only, dtype=int)),
        ]
    )
    chosen: list[int] = []
    examples: list[dict[str, Any]] = []
    for tag, pool in tags:
        if len(examples) >= EXAMPLE_N or len(pool) == 0:
            continue
        pick = int(rng.choice(pool))
        if pick in chosen:
            continue
        chosen.append(pick)
        examples.append(
            _example(frame.iloc[pick].to_dict(), n_chars=int(n_chars[pick]), n_tokens=int(n_tokens[pick]), tag=tag)
        )
    remaining = [i for i in range(len(frame)) if i not in chosen]
    need = EXAMPLE_N - len(examples)
    if need > 0 and remaining:
        extra = rng.choice(np.array(remaining), size=min(need, len(remaining)), replace=False)
        for pick in extra:
            index = int(pick)
            examples.append(
                _example(
                    frame.iloc[index].to_dict(),
                    n_chars=int(n_chars[index]),
                    n_tokens=int(n_tokens[index]),
                    tag="random",
                )
            )
    return examples[:EXAMPLE_N]


def inspect_djinni_jds(
    frame: pd.DataFrame | None = None,
    *,
    project_root: Path | None = None,
    seed: int = 42,
    lang_sample_n: int = LANG_SAMPLE_N,
) -> dict[str, Any]:
    """Measure raw Djinni JD quality and structure. Does not filter or write processed tables."""
    root = Path(project_root) if project_root is not None else find_project_root()
    raw = load_djinni_jds(root) if frame is None else frame.copy()
    prep = load_prep_config(root)
    seed = int(prep.get("seed", seed))

    desc = raw["Long Description"].map(_as_text)
    position = raw["Position"].map(_as_text)
    combined = [
        f"{pos.strip()}\n\n{body.strip()}".strip() for pos, body in zip(position, desc, strict=True)
    ]
    n_chars = desc.str.len().to_numpy()
    n_pos_chars = position.str.len().to_numpy()
    n_tokens = _count_tokens_many(desc.tolist(), model=TOKEN_MODEL)
    n_combined_tokens = _count_tokens_many(combined, model=TOKEN_MODEL)

    extra_desc = int(desc.str.strip().duplicated().sum())
    extra_pos_company = int(raw.duplicated(["Company Name", "Position"]).sum())
    extra_pos_company_desc = int(raw.duplicated(["Company Name", "Position", "Long Description"]).sum())
    extra_pos_company_kw = int(raw.duplicated(["Company Name", "Position", "Primary Keyword"]).sum())

    html_n = int(desc.map(lambda text: bool(HTML_RE.search(text))).sum())
    md_heading_n = int(desc.map(lambda text: bool(MD_HEADING_RE.search(text))).sum())
    md_bold_n = int(desc.map(lambda text: bool(MD_BOLD_RE.search(text))).sum())
    star_n = int(desc.map(lambda text: bool(STAR_HEADING_RE.search(text))).sum())
    bullet_n = int(desc.map(lambda text: bool(BULLET_RE.search(text))).sum())
    entity_n = int(desc.map(lambda text: bool(ENTITY_RE.search(text))).sum())
    cyr_n = int(desc.map(lambda text: bool(CYRILLIC_RE.search(text))).sum())
    years_n = int(desc.map(lambda text: bool(YEARS_RE.search(text))).sum())
    seniority_n = int(
        (position + "\n" + desc).map(lambda text: bool(SENIORITY_RE.search(text))).sum()
    )

    heading_report = _heading_scan(desc)

    lang_n = min(int(lang_sample_n), len(raw))
    lang_sample = raw.sample(n=lang_n, random_state=seed) if lang_n else raw.iloc[0:0]
    detected: dict[str, int] = {}
    below_min_conf = 0
    min_conf = float((prep.get("language") or {}).get("min_confidence", 0.70))
    expected = str((prep.get("language") or {}).get("expected", "en"))
    for text in lang_sample["Long Description"].map(_as_text):
        lang, confidence = detect_language(text, seed=seed)
        detected[lang] = detected.get(lang, 0) + 1
        if lang != expected or confidence < min_conf:
            below_min_conf += 1

    near_n = min(NEAR_DUP_SAMPLE_N, len(raw))
    near_sample = raw.sample(n=near_n, random_state=seed) if near_n else raw.iloc[0:0]
    max_sim = None
    p99_sim = None
    if near_n >= 2:
        matrix = _tfidf_matrix(near_sample["Long Description"].map(_as_text).tolist())
        similarity = matrix @ matrix.T
        np.fill_diagonal(similarity, 0.0)
        off = similarity[np.triu_indices(near_n, k=1)]
        max_sim = float(off.max()) if off.size else 0.0
        p99_sim = float(np.quantile(off, 0.99)) if off.size else 0.0

    token_cuts = {}
    for cutoff in (512, 768, 1024, 1536, 2048, 3072):
        token_cuts[str(cutoff)] = {
            "rows_above": int((n_combined_tokens > cutoff).sum()),
            "share_above": float((n_combined_tokens > cutoff).mean()) if len(n_combined_tokens) else 0.0,
        }

    non_it_n = int(raw["Primary Keyword"].isin(NON_IT_KEYWORDS).sum())
    report = {
        "source": "data/raw/djinni_jd",
        "seed": seed,
        "n_rows": len(raw),
        "n_columns": raw.shape[1],
        "columns": [str(column) for column in raw.columns],
        "schema": {str(column): str(dtype) for column, dtype in raw.dtypes.items()},
        "unique_ids": int(raw["id"].nunique()) if "id" in raw.columns else None,
        "nulls": _null_table(raw),
        "position_char_quantiles": _quantile_map(n_pos_chars),
        "jd_char_quantiles": _quantile_map(n_chars),
        "jd_token_quantiles": _quantile_map(n_tokens.astype(float)),
        "combined_token_quantiles": _quantile_map(n_combined_tokens.astype(float)),
        "jd_char_mean": float(n_chars.mean()) if len(n_chars) else None,
        "combined_token_mean": float(n_combined_tokens.mean()) if len(n_combined_tokens) else None,
        "rows_above_combined_token_cutoff": token_cuts,
        "primary_keyword": _value_counts(raw["Primary Keyword"]) if "Primary Keyword" in raw.columns else [],
        "exp_years": _value_counts(raw["Exp Years"]) if "Exp Years" in raw.columns else [],
        "english_level": _value_counts(raw["English Level"]) if "English Level" in raw.columns else [],
        "jd_lang": _value_counts(raw["Long Description_lang"]) if "Long Description_lang" in raw.columns else [],
        "duplicates_and_reposts": {
            "exact_duplicate_descriptions_extra": extra_desc,
            "exact_duplicate_description_rate": (extra_desc / len(raw)) if len(raw) else 0.0,
            "same_company_and_position_extra": extra_pos_company,
            "same_company_position_and_description_extra": extra_pos_company_desc,
            "same_company_position_and_keyword_extra": extra_pos_company_kw,
            "near_dup_sample": {
                "n": near_n,
                "seed": seed,
                "max_cosine": max_sim,
                "p99_cosine": p99_sim,
            },
        },
        "markup": {
            "html_tags": html_n,
            "markdown_hash_headings": md_heading_n,
            "markdown_bold": md_bold_n,
            "star_wrapped_heading_lines": star_n,
            "bullet_lines": bullet_n,
            "html_entities": entity_n,
        },
        "sections": heading_report,
        "experience_wording": {
            "description_mentions_years": years_n,
            "title_or_description_mentions_seniority": seniority_n,
            "platform_exp_years": _value_counts(raw["Exp Years"]) if "Exp Years" in raw.columns else [],
        },
        "leftovers": {
            "non_it_keyword_rows": non_it_n,
            "cyrillic_in_description": cyr_n,
            "detected_language_sample": {
                "n": lang_n,
                "seed": seed,
                "counts": dict(sorted(detected.items(), key=lambda item: (-item[1], item[0]))),
                "not_expected_or_low_confidence": below_min_conf,
                "expected": expected,
                "min_confidence": min_conf,
            },
        },
        "examples": _pick_examples(raw, n_chars, n_tokens, seed=seed),
        "tokenizer_model": TOKEN_MODEL,
        "tokenizer_encoding": tokenizer_name(TOKEN_MODEL),
    }
    return report


def write_inspect_report(report: dict[str, Any], project_root: Path | None = None) -> Path:
    path = interim_dir(project_root) / "djinni_jd_inspect.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    examples_path = interim_dir(project_root) / "djinni_jd_inspect_examples.json"
    examples_path.write_text(
        json.dumps(report["examples"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def run_inspect(project_root: Path | None = None) -> dict[str, Any]:
    report = inspect_djinni_jds(project_root=project_root)
    write_inspect_report(report, project_root=project_root)
    return report

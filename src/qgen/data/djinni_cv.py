"""Inspect and later preprocess Djinni English CVs.

Serves: RO1, RO3 | Phase 0 preprocessing.

Step A of this module is *inspect-only*: it reads the raw CV table, measures
quality statistics, and writes a report. A *quantile* is a length cutoff such
that a chosen share of CVs is shorter than that value (the median is the 50th
quantile). Filtering, anonymisation, and processed outputs wait for user
approval of the proposed thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.config import find_project_root, load_yaml
from qgen.data.loaders import load_djinni_cvs
from qgen.data.prep.lang import detect_language
from qgen.data.prep.pii import scrub_pii
from qgen.data.prep.tokens import count_tokens, tokenizer_name
from qgen.llm.tokens import encoding_for_model

QUANTILES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)
SHORT_CHAR_CUTOFF = 50
LONG_QUANTILE = 0.99
EXAMPLE_N = 20
LANG_SAMPLE_N = 2000
TOKEN_MODEL = "gpt-6-luna"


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
    if values.size == 0:
        return {f"p{int(q * 100):02d}" if q not in {0.0, 1.0} else ("min" if q == 0.0 else "max"): float("nan") for q in QUANTILES}
    computed = np.quantile(values.astype(float), QUANTILES)
    labels = []
    for q in QUANTILES:
        if q == 0.0:
            labels.append("min")
        elif q == 1.0:
            labels.append("max")
        elif q == 0.50:
            labels.append("median")
        else:
            labels.append(f"p{round(q * 100):02d}")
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
        blanks = int(series.map(_is_blank).sum()) if series.dtype == object or str(series.dtype) == "string" else nulls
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
    """Count tokens for many strings after loading the encoding once."""
    encoding, _ = encoding_for_model(model)
    if encoding is None:
        return np.array([count_tokens(text, model=model) for text in texts], dtype=int)
    if hasattr(encoding, "encode_ordinary_batch"):
        encoded = encoding.encode_ordinary_batch(texts)
        return np.array([len(item) for item in encoded], dtype=int)
    return np.array([len(encoding.encode(text)) for text in texts], dtype=int)


def _anonymised_example(record: dict[str, Any], *, n_chars: int, n_tokens: int) -> dict[str, Any]:
    cv_text, cv_counts = scrub_pii(_as_text(record.get("CV")))
    position, _ = scrub_pii(_as_text(record.get("Position")))
    highlights, _ = scrub_pii(_as_text(record.get("Highlights")))
    moreinfo, _ = scrub_pii(_as_text(record.get("Moreinfo")))
    looking, _ = scrub_pii(_as_text(record.get("Looking For")))
    source_id = _as_text(record.get("id"))
    return {
        "id_prefix": source_id[:8],
        "primary_keyword": _as_text(record.get("Primary Keyword")) or None,
        "english_level": _as_text(record.get("English Level")) or None,
        "experience_years": None
        if record.get("Experience Years") is None or pd.isna(record.get("Experience Years"))
        else float(record.get("Experience Years")),
        "cv_lang": _as_text(record.get("CV_lang")) or None,
        "n_chars": int(n_chars),
        "n_tokens": int(n_tokens),
        "position": position,
        "highlights": highlights,
        "moreinfo": moreinfo,
        "looking_for": looking,
        "cv": cv_text,
        "pii_counts": cv_counts,
    }


def inspect_djinni_cvs(
    frame: pd.DataFrame | None = None,
    *,
    project_root: Path | None = None,
    seed: int = 42,
    lang_sample_n: int = LANG_SAMPLE_N,
) -> dict[str, Any]:
    """Measure raw Djinni CV quality. Does not filter or write processed tables."""
    root = Path(project_root) if project_root is not None else find_project_root()
    raw = load_djinni_cvs(root) if frame is None else frame.copy()
    prep = load_prep_config(root)
    seed = int(prep.get("seed", seed))

    cv_text = raw["CV"].map(_as_text) if "CV" in raw.columns else pd.Series([""] * len(raw))
    n_chars = cv_text.str.len().to_numpy()
    n_tokens = _count_tokens_many(cv_text.tolist(), model=TOKEN_MODEL)

    stripped = cv_text.map(lambda text: text.strip())
    exact_dup_rows = int(stripped.duplicated(keep=False).sum())
    extra_copies = int(stripped.duplicated(keep="first").sum())
    unique_texts = int(stripped.nunique(dropna=False))
    id_dup_rows = int(raw["id"].duplicated(keep=False).sum()) if "id" in raw.columns else 0

    char_q = _quantile_map(n_chars)
    token_q = _quantile_map(n_tokens.astype(float))
    long_cutoff = float(np.quantile(n_chars.astype(float), LONG_QUANTILE)) if len(n_chars) else 0.0

    short_mask = n_chars < SHORT_CHAR_CUTOFF
    if int(short_mask.sum()) == 0:
        order = np.argsort(n_chars, kind="mergesort")
        short_idx = order[: min(EXAMPLE_N * 5, len(order))]
    else:
        short_idx = np.flatnonzero(short_mask)
    long_idx = np.flatnonzero(n_chars >= long_cutoff)
    if len(long_idx) == 0:
        order = np.argsort(-n_chars, kind="mergesort")
        long_idx = order[: min(EXAMPLE_N * 5, len(order))]

    rng = np.random.default_rng(seed)
    short_pick = rng.choice(short_idx, size=min(EXAMPLE_N, len(short_idx)), replace=False)
    long_pick = rng.choice(long_idx, size=min(EXAMPLE_N, len(long_idx)), replace=False)

    def _examples(indices: np.ndarray) -> list[dict[str, Any]]:
        examples = []
        for index in sorted(int(i) for i in indices):
            record = raw.iloc[index].to_dict()
            examples.append(
                _anonymised_example(
                    record,
                    n_chars=int(n_chars[index]),
                    n_tokens=int(n_tokens[index]),
                )
            )
        return examples

    lang_n = min(int(lang_sample_n), len(raw))
    lang_sample = raw.sample(n=lang_n, random_state=seed) if lang_n else raw.iloc[0:0]
    detected: dict[str, int] = {}
    below_min_conf = 0
    min_conf = float((prep.get("language") or {}).get("min_confidence", 0.70))
    expected = str((prep.get("language") or {}).get("expected", "en"))
    for text in lang_sample["CV"].map(_as_text):
        lang, confidence = detect_language(text, seed=seed)
        detected[lang] = detected.get(lang, 0) + 1
        if lang != expected or confidence < min_conf:
            below_min_conf += 1

    length_cuts = {}
    for cutoff in (50, 100, 150, 200, 250, 300, 400, 500):
        length_cuts[str(cutoff)] = int((n_chars < cutoff).sum())

    token_cuts = {}
    for cutoff in (256, 384, 512, 768, 1024, 1536, 2048):
        token_cuts[str(cutoff)] = {
            "rows_above": int((n_tokens > cutoff).sum()),
            "share_above": float((n_tokens > cutoff).mean()) if len(n_tokens) else 0.0,
        }

    report = {
        "source": "data/raw/djinni_cv",
        "seed": seed,
        "n_rows": len(raw),
        "n_columns": raw.shape[1],
        "columns": [str(column) for column in raw.columns],
        "unique_ids": int(raw["id"].nunique()) if "id" in raw.columns else None,
        "duplicate_id_rows": id_dup_rows,
        "nulls": _null_table(raw),
        "cv_char_quantiles": char_q,
        "cv_token_quantiles": token_q,
        "cv_char_mean": float(n_chars.mean()) if len(n_chars) else None,
        "cv_token_mean": float(n_tokens.mean()) if len(n_tokens) else None,
        "rows_below_char_cutoff": length_cuts,
        "rows_above_token_cutoff": token_cuts,
        "primary_keyword": _value_counts(raw["Primary Keyword"]) if "Primary Keyword" in raw.columns else [],
        "experience_years": _value_counts(raw["Experience Years"]) if "Experience Years" in raw.columns else [],
        "english_level": _value_counts(raw["English Level"]) if "English Level" in raw.columns else [],
        "cv_lang": _value_counts(raw["CV_lang"]) if "CV_lang" in raw.columns else [],
        "duplicates": {
            "unique_cv_texts": unique_texts,
            "exact_duplicate_rows": exact_dup_rows,
            "extra_copies": extra_copies,
            "exact_duplicate_rate": (exact_dup_rows / len(raw)) if len(raw) else 0.0,
        },
        "detected_language_sample": {
            "n": lang_n,
            "seed": seed,
            "counts": dict(sorted(detected.items(), key=lambda item: (-item[1], item[0]))),
            "not_expected_or_low_confidence": below_min_conf,
            "expected": expected,
            "min_confidence": min_conf,
        },
        "example_rules": {
            "short": f"CV chars < {SHORT_CHAR_CUTOFF}, else the shortest pool",
            "long": f"CV chars >= p{int(LONG_QUANTILE * 100)} ({long_cutoff})",
            "n_each": EXAMPLE_N,
            "anonymised": True,
        },
        "short_examples": _examples(short_pick),
        "long_examples": _examples(long_pick),
        "tokenizer_model": TOKEN_MODEL,
        "tokenizer_encoding": tokenizer_name(TOKEN_MODEL),
    }
    return report


def write_inspect_report(report: dict[str, Any], project_root: Path | None = None) -> Path:
    path = interim_dir(project_root) / "djinni_cv_inspect.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    examples_path = interim_dir(project_root) / "djinni_cv_inspect_examples.json"
    examples_path.write_text(
        json.dumps(
            {"short_examples": report["short_examples"], "long_examples": report["long_examples"]},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def run_inspect(project_root: Path | None = None) -> dict[str, Any]:
    report = inspect_djinni_cvs(project_root=project_root)
    write_inspect_report(report, project_root=project_root)
    return report

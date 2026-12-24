"""Extract one structured profile from one job description.

Serves: RO1 | Phase 2.1.

The chosen skill extractor proposes candidate requirements. One LLM call then
labels type, must/nice, years, and level. The model may add a missed
requirement only when that text appears verbatim in the JD; those rows are
flagged ``llm_added``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from qgen.data.annotations import split_jd_sentences
from qgen.extraction.schema import Extractor
from qgen.llm.client import LLMClient
from qgen.profiling.cv_profile import doc_hash
from qgen.profiling.schema import JD_LLM_SCHEMA, JobProfile, JobRequirement, parse_job_profile

PROMPT_NAME = "profile_jd_v1.md"


def load_prompt(project_root: Path) -> tuple[str, str]:
    path = Path(project_root) / "prompts" / PROMPT_NAME
    text = path.read_text(encoding="utf-8")
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def requirement_id_for(jd_id: str, start: int, end: int, text: str) -> str:
    digest = hashlib.sha256(f"{jd_id}|{start}|{end}|{text}".encode()).hexdigest()[:12]
    return f"{jd_id}::r{digest}"


def extract_candidates(extractor: Extractor, jd_id: str, jd_text: str) -> list[dict[str, Any]]:
    """Propose JD requirements with the recorded skill extractor."""
    sentences = split_jd_sentences(jd_text)
    predicted = extractor.extract(sentences)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    for sentence, spans in zip(sentences, predicted, strict=True):
        base = int(sentence["start"])
        for span in spans:
            start = base + int(span.start)
            end = base + int(span.end)
            text = span.text
            key = (start, end, text)
            if key in seen or start >= end:
                continue
            seen.add(key)
            rows.append(
                {
                    "id": requirement_id_for(jd_id, start, end, text),
                    "text": text,
                    "type": span.type,
                    "jd_start": start,
                    "jd_end": end,
                }
            )
    rows.sort(key=lambda row: (row["jd_start"], row["jd_end"], row["id"]))
    return rows


def build_jd_messages(
    prompt_template: str,
    jd_text: str,
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    payload = [{"id": row["id"], "text": row["text"], "type": row["type"]} for row in candidates]
    content = prompt_template.replace("{{jd_text}}", jd_text).replace(
        "{{candidates_json}}", json.dumps(payload, ensure_ascii=False)
    )
    return [
        {"role": "system", "content": "Return only valid JSON that matches the requested schema."},
        {"role": "user", "content": content},
    ]


def _verbatim_span(jd_text: str, text: str) -> tuple[int, int] | None:
    start = jd_text.find(text)
    if start < 0:
        return None
    return start, start + len(text)


def merge_jd_requirements(
    *,
    jd_id: str,
    jd_text: str,
    candidates: Sequence[Mapping[str, Any]],
    llm_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[JobRequirement], dict[str, int]]:
    """Keep extractor rows and accept only verbatim LLM additions."""
    by_id = {str(row["id"]): row for row in candidates}
    used: set[str] = set()
    merged: list[JobRequirement] = []
    rejected = 0
    added = 0
    for raw in llm_rows:
        candidate_id = raw.get("candidate_id")
        text = str(raw.get("text") or "")
        candidate = by_id.get(str(candidate_id)) if candidate_id else None
        if candidate is None:
            for row in candidates:
                if row["text"] == text:
                    candidate = row
                    break
        if candidate is not None:
            req_id = str(candidate["id"])
            if req_id in used:
                continue
            used.add(req_id)
            merged.append(
                JobRequirement(
                    requirement_id=req_id,
                    text=str(candidate["text"]),
                    type=raw.get("type") or candidate.get("type") or "OTHER",
                    priority=raw.get("priority") or "must",
                    min_years=raw.get("min_years"),
                    level=raw.get("level"),
                    llm_added=False,
                    jd_start=int(candidate["jd_start"]),
                    jd_end=int(candidate["jd_end"]),
                )
            )
            continue
        span = _verbatim_span(jd_text, text)
        if span is None:
            rejected += 1
            continue
        added += 1
        start, end = span
        merged.append(
            JobRequirement(
                requirement_id=requirement_id_for(jd_id, start, end, text),
                text=text,
                type=raw.get("type") or "OTHER",
                priority=raw.get("priority") or "nice",
                min_years=raw.get("min_years"),
                level=raw.get("level"),
                llm_added=True,
                jd_start=start,
                jd_end=end,
            )
        )
    for candidate in candidates:
        req_id = str(candidate["id"])
        if req_id in used:
            continue
        merged.append(
            JobRequirement(
                requirement_id=req_id,
                text=str(candidate["text"]),
                type=str(candidate.get("type") or "OTHER"),
                priority="must",
                min_years=None,
                level=None,
                llm_added=False,
                jd_start=int(candidate["jd_start"]),
                jd_end=int(candidate["jd_end"]),
            )
        )
    stats = {"llm_added": added, "rejected_nonverbatim": rejected, "kept_unstructured": len(candidates) - len(used)}
    return merged, stats


def profile_cache_path(root: Path, jd_id: str) -> Path:
    return Path(root) / "data" / "processed" / "profiles" / "jd" / f"{jd_id}.json"


def read_cached_jd_profile(
    path: Path,
    *,
    expected_hash: str,
    prompt_hash: str,
    extractor: str,
) -> JobProfile | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("doc_hash") != expected_hash
        or payload.get("prompt_hash") != prompt_hash
        or payload.get("extractor") != extractor
    ):
        return None
    return parse_job_profile(payload)


def extract_jd_profile(
    client: LLMClient,
    *,
    extractor: Extractor,
    jd_id: str,
    jd_text: str,
    prompt_template: str,
    prompt_file_hash: str,
    max_tokens: int | None = None,
) -> tuple[JobProfile, dict[str, Any]]:
    """Propose candidates locally, then structure them with one LLM call."""
    candidates = extract_candidates(extractor, jd_id, jd_text)
    messages = build_jd_messages(prompt_template, jd_text, candidates)
    overrides: dict[str, Any] = {"pair_id": jd_id}
    if max_tokens is not None:
        overrides["max_tokens"] = max_tokens
    result = client.complete(
        "extraction",
        messages,
        response_schema=JD_LLM_SCHEMA,
        **overrides,
    )
    meta = {
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "cache_hit": result.cache_hit,
        "dry_run": result.dry_run,
        "prompt_hash": result.prompt_hash,
        "n_candidates": len(candidates),
        "retries": 0,
    }
    if result.dry_run:
        empty = JobProfile(
            jd_id=jd_id,
            doc_hash=doc_hash(jd_text),
            prompt_hash=prompt_file_hash,
            extractor=extractor.name,
            role="",
            domain="",
            seniority="unknown",
            requirements=[],
        )
        return empty, meta
    parsed = result.parsed
    if not isinstance(parsed, dict):
        raise TypeError(f"JD profile for {jd_id} was not a JSON object.")
    requirements, merge_stats = merge_jd_requirements(
        jd_id=jd_id,
        jd_text=jd_text,
        candidates=candidates,
        llm_rows=list(parsed.get("requirements") or []),
    )
    profile = parse_job_profile(
        {
            "jd_id": jd_id,
            "doc_hash": doc_hash(jd_text),
            "prompt_hash": prompt_file_hash,
            "extractor": extractor.name,
            "role": parsed.get("role") or "",
            "domain": parsed.get("domain") or "",
            "seniority": parsed.get("seniority") or "unknown",
            "requirements": [row.model_dump() for row in requirements],
        }
    )
    meta.update(merge_stats)
    return profile, meta

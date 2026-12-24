"""Extract one structured profile from one CV.

Serves: RO1 | Phase 2.1.

Each CV is one LLM call. Documents are never batched together. The extraction
role uses ``reasoning_effort=none`` from config.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from qgen.llm.client import LLMClient
from qgen.profiling.schema import CV_LLM_SCHEMA, CandidateProfile, parse_candidate_profile

PROMPT_NAME = "profile_cv_v1.md"


def load_prompt(project_root: Path) -> tuple[str, str]:
    path = Path(project_root) / "prompts" / PROMPT_NAME
    text = path.read_text(encoding="utf-8")
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_cv_messages(prompt_template: str, cv_text: str) -> list[dict[str, str]]:
    content = prompt_template.replace("{{cv_text}}", cv_text)
    return [
        {"role": "system", "content": "Return only valid JSON that matches the requested schema."},
        {"role": "user", "content": content},
    ]


def profile_cache_path(root: Path, cv_id: str) -> Path:
    return Path(root) / "data" / "processed" / "profiles" / "cv" / f"{cv_id}.json"


def read_cached_cv_profile(path: Path, *, expected_hash: str, prompt_hash: str) -> CandidateProfile | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("doc_hash") != expected_hash or payload.get("prompt_hash") != prompt_hash:
        return None
    return parse_candidate_profile(payload)


def extract_cv_profile(
    client: LLMClient,
    *,
    cv_id: str,
    cv_text: str,
    prompt_template: str,
    prompt_file_hash: str,
    max_tokens: int | None = None,
) -> tuple[CandidateProfile, dict[str, Any]]:
    """Call the extraction model once for ``cv_id`` and validate the JSON."""
    messages = build_cv_messages(prompt_template, cv_text)
    overrides: dict[str, Any] = {"pair_id": cv_id}
    if max_tokens is not None:
        overrides["max_tokens"] = max_tokens
    result = client.complete(
        "extraction",
        messages,
        response_schema=CV_LLM_SCHEMA,
        **overrides,
    )
    meta = {
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "cache_hit": result.cache_hit,
        "dry_run": result.dry_run,
        "prompt_hash": result.prompt_hash,
        "retries": 0,
    }
    if result.dry_run:
        empty = CandidateProfile(
            cv_id=cv_id,
            doc_hash=doc_hash(cv_text),
            prompt_hash=prompt_file_hash,
            skills=[],
            experience=[],
            education=[],
            responsibilities=[],
            domain="",
            seniority="unknown",
            soft_skills=[],
        )
        return empty, meta
    parsed = result.parsed
    if not isinstance(parsed, dict):
        raise TypeError(f"CV profile for {cv_id} was not a JSON object.")
    profile = parse_candidate_profile(
        {
            **parsed,
            "cv_id": cv_id,
            "doc_hash": doc_hash(cv_text),
            "prompt_hash": prompt_file_hash,
        }
    )
    return profile, meta

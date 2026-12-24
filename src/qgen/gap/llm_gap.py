"""LLM gap computer: one structured call per pair.

Serves: RO1, RO4-i | Phase 2.2.

The gap role uses the extraction model settings, including
``reasoning_effort=none``. The prompt includes the pair id and prompt-file
hash so the LLM cache is keyed by (pair, prompt hash).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qgen.gap.base import GapInput, Requirement, best_evidence
from qgen.gap.matrix import LLM_GAP_SCHEMA, GapMatrix, GapRow, GapSchemaError
from qgen.llm.client import LLMClient

PROMPT_NAME = "gap_llm_v1.md"
LABEL_SCORE = {"STRENGTH": 1.0, "PARTIAL": 0.5, "GAP": 0.0}


def load_prompt(project_root: Path) -> tuple[str, str]:
    path = Path(project_root) / "prompts" / PROMPT_NAME
    text = path.read_text(encoding="utf-8")
    return text, hashlib.sha256(text.encode()).hexdigest()


def build_gap_messages(
    prompt_template: str,
    *,
    pair_id: str,
    prompt_hash: str,
    cv_text: str,
    requirements: Sequence[Requirement],
) -> list[dict[str, str]]:
    payload = [{"requirement_id": row.requirement_id, "text": row.text} for row in requirements]
    content = (
        prompt_template.replace("{{pair_id}}", pair_id)
        .replace("{{prompt_hash}}", prompt_hash)
        .replace("{{cv_text}}", cv_text)
        .replace("{{requirements_json}}", json.dumps(payload, ensure_ascii=False))
    )
    return [
        {"role": "system", "content": "Return only valid JSON that matches the requested schema."},
        {"role": "user", "content": content},
    ]


def _evidence_or_fallback(cv_text: str, requirement: str, evidence: str) -> str:
    snippet = (evidence or "").strip()
    if snippet and snippet in cv_text:
        return snippet
    return best_evidence(cv_text, requirement)


class LlmGap:
    """Ask the LLM to label every requirement in one call."""

    name = "llm"

    def __init__(
        self,
        client: LLMClient,
        prompt_template: str,
        prompt_hash: str,
        *,
        max_tokens: int | None = None,
    ) -> None:
        self.client = client
        self.prompt_template = prompt_template
        self.prompt_hash = prompt_hash
        self.max_tokens = max_tokens

    def label_requirements(
        self,
        pair: GapInput,
        requirements: Sequence[Requirement],
    ) -> dict[str, dict[str, str]]:
        if not requirements:
            return {}
        messages = build_gap_messages(
            self.prompt_template,
            pair_id=pair.pair_id,
            prompt_hash=self.prompt_hash,
            cv_text=pair.compact_cv(),
            requirements=requirements,
        )
        overrides: dict[str, Any] = {"pair_id": pair.pair_id}
        if self.max_tokens is not None:
            overrides["max_tokens"] = self.max_tokens
        result = self.client.complete(
            "gap",
            messages,
            response_schema=LLM_GAP_SCHEMA,
            **overrides,
        )
        parsed = result.parsed
        if not isinstance(parsed, dict):
            raise GapSchemaError(f"LLM gap reply for {pair.pair_id} was not a JSON object.")
        items = parsed.get("items")
        if not isinstance(items, list):
            raise GapSchemaError(f"LLM gap reply for {pair.pair_id} is missing items.")
        by_id: dict[str, dict[str, str]] = {}
        for item in items:
            req_id = str(item.get("requirement_id") or "")
            by_id[req_id] = {
                "label": str(item.get("label") or ""),
                "evidence": str(item.get("evidence") or ""),
            }
        missing = [row.requirement_id for row in requirements if row.requirement_id not in by_id]
        if missing:
            raise GapSchemaError(f"LLM gap reply omitted requirement ids: {missing}")
        return by_id

    def compute(self, pair: GapInput) -> GapMatrix:
        labelled = self.label_requirements(pair, pair.requirements)
        rows: list[GapRow] = []
        for requirement in pair.requirements:
            item = labelled[requirement.requirement_id]
            label = item["label"]
            rows.append(
                GapRow(
                    pair_id=pair.pair_id,
                    requirement_id=requirement.requirement_id,
                    requirement_text=requirement.text,
                    label=label,  # type: ignore[arg-type]
                    score=LABEL_SCORE[label],
                    evidence=_evidence_or_fallback(pair.cv_text, requirement.text, item["evidence"]),
                    method=self.name,
                    decided_by="llm",
                )
            )
        share = 1.0 if pair.requirements else 0.0
        return GapMatrix(
            pair_id=pair.pair_id,
            method=self.name,
            rows=rows,
            llm_call_share=share,
            prompt_hash=self.prompt_hash,
        )

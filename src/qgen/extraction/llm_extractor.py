"""LLM skill extractor that batches sentences through LLMClient.complete.

Serves: RO1 | Phase 0.5.

The prompt file is hashed and logged. The model returns span strings; offsets
are recovered by searching the original sentence. Temperature is pinned to 0.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from qgen.extraction.normalise import clean_spans, locate_text
from qgen.extraction.schema import LLM_EXTRACT_SCHEMA, Span, sentence_id, sentence_text
from qgen.llm.client import LLMClient

PROMPT_PATH_NAME = "extract_skills_v1.md"
DEFAULT_BATCH_SIZE = 8
DEFAULT_MAX_TOKENS = 1024


def load_prompt(project_root: Path) -> tuple[str, str]:
    path = project_root / "prompts" / PROMPT_PATH_NAME
    text = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, digest


def build_messages(prompt_template: str, batch: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    payload = [
        {"id": sentence_id(sentence, index), "text": sentence_text(sentence)}
        for index, sentence in enumerate(batch)
    ]
    content = prompt_template.replace("{{sentences_json}}", json.dumps(payload, ensure_ascii=False))
    return [
        {"role": "system", "content": "Return only valid JSON that matches the requested schema."},
        {"role": "user", "content": content},
    ]


def spans_from_prediction(sentence: Mapping[str, Any], predicted: Sequence[Mapping[str, Any]]) -> list[Span]:
    text = sentence_text(sentence)
    used: set[tuple[int, int]] = set()
    spans: list[Span] = []
    for item in predicted:
        needle = str(item.get("text") or "")
        located = locate_text(text, needle, used=used)
        if located is None:
            continue
        used.add(located)
        spans.append(
            Span(
                text=text[located[0] : located[1]],
                start=located[0],
                end=located[1],
                type=str(item.get("type") or "").upper(),
            )
        )
    return clean_spans(text, spans, sentence.get("tokens"))


class LlmExtractor:
    """Batched structured-output extractor. All API calls go through LLMClient."""

    name = "llm"

    def __init__(
        self,
        client: LLMClient,
        *,
        prompt_template: str,
        prompt_hash: str,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.client = client
        self.prompt_template = prompt_template
        self.prompt_hash = prompt_hash
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.last_prompt_hashes: list[str] = []

    def planned_calls(self, sentences: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        calls = []
        for start in range(0, len(sentences), self.batch_size):
            batch = sentences[start : start + self.batch_size]
            calls.append(
                {
                    "messages": build_messages(self.prompt_template, batch),
                    "response_schema": LLM_EXTRACT_SCHEMA,
                    "pair_id": sentence_id(batch[0], start),
                    "max_tokens": self.max_tokens,
                    "temperature": 0.0,
                }
            )
        return calls

    def extract(self, sentences: Sequence[Mapping[str, Any]]) -> list[list[Span]]:
        results: list[list[Span]] = [[] for _ in sentences]
        self.last_prompt_hashes = []
        for start in range(0, len(sentences), self.batch_size):
            batch = list(sentences[start : start + self.batch_size])
            messages = build_messages(self.prompt_template, batch)
            completion = self.client.complete(
                "extraction",
                messages,
                LLM_EXTRACT_SCHEMA,
                temperature=0.0,
                max_tokens=self.max_tokens,
                pair_id=sentence_id(batch[0], start),
            )
            self.last_prompt_hashes.append(completion.prompt_hash)
            if completion.dry_run or completion.parsed is None:
                continue
            by_id = {
                str(item.get("id")): item.get("spans") or []
                for item in completion.parsed.get("items", [])
            }
            for offset, sentence in enumerate(batch):
                predicted = by_id.get(sentence_id(sentence, start + offset), [])
                results[start + offset] = spans_from_prediction(sentence, predicted)
        return results

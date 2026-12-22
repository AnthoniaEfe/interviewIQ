"""Shared skill-extraction types and the LLM JSON schema.

Serves: RO1 | Phase 0.5.

An *extractor* reads sentences and returns labelled character spans. A *span*
is a half-open interval ``[start, end)`` whose ``text`` equals
``sentence[start:end]``. Types are ``SKILL`` (applied or soft skills) and
``KNOWLEDGE`` (tools, technologies, hard knowledge), matching SkillSpan.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

SPAN_TYPES = ("SKILL", "KNOWLEDGE")


@dataclass(frozen=True)
class Span:
    """One extracted or gold span on a single sentence."""

    text: str
    start: int
    end: int
    type: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Extractor(Protocol):
    """Common interface used by lexical, NER, LLM, and hybrid extractors."""

    name: str

    def extract(self, sentences: Sequence[Mapping[str, Any]]) -> list[list[Span]]:
        """Return one span list per input sentence, in the same order."""
        ...


LLM_EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "spans"],
                "properties": {
                    "id": {"type": "string"},
                    "spans": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["text", "type"],
                            "properties": {
                                "text": {"type": "string", "minLength": 1},
                                "type": {"type": "string", "enum": list(SPAN_TYPES)},
                            },
                        },
                    },
                },
            },
        }
    },
}


def sentence_text(sentence: Mapping[str, Any]) -> str:
    return "" if sentence.get("text") is None else str(sentence["text"])


def sentence_id(sentence: Mapping[str, Any], index: int) -> str:
    value = sentence.get("id")
    return str(value) if value is not None else f"sent-{index}"


def spans_from_gold(sentence: Mapping[str, Any]) -> list[Span]:
    """Read gold SkillSpan offsets already stored on a processed sentence."""
    spans: list[Span] = []
    for item in sentence.get("spans") or []:
        spans.append(
            Span(
                text=str(item["text"]),
                start=int(item["start"]),
                end=int(item["end"]),
                type=str(item["type"]),
            )
        )
    return spans

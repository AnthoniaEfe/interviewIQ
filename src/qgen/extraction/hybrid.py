"""Hybrid extractor: union of component spans.

Serves: RO1 | Phase 0.5.

The hybrid keeps every unique span from its component extractors, then drops
the shorter span when two same-type spans overlap. The recorded Phase 0.5
choice unions the two public JobBERT heads:
``jjzha/jobbert_skill_extraction`` and ``jjzha/jobbert_knowledge_extraction``.
A later ablation may still add lexical or LLM components.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from qgen.extraction.ner import (
    DEFAULT_KNOWLEDGE_MODEL,
    DEFAULT_SKILL_MODEL,
    make_ner_extractor,
)
from qgen.extraction.normalise import clean_spans, resolve_overlaps
from qgen.extraction.schema import Extractor, Span, sentence_text


class HybridExtractor:
    """Merge component extractors behind the same Extractor interface."""

    name = "hybrid"

    def __init__(self, components: Sequence[Extractor]) -> None:
        if not components:
            raise ValueError("HybridExtractor needs at least one component.")
        self.components = list(components)

    def extract(self, sentences: Sequence[Mapping[str, Any]]) -> list[list[Span]]:
        merged: list[list[Span]] = [[] for _ in sentences]
        for component in self.components:
            predicted = component.extract(sentences)
            if len(predicted) != len(sentences):
                raise RuntimeError(f"{component.name} returned the wrong number of sentences.")
            for index, spans in enumerate(predicted):
                merged[index].extend(spans)
        output: list[list[Span]] = []
        for sentence, spans in zip(sentences, merged):
            text = sentence_text(sentence)
            unique: dict[tuple[int, int, str], Span] = {}
            for span in spans:
                unique[(span.start, span.end, span.type)] = Span(
                    text=text[span.start : span.end],
                    start=span.start,
                    end=span.end,
                    type=span.type,
                )
            snapped = clean_spans(text, list(unique.values()), sentence.get("tokens"))
            output.append(resolve_overlaps(snapped))
        return output


def make_jobbert_hybrid(
    *,
    project_root: Path,
    skill_model: str = DEFAULT_SKILL_MODEL,
    knowledge_model: str = DEFAULT_KNOWLEDGE_MODEL,
) -> HybridExtractor:
    """Union the public SkillSpan SKILL and KNOWLEDGE JobBERT taggers."""
    skill = make_ner_extractor(
        project_root=project_root,
        skill_model=skill_model,
        knowledge_model=knowledge_model,
        tasks=("skill",),
        name="skill_ner",
    )
    knowledge = make_ner_extractor(
        project_root=project_root,
        skill_model=skill_model,
        knowledge_model=knowledge_model,
        tasks=("knowledge",),
        name="knowledge_ner",
    )
    return HybridExtractor([skill, knowledge])

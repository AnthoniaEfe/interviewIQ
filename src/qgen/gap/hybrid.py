"""Hybrid lexical/LLM gap computer.

Serves: RO1, RO4-i | Phase 2.2.

The hybrid is the novel combination rule: lexical similarity decides clear
cases, and the LLM is called only for requirements whose lexical score falls
inside the uncertainty band. Each row records whether lexical or LLM decided.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from qgen.gap.base import GapInput, Requirement, require_number
from qgen.gap.lexical import LexicalGap
from qgen.gap.llm_gap import LABEL_SCORE, LlmGap, _evidence_or_fallback
from qgen.gap.matrix import GapMatrix, GapRow


class HybridGap:
    """Lexical labels outside the band; one LLM call for in-band requirements."""

    name = "hybrid"

    def __init__(self, config: Mapping[str, Any], lexical: LexicalGap, llm: LlmGap) -> None:
        self.lexical = lexical
        self.llm = llm
        self.band_low = require_number(config, "hybrid.band_low")
        self.band_high = require_number(config, "hybrid.band_high")
        hybrid = dict(config.get("hybrid") or {})
        partial_raw = hybrid.get("partial_threshold", self.band_low)
        self.partial_threshold = float(partial_raw)
        if self.band_low > self.band_high:
            raise ValueError("hybrid.band_low must be <= hybrid.band_high.")

    def in_band(self, score: float) -> bool:
        return self.band_low <= score < self.band_high

    def compute(self, pair: GapInput) -> GapMatrix:
        lexical_rows: list[tuple[Requirement, float, str]] = []
        uncertain: list[Requirement] = []
        for requirement in pair.requirements:
            score, evidence = self.lexical.score_requirement(pair.cv_text, requirement.text)
            lexical_rows.append((requirement, score, evidence))
            if self.in_band(score):
                uncertain.append(requirement)
        llm_labels = self.llm.label_requirements(pair, uncertain) if uncertain else {}
        rows: list[GapRow] = []
        for requirement, score, evidence in lexical_rows:
            if requirement.requirement_id in llm_labels:
                item = llm_labels[requirement.requirement_id]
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
                continue
            if score >= self.band_high:
                label = "STRENGTH"
            elif score >= self.partial_threshold and score < self.band_low:
                label = "PARTIAL"
            else:
                label = "GAP"
            rows.append(
                GapRow(
                    pair_id=pair.pair_id,
                    requirement_id=requirement.requirement_id,
                    requirement_text=requirement.text,
                    label=label,
                    score=score,
                    evidence=evidence,
                    method=self.name,
                    decided_by="lexical",
                )
            )
        share = (len(uncertain) / len(pair.requirements)) if pair.requirements else 0.0
        return GapMatrix(
            pair_id=pair.pair_id,
            method=self.name,
            rows=rows,
            llm_call_share=share,
            prompt_hash=self.llm.prompt_hash,
        )

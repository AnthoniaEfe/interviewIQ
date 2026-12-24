"""Shared gap-computer interface and input types.

Serves: RO1, RO4-i | Phase 2.2.

Every gap method implements the same ``GapComputer`` interface so an ablation
is one config name, not a pipeline rewrite.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from qgen.config import ConfigError, is_unset, load_yaml, require_set
from qgen.gap.matrix import GapMatrix

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class Requirement:
    requirement_id: str
    text: str


@dataclass
class GapInput:
    """One CV-JD pair and the JD requirements to label."""

    pair_id: str
    cv_text: str
    jd_text: str = ""
    requirements: list[Requirement] = field(default_factory=list)
    cv_compact: str | None = None

    def compact_cv(self) -> str:
        return self.cv_compact if self.cv_compact is not None else self.cv_text


class GapComputer(Protocol):
    name: str

    def compute(self, pair: GapInput) -> GapMatrix:
        """Return one labelled row per requirement."""
        ...


def split_sentences(text: str) -> list[str]:
    parts = [piece.strip() for piece in _SENTENCE_SPLIT.split(text or "") if piece.strip()]
    if not parts and (text or "").strip():
        return [text.strip()]
    return parts


def best_evidence(cv_text: str, requirement: str, scores: Sequence[float] | None = None) -> str:
    """Return the CV sentence that best supports ``requirement``."""
    sentences = split_sentences(cv_text)
    if not sentences:
        return ""
    if scores is not None and len(scores) == len(sentences):
        index = max(range(len(sentences)), key=lambda i: (scores[i], -i))
        return sentences[index]
    req = requirement.lower()
    ranked = sorted(
        sentences,
        key=lambda sentence: (sum(token in sentence.lower() for token in req.split()), len(sentence)),
        reverse=True,
    )
    return ranked[0]


def load_gap_config(root: Path) -> dict[str, Any]:
    return load_yaml(Path(root) / "configs" / "gap.yaml")


def require_number(config: Mapping[str, Any], dotted: str) -> float:
    value: Any = config
    for part in dotted.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ConfigError(f"configs/gap.yaml is missing {dotted}.")
        value = value[part]
    return float(require_set(value, f"gap.{dotted}"))


def refuse_if_unset(config: Mapping[str, Any], dotted: str) -> None:
    value: Any = config
    for part in dotted.split("."):
        value = value[part] if isinstance(value, Mapping) else None
    if is_unset(value):
        raise ConfigError(
            f"gap.{dotted} is TBD. Phase 2.3 must tune this value on the gold gap set "
            "before production labelling."
        )

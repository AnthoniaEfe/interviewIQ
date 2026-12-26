"""Maximal Marginal Relevance scores for question selection.

Serves: RO2, RO4-iii | Phase 2.7.

*Maximal Marginal Relevance (MMR)* trades relevance against redundancy. A
candidate scores high when it is relevant to the job and candidate, and low
when it is similar to a question already selected. *Competency-weighted MMR*
multiplies the relevance term by a dimension or priority weight so the mix
can follow the competency budget.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from qgen.evaluation.metrics import cosine_similarity


class MMRError(ValueError):
    """Raised when MMR inputs are missing or malformed."""


def mmr_score(
    *,
    relevance: float,
    max_similarity: float,
    lambda_: float,
    weight: float = 1.0,
) -> float:
    """Return ``lambda * weight * relevance - (1 - lambda) * max_similarity``."""
    if not 0.0 <= float(lambda_) <= 1.0:
        raise MMRError("lambda must lie in [0, 1].")
    return float(lambda_) * float(weight) * float(relevance) - (1.0 - float(lambda_)) * float(
        max_similarity
    )


def max_similarity_to_selected(
    candidate: Sequence[float],
    selected: Sequence[Sequence[float]],
) -> float:
    selected_list = list(selected)
    if not selected_list:
        return 0.0
    return max(cosine_similarity(candidate, item) for item in selected_list)


def candidate_weight(
    question: Mapping[str, object],
    weights: Mapping[str, object] | None,
) -> float:
    """Combine dimension, gap, and requirement-priority weights."""
    spec = dict(weights or {})
    dimension = str(question.get("dimension") or "")
    dim_weights = spec.get("dimensions") or {}
    gap_weights = spec.get("gap") or {}
    req_weights = spec.get("requirement") or {}
    weight = 1.0
    if isinstance(dim_weights, Mapping) and dimension in dim_weights:
        weight *= float(dim_weights[dimension])
    gap_label = question.get("gap_label")
    if gap_label and isinstance(gap_weights, Mapping) and str(gap_label) in gap_weights:
        weight *= float(gap_weights[str(gap_label)])
    priority = question.get("priority")
    if priority and isinstance(req_weights, Mapping) and str(priority) in req_weights:
        weight *= float(req_weights[str(priority)])
    return float(weight)

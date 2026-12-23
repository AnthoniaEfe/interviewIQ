"""Primary automatic metrics for question sets.

Serves: RO2, RO3 | Phase 0.7.

These functions are pure: they do not call a model or read experiment files.
Human ratings remain the primary evidence. Automatic scores are supporting
signals and must use the definitions in this module only.

*Relevance* is how well a question fits the candidate and job. The automatic
form is cosine similarity between a question embedding and a profile or
requirement embedding.

*Competency coverage* has three parts: the share of the five dimensions that
appear at least once, the L1 gap to the target budget, and normalised Shannon
entropy of the competency mix. *Shannon entropy* is high when questions are
spread across dimensions and low when they pile onto one dimension.

*Redundancy rate* is the share of question pairs whose cosine similarity is at
or above a stated threshold. Mean pairwise similarity is reported beside it.

*Overall preference* is a blind pairwise choice. Win rate is reported with ties
excluded and with ties counted as half-wins or as a separate share.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

DIMENSIONS = (
    "technical",
    "behavioural",
    "situational",
    "cultural_motivational",
    "role_specific",
)


class MetricError(ValueError):
    """Raised when a metric input is empty or malformed."""


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity between two vectors. Serves: RO3."""
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise MetricError("Cosine similarity needs two equal-length 1-D vectors.")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def validity_and_length(
    questions: Sequence[str],
    *,
    expected_n: int,
    max_words: int,
    status: str = "ok",
) -> dict[str, Any]:
    """Validity and length statistics for one question set. Serves: RO3."""
    texts = [str(item) for item in questions]
    lengths = [len(item.split()) for item in texts]
    empty = sum(1 for item in texts if not item.strip())
    over_limit = sum(1 for length in lengths if length > int(max_words))
    valid = (
        str(status) == "ok"
        and len(texts) == int(expected_n)
        and empty == 0
        and over_limit == 0
        and len(texts) > 0
    )
    if lengths:
        array = np.asarray(lengths, dtype=float)
        mean_words = float(array.mean())
        median_words = float(np.median(array))
        min_words = float(array.min())
        max_observed = float(array.max())
        total_words = int(array.sum())
    else:
        mean_words = median_words = min_words = max_observed = 0.0
        total_words = 0
    return {
        "valid": bool(valid),
        "n_questions": len(texts),
        "empty_questions": empty,
        "over_word_limit": over_limit,
        "mean_words": mean_words,
        "median_words": median_words,
        "min_words": min_words,
        "max_words": max_observed,
        "total_words": total_words,
    }


def pairwise_cosine(embeddings: Sequence[Sequence[float]]) -> np.ndarray:
    """Square cosine-similarity matrix for one question set."""
    matrix = np.asarray(embeddings, dtype=float)
    if matrix.ndim != 2:
        raise MetricError("Embeddings must be a 2-D matrix.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit = matrix / norms
    return unit @ unit.T


def score_question_set(
    questions: Sequence[str],
    labels: Sequence[str] | None,
    question_embeddings: Sequence[Sequence[float]] | None,
    jd_embedding: Sequence[float] | None,
    cv_embedding: Sequence[float] | None,
    *,
    target_budget: Mapping[str, float],
    taus: Sequence[float],
    expected_n: int,
    max_words: int,
    status: str = "ok",
) -> dict[str, Any]:
    """Score one question set without using the arm that produced it. Serves: RO2, RO3."""
    scores: dict[str, Any] = validity_and_length(
        questions, expected_n=expected_n, max_words=max_words, status=status
    )
    if labels is not None and len(labels) == len(questions) and labels:
        scores.update(competency_coverage(labels, target_budget))
    else:
        scores.update({"coverage_fraction": None, "l1_budget_deviation": None, "normalised_entropy": None})
    if question_embeddings is not None and len(question_embeddings) >= 2:
        similarity = pairwise_cosine(question_embeddings)
        scores["mean_pairwise_similarity"] = mean_pairwise_similarity(similarity)
        for tau in taus:
            scores[f"redundancy_tau_{float(tau):.1f}"] = redundancy_rate(similarity, float(tau))
    else:
        scores["mean_pairwise_similarity"] = None
        for tau in taus:
            scores[f"redundancy_tau_{float(tau):.1f}"] = None
    if question_embeddings is not None and len(question_embeddings) and jd_embedding is not None:
        scores["relevance_jd"] = automatic_relevance(question_embeddings, jd_embedding)
    else:
        scores["relevance_jd"] = None
    if question_embeddings is not None and len(question_embeddings) and cv_embedding is not None:
        scores["relevance_cv"] = automatic_relevance(question_embeddings, cv_embedding)
    else:
        scores["relevance_cv"] = None
    return scores


def mean_human_relevance(scores: Sequence[float]) -> float:
    """Mean Likert 1-5 relevance. Serves: RO3. Human score is primary."""
    values = [float(score) for score in scores]
    if not values:
        raise MetricError("Human relevance needs at least one score.")
    if any(score < 1.0 or score > 5.0 for score in values):
        raise MetricError("Human relevance scores must lie on the 1-5 Likert scale.")
    return float(sum(values) / len(values))


def automatic_relevance(
    question_embeddings: Sequence[Sequence[float]],
    target_embedding: Sequence[float],
) -> float:
    """Mean cosine similarity of questions to one profile/requirement vector."""
    if not question_embeddings:
        raise MetricError("Automatic relevance needs at least one question embedding.")
    scores = [cosine_similarity(embedding, target_embedding) for embedding in question_embeddings]
    return float(sum(scores) / len(scores))


def _counts(labels: Sequence[str], dimensions: Sequence[str]) -> dict[str, int]:
    unknown = sorted({label for label in labels if label not in dimensions})
    if unknown:
        raise MetricError(f"Unknown competency labels: {unknown}")
    counted = Counter(labels)
    return {dimension: int(counted.get(dimension, 0)) for dimension in dimensions}


def coverage_fraction(
    labels: Sequence[str],
    dimensions: Sequence[str] = DIMENSIONS,
) -> float:
    """Share of competency dimensions with at least one question. Serves: RO2, RO3."""
    if not dimensions:
        raise MetricError("Coverage needs a non-empty dimension list.")
    counts = _counts(labels, dimensions)
    present = sum(1 for dimension in dimensions if counts[dimension] > 0)
    return float(present / len(dimensions))


def l1_budget_deviation(
    labels: Sequence[str],
    target_budget: Mapping[str, float],
    dimensions: Sequence[str] = DIMENSIONS,
) -> float:
    """L1 distance between observed counts and the target budget. Serves: RO2, RO3."""
    missing = [dimension for dimension in dimensions if dimension not in target_budget]
    if missing:
        raise MetricError(f"Target budget is missing dimensions: {missing}")
    counts = _counts(labels, dimensions)
    return float(sum(abs(counts[dimension] - float(target_budget[dimension])) for dimension in dimensions))


def normalised_entropy(
    labels: Sequence[str],
    dimensions: Sequence[str] = DIMENSIONS,
) -> float:
    """Shannon entropy of the competency mix, divided by log(n_dimensions)."""
    if not labels:
        raise MetricError("Entropy needs at least one competency label.")
    if len(dimensions) < 2:
        raise MetricError("Normalised entropy needs at least two dimensions.")
    counts = _counts(labels, dimensions)
    total = float(len(labels))
    entropy = 0.0
    for dimension in dimensions:
        probability = counts[dimension] / total
        if probability > 0.0:
            entropy -= probability * float(np.log(probability))
    return float(entropy / float(np.log(len(dimensions))))


def competency_coverage(
    labels: Sequence[str],
    target_budget: Mapping[str, float],
    dimensions: Sequence[str] = DIMENSIONS,
) -> dict[str, float]:
    """Return the three coverage scores defined for RO2/RO3."""
    return {
        "coverage_fraction": coverage_fraction(labels, dimensions),
        "l1_budget_deviation": l1_budget_deviation(labels, target_budget, dimensions),
        "normalised_entropy": normalised_entropy(labels, dimensions),
    }


def _upper_triangle(similarity: np.ndarray) -> np.ndarray:
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise MetricError("Pairwise similarity must be a square matrix.")
    n = similarity.shape[0]
    if n < 2:
        raise MetricError("Redundancy needs at least two questions.")
    rows, cols = np.triu_indices(n, k=1)
    return similarity[rows, cols]


def redundancy_rate(similarity: Sequence[Sequence[float]], threshold: float) -> float:
    """Share of question pairs with cosine similarity >= threshold. Serves: RO2, RO3."""
    values = _upper_triangle(np.asarray(similarity, dtype=float))
    return float(np.mean(values >= float(threshold)))


def mean_pairwise_similarity(similarity: Sequence[Sequence[float]]) -> float:
    """Mean cosine similarity over unordered question pairs."""
    values = _upper_triangle(np.asarray(similarity, dtype=float))
    return float(np.mean(values))


def redundancy_report(
    similarity: Sequence[Sequence[float]],
    thresholds: Sequence[float],
    *,
    independent_threshold: float | None = None,
) -> dict[str, Any]:
    """Redundancy at several thresholds plus mean pairwise similarity."""
    report: dict[str, Any] = {
        "mean_pairwise_similarity": mean_pairwise_similarity(similarity),
        "rates": {str(threshold): redundancy_rate(similarity, threshold) for threshold in thresholds},
    }
    if independent_threshold is not None:
        report["independent_threshold"] = float(independent_threshold)
        report["independent_rate"] = redundancy_rate(similarity, independent_threshold)
    return report


def preference_win_rate(
    choices: Sequence[str],
    *,
    treatment_label: str = "treatment",
    baseline_label: str = "baseline",
    tie_label: str = "tie",
    exclude_ties: bool = True,
) -> float:
    """Treatment win rate. Serves: RO3.

    If ``exclude_ties`` is true, ties are dropped. If false, each tie counts as 0.5.
    """
    allowed = {treatment_label, baseline_label, tie_label}
    unknown = sorted({choice for choice in choices if choice not in allowed})
    if unknown:
        raise MetricError(f"Unknown preference labels: {unknown}")
    wins = sum(choice == treatment_label for choice in choices)
    ties = sum(choice == tie_label for choice in choices)
    decided = len(choices) - ties
    if exclude_ties:
        if decided == 0:
            raise MetricError("Win rate excluding ties needs at least one decided choice.")
        return float(wins / decided)
    if not choices:
        raise MetricError("Win rate including ties needs at least one choice.")
    return float((wins + 0.5 * ties) / len(choices))

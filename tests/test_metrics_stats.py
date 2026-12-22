"""Hand-built metric and statistic fixtures. No LLM calls."""

from __future__ import annotations

import numpy as np
import pytest

from qgen.evaluation.metrics import (
    DIMENSIONS,
    MetricError,
    automatic_relevance,
    competency_coverage,
    cosine_similarity,
    coverage_fraction,
    l1_budget_deviation,
    mean_human_relevance,
    mean_pairwise_similarity,
    normalised_entropy,
    preference_win_rate,
    redundancy_rate,
    redundancy_report,
)
from qgen.evaluation.stats import (
    StatsError,
    bootstrap_ci,
    cohens_d_paired,
    cohens_kappa,
    holm_bonferroni,
    paired_t_test,
    rank_biserial,
    student_t_two_tailed_p,
    wilcoxon_signed_rank,
)

BUDGET = {
    "technical": 3,
    "behavioural": 2,
    "situational": 2,
    "cultural_motivational": 1,
    "role_specific": 2,
}

# Known 3x3 cosine matrix: two similar questions and one orthogonal question.
SIMILARITY = [
    [1.0, 0.90, 0.10],
    [0.90, 1.0, 0.20],
    [0.10, 0.20, 1.0],
]


def test_cosine_and_relevance_fixtures() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert mean_human_relevance([5, 3, 4]) == pytest.approx(4.0)
    score = automatic_relevance([[1.0, 0.0], [0.0, 1.0]], [1.0, 0.0])
    assert score == pytest.approx(0.5)


def test_coverage_on_known_budget() -> None:
    labels = [
        "technical",
        "technical",
        "technical",
        "behavioural",
        "behavioural",
        "situational",
        "situational",
        "cultural_motivational",
        "role_specific",
        "role_specific",
    ]
    scores = competency_coverage(labels, BUDGET)
    assert scores["coverage_fraction"] == pytest.approx(1.0)
    assert scores["l1_budget_deviation"] == pytest.approx(0.0)
    assert coverage_fraction(["technical", "technical"]) == pytest.approx(0.2)
    assert l1_budget_deviation(["technical"] * 10, BUDGET) == pytest.approx(14.0)
    even = list(DIMENSIONS)
    assert normalised_entropy(even) == pytest.approx(1.0)
    assert normalised_entropy(["technical"] * 5) == pytest.approx(0.0)


def test_redundancy_on_known_similarity_matrix() -> None:
    assert redundancy_rate(SIMILARITY, 0.80) == pytest.approx(1 / 3)
    assert redundancy_rate(SIMILARITY, 0.15) == pytest.approx(2 / 3)
    assert mean_pairwise_similarity(SIMILARITY) == pytest.approx((0.90 + 0.10 + 0.20) / 3)
    report = redundancy_report(SIMILARITY, [0.80, 0.15], independent_threshold=0.75)
    assert report["independent_rate"] == pytest.approx(1 / 3)
    assert report["rates"]["0.8"] == pytest.approx(1 / 3)


def test_preference_win_rate() -> None:
    choices = ["treatment", "baseline", "tie", "treatment"]
    assert preference_win_rate(choices, exclude_ties=True) == pytest.approx(2 / 3)
    assert preference_win_rate(choices, exclude_ties=False) == pytest.approx(2.5 / 4)


def test_paired_stats_and_holm() -> None:
    left = [1.0, 2.0, 3.0, 4.0]
    right = [1.0, 1.0, 1.0, 1.0]
    t_result = paired_t_test(left, right)
    assert t_result["mean_diff"] == pytest.approx(1.5)
    assert cohens_d_paired(left, right) == pytest.approx(1.5 / np.std([0, 1, 2, 3], ddof=1))
    assert student_t_two_tailed_p(0.0, 10) == pytest.approx(1.0)
    assert student_t_two_tailed_p(2.228, 10) == pytest.approx(0.05, abs=0.002)
    wilcoxon = wilcoxon_signed_rank([3, 4, 5], [1, 1, 1])
    assert wilcoxon["w_plus"] == pytest.approx(6.0)
    assert rank_biserial([3, 4, 5], [1, 1, 1]) == pytest.approx(1.0)
    interval = bootstrap_ci([0.0, 1.0, 2.0, 3.0], n_draws=10_000, seed=42)
    assert interval["n_draws"] == 10_000
    assert interval["ci_low"] <= interval["estimate"] <= interval["ci_high"]
    with pytest.raises(StatsError, match="10,000"):
        bootstrap_ci([1.0, 2.0], n_draws=100)
    holm = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert holm[0]["reject"] is True
    assert holm[3]["reject"] is False
    assert cohens_kappa(["a", "a", "b"], ["a", "b", "b"]) == pytest.approx(0.4)
    with pytest.raises(MetricError):
        mean_human_relevance([])

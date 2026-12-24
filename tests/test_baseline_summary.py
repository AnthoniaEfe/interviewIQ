"""Phase 1.7 baseline summary fixtures. No API calls."""

from __future__ import annotations

import pytest

from qgen.evaluation.baseline_summary import describe, summarize_rows


def test_describe_bootstrap_is_seeded() -> None:
    first = describe([1.0, 2.0, 3.0, 4.0], n_draws=10_000, seed=42)
    second = describe([1.0, 2.0, 3.0, 4.0], n_draws=10_000, seed=42)
    assert first == second
    assert first["mean"] == pytest.approx(2.5)
    assert first["median"] == pytest.approx(2.5)
    assert first["ci_low"] <= first["mean"] <= first["ci_high"]


def test_paired_difference_is_instructed_minus_naive() -> None:
    rows = [
        {"pair_id": "p1", "arm": "baseline_naive", "tier": "strong", "primary_keyword_group": "data", "seniority": "junior", "relevance_jd": 0.2},
        {"pair_id": "p1", "arm": "baseline_instructed", "tier": "strong", "primary_keyword_group": "data", "seniority": "junior", "relevance_jd": 0.5},
        {"pair_id": "p2", "arm": "baseline_naive", "tier": "weak", "primary_keyword_group": "data", "seniority": "senior", "relevance_jd": 0.4},
        {"pair_id": "p2", "arm": "baseline_instructed", "tier": "weak", "primary_keyword_group": "data", "seniority": "senior", "relevance_jd": 0.4},
    ]
    summary = summarize_rows(rows, n_draws=10_000, seed=42)
    difference = next(
        row for row in summary
        if row["scope"] == "overall" and row["metric"] == "relevance_auto_jd" and row["comparison"] == "instructed_minus_naive"
    )
    assert difference["mean"] == pytest.approx(0.15)
    assert difference["n_pairs"] == 2
    assert {row["scope"] for row in summary} == {"overall", "tier", "primary_keyword_group", "seniority"}
    coverage = next(
        row for row in summary
        if row["scope"] == "overall" and row["metric"] == "coverage_fraction" and row["comparison"] == "baseline_naive"
    )
    assert coverage["n_pairs"] == 0
    assert coverage["mean"] is None

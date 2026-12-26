"""Phase 2.7 selectors. Hand-built embeddings and similarity only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qgen.diversity.budget import CompetencyBudget
from qgen.diversity.mmr import mmr_score
from qgen.diversity.select import MMR, CompetencyWeightedMMR, GreedyBudget, SelectionError
from qgen.diversity.tune import automatic_composite, build_grid, load_tune_config, require_dev_split
from qgen.evaluation.metrics import pairwise_cosine

# Tiny 2-D vectors. JD/CV sit on the first axis so relevance follows x.
JD = np.array([1.0, 0.0])
CV = np.array([1.0, 0.0])
VECTORS = {
    "t1": np.array([0.95, 0.05]),
    "t2": np.array([0.94, 0.06]),  # almost identical to t1
    "b1": np.array([0.40, 0.90]),
    "s1": np.array([0.50, 0.80]),
    "c1": np.array([0.45, 0.85]),
    "r1": np.array([0.55, 0.75]),
    "r2": np.array([0.52, 0.78]),
}


def _budget() -> CompetencyBudget:
    return CompetencyBudget.from_mapping(
        {
            "technical": 1,
            "behavioural": 1,
            "situational": 1,
            "cultural_motivational": 1,
            "role_specific": 1,
        },
        n_questions=5,
    )


def _pool() -> tuple[list[dict], dict[str, np.ndarray]]:
    rows = [
        {"question_id": "t1", "text": "Technical one?", "dimension": "technical"},
        {"question_id": "t2", "text": "Technical two?", "dimension": "technical"},
        {"question_id": "b1", "text": "Behavioural one?", "dimension": "behavioural"},
        {"question_id": "s1", "text": "Situational one?", "dimension": "situational"},
        {"question_id": "c1", "text": "Culture one?", "dimension": "cultural_motivational"},
        {"question_id": "r1", "text": "Role one?", "dimension": "role_specific"},
        {"question_id": "r2", "text": "Role two?", "dimension": "role_specific"},
    ]
    embeddings = {row["question_id"]: VECTORS[row["question_id"]] for row in rows}
    return rows, embeddings


def test_mmr_score_matches_hand_formula() -> None:
    assert mmr_score(relevance=0.8, max_similarity=0.5, lambda_=0.7, weight=1.0) == pytest.approx(
        0.7 * 0.8 - 0.3 * 0.5
    )


def test_mmr_uses_hand_built_similarity_to_avoid_near_duplicates() -> None:
    rows, embeddings = _pool()
    matrix = pairwise_cosine([VECTORS["t1"], VECTORS["t2"], VECTORS["b1"]])
    assert matrix[0, 1] > 0.99
    small = CompetencyBudget.from_mapping(
        {
            "technical": 1,
            "behavioural": 1,
            "situational": 1,
            "cultural_motivational": 0,
            "role_specific": 0,
        },
        n_questions=3,
    )
    result = MMR(0.3, enforce_budget=False).select(
        rows[:3],
        budget=small,
        embeddings=embeddings,
        jd_embedding=JD,
        cv_embedding=CV,
    )
    # With a low lambda, diversity dominates, so the near-duplicate t2 is not
    # taken immediately after t1 when a dissimilar behavioural item remains.
    selected_ids = [item["question_id"] for item in result.selected]
    assert selected_ids[0] == "t1"
    assert "t2" not in selected_ids[:2]
    assert any(entry["reason"] == "mmr_select" for entry in result.log)
    assert all("relevance" in entry and "reason" in entry for entry in result.log)


def test_quota_enforcement_fills_each_dimension_once() -> None:
    rows, embeddings = _pool()
    budget = _budget()
    for selector in (
        GreedyBudget(),
        MMR(0.7, enforce_budget=True),
        CompetencyWeightedMMR(0.7, weights={"dimensions": {d: 1.0 for d in budget.dimensions}}),
    ):
        result = selector.select(
            rows,
            budget=budget,
            embeddings=embeddings,
            jd_embedding=JD,
            cv_embedding=CV,
        )
        counts = {dimension: 0 for dimension in budget.dimensions}
        for item in result.selected:
            counts[item["dimension"]] += 1
        assert counts == budget.quotas
        assert len(result.selected) == 5
        rejected = [entry for entry in result.log if not entry["selected"]]
        assert rejected
        assert all(entry["reason"] in {"quota_full", "lower_mmr", "not_reached"} for entry in rejected)


def test_weighted_and_plain_mmr_diverge_on_constructed_example() -> None:
    rows = [
        {"question_id": "t1", "text": "Technical one?", "dimension": "technical"},
        {"question_id": "b1", "text": "Behavioural one?", "dimension": "behavioural"},
    ]
    embeddings = {"t1": VECTORS["t1"], "b1": VECTORS["b1"]}
    # N=1 with a technical quota of 1 would force both selectors to pick t1.
    # Use a one-question budget without forcing the unused dimensions by
    # selecting with enforce_budget False and n_questions patched via a
    # custom budget that still sums to 1: give the single slot to whichever
    # item wins when quotas are off.
    open_budget = CompetencyBudget.from_mapping(
        {
            "technical": 1,
            "behavioural": 1,
            "situational": 1,
            "cultural_motivational": 1,
            "role_specific": 1,
        },
        n_questions=5,
    )
    # Compare the first pick only, with quotas disabled and N effectively 1 by
    # using a budget whose n_questions is 1 and enforce_budget False.
    one = CompetencyBudget(
        quotas={dimension: 0 for dimension in open_budget.dimensions} | {"technical": 1},
        n_questions=1,
    )
    plain = MMR(0.7, enforce_budget=False).select(
        rows,
        budget=one,
        embeddings=embeddings,
        jd_embedding=JD,
        cv_embedding=CV,
    )
    weighted = CompetencyWeightedMMR(
        0.7,
        enforce_budget=False,
        weights={"dimensions": {"technical": 0.2, "behavioural": 2.0}},
    ).select(
        rows,
        budget=one,
        embeddings=embeddings,
        jd_embedding=JD,
        cv_embedding=CV,
    )
    assert plain.selected[0]["question_id"] == "t1"
    assert weighted.selected[0]["question_id"] == "b1"
    assert plain.selected[0]["question_id"] != weighted.selected[0]["question_id"]


def test_greedy_budget_requires_enough_candidates() -> None:
    rows, embeddings = _pool()
    with pytest.raises(SelectionError, match="selected"):
        GreedyBudget().select(
            rows[:3],
            budget=_budget(),
            embeddings=embeddings,
            jd_embedding=JD,
            cv_embedding=CV,
        )


def test_tuning_grid_and_composite_are_registered() -> None:
    root = Path(__file__).resolve().parents[1]
    tune = load_tune_config(root)
    grid = build_grid(tune)
    assert len(tune["priority_weight_sets"]) <= 4
    assert len(grid) == 1 + 5 + 5 * len(tune["priority_weight_sets"])
    score = automatic_composite(
        {
            "relevance_jd": 0.8,
            "relevance_cv": 0.6,
            "coverage_fraction": 1.0,
            "redundancy_tau_0.8": 0.2,
            "l1_budget_deviation": 0.0,
        },
        n_questions=10,
    )
    assert score == pytest.approx(0.7 + 1.0 - 0.2)
    with pytest.raises(SelectionError, match="development split"):
        require_dev_split("test")


def test_deterministic_tie_break_prefers_earlier_pool_index() -> None:
    rows = [
        {"question_id": "later", "text": "Later?", "dimension": "technical", "pool_index": 2},
        {"question_id": "earlier", "text": "Earlier?", "dimension": "technical", "pool_index": 1},
    ]
    vector = np.array([0.9, 0.1])
    embeddings = {"later": vector, "earlier": vector.copy()}
    one = CompetencyBudget.from_mapping(
        {
            "technical": 1,
            "behavioural": 0,
            "situational": 0,
            "cultural_motivational": 0,
            "role_specific": 0,
        },
        n_questions=1,
    )
    result = MMR(0.7, enforce_budget=True).select(
        rows,
        budget=one,
        embeddings=embeddings,
        jd_embedding=JD,
        cv_embedding=CV,
    )
    assert result.selected[0]["question_id"] == "earlier"

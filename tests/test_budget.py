"""Phase 2.5 competency budget. No LLM calls."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from qgen.diversity.budget import (
    BudgetError,
    CompetencyBudget,
    allocate,
    apply_budget,
    compliance_report,
)

ROOT = Path(__file__).resolve().parents[1]


def _budget(**overrides: int) -> CompetencyBudget:
    quotas = {
        "technical": 3,
        "behavioural": 2,
        "situational": 2,
        "cultural_motivational": 1,
        "role_specific": 2,
    }
    quotas.update(overrides)
    n_questions = sum(quotas.values()) if overrides else 10
    return CompetencyBudget.from_mapping(quotas, n_questions=n_questions)


def _item(dimension: str, index: int, score: float = 0.0) -> dict:
    return {
        "question_id": f"{dimension}-{index}",
        "text": f"{dimension} question {index}?",
        "dimension": dimension,
        "score": score,
    }


def _pool_exact() -> list[dict]:
    counts = {
        "technical": 3,
        "behavioural": 2,
        "situational": 2,
        "cultural_motivational": 1,
        "role_specific": 2,
    }
    rows = []
    for dimension, n in counts.items():
        for index in range(n):
            rows.append(_item(dimension, index, score=float(n - index)))
    return rows


def test_from_treatment_loads_validated_quotas() -> None:
    budget = CompetencyBudget.from_treatment(ROOT)
    assert budget.n_questions == 10
    assert budget.quotas == {
        "technical": 3,
        "behavioural": 2,
        "situational": 2,
        "cultural_motivational": 1,
        "role_specific": 2,
    }
    assert sum(budget.quotas.values()) == budget.n_questions
    assert budget.shortfall_order == ("regenerate", "borrow")


def test_allocate_returns_ranked_lists_per_dimension() -> None:
    budget = _budget()
    pool = [
        _item("technical", 0, score=0.1),
        _item("technical", 1, score=0.9),
        _item("behavioural", 0, score=0.4),
        _item("situational", 0),
        _item("cultural_motivational", 0),
        _item("role_specific", 0),
    ]
    grouped = allocate(pool, budget)
    assert list(grouped) == list(budget.dimensions)
    assert [item.question_id for item in grouped["technical"]] == [
        "technical-1",
        "technical-0",
    ]
    assert len(grouped["behavioural"]) == 1
    assert grouped["role_specific"][0].dimension == "role_specific"


def test_exact_quotas_are_filled_without_shortfall(tmp_path: Path) -> None:
    budget = _budget()
    log_path = tmp_path / "budget_shortfall.jsonl"
    fill = apply_budget(_pool_exact(), budget, log_path=log_path, pair_id="p1")
    assert fill.report["compliant"] is True
    assert fill.report["assigned_counts"] == budget.quotas
    assert fill.report["l1_deviation"] == 0
    assert fill.shortfalls == []
    assert not log_path.exists()
    assert len(fill.selected) == 10


def test_regenerate_fills_short_dimension_before_borrow() -> None:
    budget = _budget()
    pool = [item for item in _pool_exact() if item["dimension"] != "cultural_motivational"]
    pool.append(_item("technical", 9, score=0.99))
    calls: list[tuple[str, int]] = []

    def regenerate(dimension: str, needed: int) -> list[dict]:
        calls.append((dimension, needed))
        return [_item(dimension, 0, score=0.5)]

    fill = apply_budget(pool, budget, regenerate=regenerate, pair_id="p2")
    assert calls == [("cultural_motivational", 1)]
    assert fill.report["compliant"] is True
    assert fill.report["regenerated"] == 1
    assert fill.report["borrowed"] == 0
    assert fill.shortfalls == []
    cultural = [item for item in fill.selected if item.assigned_dimension == "cultural_motivational"]
    assert cultural[0].regenerated is True
    assert cultural[0].dimension == "cultural_motivational"


def test_borrow_best_leftover_when_regeneration_is_missing(tmp_path: Path) -> None:
    budget = _budget()
    pool = [item for item in _pool_exact() if item["dimension"] != "cultural_motivational"]
    pool.append(_item("technical", 8, score=0.2))
    pool.append(_item("role_specific", 8, score=0.8))
    log_path = tmp_path / "budget_shortfall.jsonl"
    fill = apply_budget(pool, budget, log_path=log_path, pair_id="p3")
    assert fill.report["compliant"] is True
    assert fill.report["borrowed"] == 1
    borrowed = [item for item in fill.selected if item.borrowed]
    assert len(borrowed) == 1
    assert borrowed[0].question_id == "role_specific-8"
    assert borrowed[0].assigned_dimension == "cultural_motivational"
    assert borrowed[0].dimension == "role_specific"
    assert fill.shortfalls[0]["event"] == "budget_shortfall"
    assert fill.shortfalls[0]["borrowed"] == ["role_specific-8"]
    logged = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(logged) == 1
    assert "budget_shortfall" in logged[0]


def test_failed_regeneration_falls_through_to_borrow() -> None:
    budget = _budget()
    pool = [item for item in _pool_exact() if item["dimension"] != "situational"]
    pool.append(_item("technical", 7, score=0.7))
    pool.append(_item("technical", 8, score=0.6))

    def regenerate(dimension: str, needed: int) -> list[dict]:
        raise RuntimeError("regenerator unavailable")

    fill = apply_budget(pool, budget, regenerate=regenerate)
    assert fill.report["compliant"] is True
    assert fill.report["borrowed"] == 2
    assert fill.shortfalls[0]["error"] == "RuntimeError: regenerator unavailable"
    assert fill.shortfalls[0]["remaining_shortfall"] == 0


def test_unfilled_shortfall_is_logged_when_no_leftovers_exist(tmp_path: Path) -> None:
    budget = _budget()
    pool = _pool_exact()[:-1]  # drop one role_specific question; no surplus remains
    log_path = tmp_path / "budget_shortfall.jsonl"
    fill = apply_budget(pool, budget, log_path=log_path, pair_id="p4")
    assert fill.report["compliant"] is False
    assert fill.report["shortfalls"]["role_specific"] == 1
    assert fill.shortfalls[0]["remaining_shortfall"] == 1
    assert fill.shortfalls[0]["borrowed"] == []
    assert log_path.is_file()


def test_invalid_budgets_are_rejected() -> None:
    with pytest.raises(BudgetError, match="missing behavioural"):
        CompetencyBudget.from_mapping(
            {
                "technical": 3,
                "situational": 2,
                "cultural_motivational": 2,
                "role_specific": 3,
            },
            n_questions=10,
        )
    with pytest.raises(BudgetError, match="sum to"):
        CompetencyBudget.from_mapping(
            {
                "technical": 3,
                "behavioural": 2,
                "situational": 2,
                "cultural_motivational": 1,
                "role_specific": 1,
            },
            n_questions=10,
        )
    with pytest.raises(BudgetError, match="non-negative"):
        CompetencyBudget.from_mapping(
            {
                "technical": -1,
                "behavioural": 3,
                "situational": 3,
                "cultural_motivational": 2,
                "role_specific": 3,
            },
            n_questions=10,
        )
    with pytest.raises(BudgetError, match="unknown dimensions"):
        CompetencyBudget.from_mapping(
            {
                "technical": 3,
                "behavioural": 2,
                "situational": 2,
                "cultural_motivational": 1,
                "role_specific": 2,
                "leadership": 0,
            },
            n_questions=10,
        )
    with pytest.raises(BudgetError, match="exactly"):
        CompetencyBudget.from_mapping(
            {
                "technical": 3,
                "behavioural": 2,
                "situational": 2,
                "cultural_motivational": 1,
                "role_specific": 2,
            },
            n_questions=10,
            dimensions=("technical", "behavioural"),
        )


def test_treatment_yaml_rejects_mismatched_n(tmp_path: Path) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "treatment.yaml").write_text(
        "generation_common: configs/generation_common.yaml\n"
        "competencies: configs/competencies.yaml\n"
        "budget_shortfall:\n  order: [regenerate, borrow]\n",
        encoding="utf-8",
    )
    (configs / "generation_common.yaml").write_text("n_questions: 10\n", encoding="utf-8")
    (configs / "competencies.yaml").write_text(
        yaml.safe_dump(
            {
                "dimensions": [
                    "technical",
                    "behavioural",
                    "situational",
                    "cultural_motivational",
                    "role_specific",
                ],
                "n_questions": 12,
                "budget": {
                    "technical": 3,
                    "behavioural": 2,
                    "situational": 2,
                    "cultural_motivational": 1,
                    "role_specific": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(BudgetError, match="does not match"):
        CompetencyBudget.from_treatment(tmp_path)


def test_allocate_rejects_unlabelled_questions() -> None:
    with pytest.raises(BudgetError, match="invalid dimension"):
        allocate([{"text": "No label?", "dimension": None}], _budget())


def test_compliance_report_counts_assigned_slots() -> None:
    budget = _budget()
    fill = apply_budget(_pool_exact(), budget)
    report = compliance_report(fill.selected, budget)
    assert report["compliant"] is True
    assert report["assigned_counts"]["technical"] == 3

"""Phase 2.3 gap evaluation helpers. Synthetic labels only; no network."""

from __future__ import annotations

import pandas as pd
import pytest

from qgen.gap.eval_gold import (
    GapEvalError,
    build_grid,
    gold_dev_pair_ids,
    load_selection_rule,
    require_dev_split,
    restrict_labels_to_pairs,
    score_predictions,
    select_gap_method,
)
from qgen.gap.eval_jobfit import compare_fit_scores, fit_score, require_jobfit_dev_split
from qgen.gap.matrix import GapMatrix, GapRow


def test_phase_23_refuses_test_gold_and_jobfit_test() -> None:
    with pytest.raises(GapEvalError, match="dev split only"):
        require_dev_split("test")
    with pytest.raises(GapEvalError, match="JobFit test"):
        require_jobfit_dev_split("test")


def test_gold_metrics_and_bootstrap_on_synthetic_labels() -> None:
    y_true = ["STRENGTH", "PARTIAL", "GAP", "GAP"]
    y_pred = ["STRENGTH", "GAP", "GAP", "PARTIAL"]
    pair_ids = ["p1", "p1", "p2", "p2"]
    report = score_predictions(y_true, y_pred, pair_ids, n_draws=10_000, seed=42)
    assert report["n_pairs"] == 2
    assert report["gap_recall"] == 0.5
    assert "macro_f1" in report
    assert report["overfitting_risk"] is True
    assert report["ci_width"] >= 0.0
    assert report["confusion_matrix"]["GAP"]["GAP"] == 1


def test_grid_stays_within_thirty_configs() -> None:
    grid = build_grid({"eval": {"max_grid_configs": 30}})
    assert 1 <= len(grid) <= 30
    assert any(cell["method"] == "lexical" and cell["lexical.variant"] == "bm25" for cell in grid)
    assert any(cell["method"] == "hybrid" for cell in grid)
    assert any(
        cell["method"] == "lexical" and cell.get("lexical.strength_threshold") == 0.75
        for cell in grid
    )
    assert any(
        cell["method"] == "embedding" and cell.get("embedding.strength_threshold") == 0.82
        for cell in grid
    )


def test_preregistration_selection_rule_loads() -> None:
    from pathlib import Path

    from qgen.gap.eval_gold import load_selection_rule

    rule = load_selection_rule(Path(__file__).resolve().parents[1])
    assert rule["primary"] == "macro_f1"
    assert rule["tie_break"][0] == "gap_recall"


def test_fit_score_and_jobfit_comparison() -> None:
    matrix = GapMatrix(
        pair_id="j1",
        method="lexical",
        llm_call_share=0.0,
        rows=[
            GapRow(
                pair_id="j1",
                requirement_id="r1",
                requirement_text="Python",
                label="STRENGTH",
                score=1.0,
                evidence="Python",
                method="lexical",
                decided_by="lexical",
            ),
            GapRow(
                pair_id="j1",
                requirement_id="r2",
                requirement_text="Java",
                label="GAP",
                score=0.0,
                evidence="Python",
                method="lexical",
                decided_by="lexical",
            ),
        ],
    )
    assert fit_score(matrix) == 0.5
    labels = pd.DataFrame(
        [
            {
                "cv_id": "cv-a",
                "skills_match_norm": 0.5,
                "experience_level_match_norm": 0.4,
                "overall_fit_norm": 0.6,
            },
            {
                "cv_id": "cv-b",
                "skills_match_norm": 0.2,
                "experience_level_match_norm": 0.1,
                "overall_fit_norm": 0.3,
            },
        ]
    )
    report = compare_fit_scores([0.5, 0.2], labels, n_draws=10_000, seed=42)
    assert report["n_cvs"] == 2
    assert report["skills_match_norm"]["mae"] == 0.0


def test_selection_rule_and_dev_gold_label_filter(tmp_path) -> None:
    with pytest.raises(GapEvalError, match="preregistration"):
        load_selection_rule(tmp_path)
    labels = pd.DataFrame(
        [
            {"pair_id": "d1", "requirement_id": "r1", "label": "GAP"},
            {"pair_id": "t1", "requirement_id": "r2", "label": "STRENGTH"},
        ]
    )
    filtered = restrict_labels_to_pairs(labels, ["d1"])
    assert list(filtered["pair_id"]) == ["d1"]
    winner = select_gap_method(
        [
            {"method": "lexical", "macro_f1": 0.4, "gap_recall": 0.5, "llm_call_share": 0.0, "cost_usd": 0.0},
            {"method": "hybrid", "macro_f1": 0.5, "gap_recall": 0.4, "llm_call_share": 0.2, "cost_usd": 0.1},
        ],
        {"primary": "macro_f1", "maximize": True, "tie_break": ["gap_recall", "-llm_call_share"]},
    )
    assert winner["method"] == "hybrid"


def test_gold_dev_pair_ids_use_dev_gold_only() -> None:
    pairs = pd.DataFrame(
        [
            {"pair_id": "d1", "split": "dev", "gold": True},
            {"pair_id": "d2", "split": "dev", "gold": False},
            {"pair_id": "t1", "split": "test", "gold": True},
        ]
    )
    assert gold_dev_pair_ids(pairs) == ["d1"]

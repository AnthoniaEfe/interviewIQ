"""Phase 1.6 judge fixtures. No API calls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qgen.evaluation.judge_sets import (
    load_judge_config,
    map_judge_scores,
    plan_judge_calls,
    present_questions,
    select_stability_sets,
    shuffle_sets,
    stability_agreement,
)

ROOT = Path(__file__).resolve().parents[1]


def _set(pair_id: str, arm: str) -> dict:
    return {
        "pair_id": pair_id,
        "arm": arm,
        "repeat_id": 1,
        "status": "ok",
        "questions": [f"Question {index}?" for index in range(10)],
    }


def test_judge_prompt_is_blind_and_strict() -> None:
    cfg = load_judge_config(ROOT)
    prompt = cfg["prompt"]
    assert "baseline" not in prompt.casefold()
    assert "coverage" not in prompt.casefold()
    assert "redundancy" in prompt
    assert cfg["temperature"] == 0.0


def test_question_order_is_randomised_and_mapped_back() -> None:
    question_set = _set("p1", "baseline_naive")
    presented = present_questions(question_set, order_seed=42, judge_repeat_id=1)
    again = present_questions(question_set, order_seed=42, judge_repeat_id=1)
    assert [item["id"] for item in presented] == [item["id"] for item in again]
    assert [item["question_index"] for item in presented] != list(range(10))
    parsed = {
        "items": [{"id": item["id"], "relevance": item["question_index"] % 5 + 1} for item in presented],
        "redundancy": 2,
    }
    mapped = map_judge_scores({"presented": presented}, parsed)
    assert [row["question_index"] for row in mapped] == list(range(10))
    assert [row["relevance"] for row in mapped] == [index % 5 + 1 for index in range(10)]
    pairs = {"p1": {"cv_text_llm": "cv", "jd_text_llm": "jd"}}
    planned = plan_judge_calls([question_set], pairs, prompt=cfg_prompt(), order_seed=42, judge_repeat_id=1)
    sent = json.dumps(planned[0]["messages"])
    assert "baseline_naive" not in sent


def cfg_prompt() -> str:
    return load_judge_config(ROOT)["prompt"]


def test_stability_subset_and_agreement() -> None:
    sets = [_set(f"p{index}", arm) for index in range(25) for arm in ("baseline_naive", "baseline_instructed")]
    shuffled = shuffle_sets(sets, seed=42)
    assert len(shuffled) == 50
    subset = select_stability_sets(sets, per_arm=20, seed=42)
    assert len(subset) == 40
    first = [
        {"pair_id": "p1", "arm": "a", "generation_repeat_id": 1, "question_index": 0, "status": "ok", "relevance": 3, "set_redundancy": 2},
        {"pair_id": "p1", "arm": "a", "generation_repeat_id": 1, "question_index": 1, "status": "ok", "relevance": 5, "set_redundancy": 2},
        {"pair_id": "p2", "arm": "a", "generation_repeat_id": 1, "question_index": 0, "status": "ok", "relevance": 1, "set_redundancy": 4},
    ]
    agreement = stability_agreement(first, first)
    assert agreement["relevance_spearman"] == pytest.approx(1.0)
    assert agreement["relevance_weighted_kappa"] == pytest.approx(1.0)
    assert agreement["redundancy_weighted_kappa"] == pytest.approx(1.0)

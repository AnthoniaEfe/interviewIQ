"""Competency budget, classifier batching, and score fixtures. LLM is mocked."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from qgen.evaluation.competency import (
    CompetencyClassifier,
    CompetencyError,
    classifier_scores,
    load_competency_config,
    randomise_question_order,
    validate_budget,
)
from qgen.evaluation.metrics import DIMENSIONS

ROOT = Path(__file__).resolve().parents[1]


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def complete(self, role, messages, schema, **overrides):
        self.calls.append({"role": role, "messages": messages, "overrides": overrides})
        payload = messages[1]["content"]
        # Recover ids from the JSON blob after the Questions: marker.
        blob = payload.split("Questions:", 1)[1].strip()
        import json

        items = json.loads(blob)
        return SimpleNamespace(
            dry_run=False,
            parsed={"items": [{"id": item["id"], "competency": "technical"} for item in items]},
            prompt_hash="call-hash",
        )


def test_classifier_prompt_names_required_json_fields() -> None:
    config = load_competency_config(ROOT)
    prompt_path = ROOT / str(config["classifier"]["prompt"])
    assert prompt_path.name == "classify_competency_v2.md"
    prompt = prompt_path.read_text(encoding="utf-8")
    assert '"items"' in prompt
    assert '"id"' in prompt
    assert '"competency"' in prompt


def test_budget_config_loads_and_rejects_bad_sum() -> None:
    config = load_competency_config(ROOT)
    assert tuple(config["dimensions"]) == DIMENSIONS
    with pytest.raises(CompetencyError, match="sum"):
        validate_budget({dimension: 1 for dimension in DIMENSIONS}, n_questions=10)


def test_question_order_is_seeded() -> None:
    questions = [{"id": f"q{i}", "text": f"text {i}"} for i in range(6)]
    first = [item["id"] for item in randomise_question_order(questions, seed=42)]
    second = [item["id"] for item in randomise_question_order(questions, seed=42)]
    other = [item["id"] for item in randomise_question_order(questions, seed=7)]
    assert first == second
    assert first != other


def test_classifier_batches_and_keeps_original_order() -> None:
    questions = [
        {"id": "q1", "text": "Write a Python function.", "pair_id": "p1"},
        {"id": "q2", "text": "Tell me about a conflict.", "pair_id": "p1"},
        {"id": "q3", "text": "Why this company?", "pair_id": "p1"},
    ]
    client = FakeClient()
    classifier = CompetencyClassifier(
        client,  # type: ignore[arg-type]
        prompt_template="Job description:\n{{jd_text}}\n\nQuestions:\n{{questions_json}}\n",
        prompt_hash="file-hash",
        batch_size=2,
        seed=42,
        temperature=0.0,
    )
    labelled = classifier.classify(questions, jd_text="Python developer")
    assert [row["id"] for row in labelled] == ["q1", "q2", "q3"]
    assert all(row["competency"] == "technical" for row in labelled)
    assert client.calls[0]["role"] == "classifier"
    assert client.calls[0]["overrides"]["temperature"] == 0.0
    assert len(client.calls) == 2


def test_classifier_scores_known_labels() -> None:
    y_true = ["technical", "behavioural", "situational", "technical"]
    y_pred = ["technical", "behavioural", "technical", "technical"]
    scores = classifier_scores(y_true, y_pred)
    assert scores["accuracy"] == pytest.approx(0.75)
    assert scores["confusion_matrix"]["situational"]["technical"] == 1
    assert 0.0 <= scores["macro_f1"] <= 1.0
    assert scores["n"] == 4

"""Phase 1.5 scoring fixtures. No API calls."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from qgen.evaluation.metrics import score_question_set, validity_and_length
from qgen.evaluation.score_sets import (
    load_metrics_config,
    load_sets,
    opaque_question_id,
    plan_classifier_batches,
    score_sets,
    write_metrics,
)
from qgen.evaluation.competency import CompetencyClassifier

ROOT = Path(__file__).resolve().parents[1]
BUDGET = {
    "technical": 3,
    "behavioural": 2,
    "situational": 2,
    "cultural_motivational": 1,
    "role_specific": 2,
}


def test_validity_and_set_metrics_on_fixtures() -> None:
    questions = ["How do you design a service?", "Tell me about a conflict."]
    stats = validity_and_length(questions, expected_n=2, max_words=40)
    assert stats["valid"] is True
    assert stats["n_questions"] == 2
    invalid = validity_and_length(["", "ok"], expected_n=2, max_words=40)
    assert invalid["valid"] is False
    embeddings = [[1.0, 0.0], [1.0, 0.0]]
    scored = score_question_set(
        questions,
        ["technical", "behavioural"],
        embeddings,
        [1.0, 0.0],
        [0.0, 1.0],
        target_budget={"technical": 1, "behavioural": 1, "situational": 0, "cultural_motivational": 0, "role_specific": 0},
        taus=(0.6, 0.7, 0.8, 0.9),
        expected_n=2,
        max_words=40,
    )
    assert scored["coverage_fraction"] == pytest.approx(0.4)
    assert scored["l1_budget_deviation"] == pytest.approx(0.0)
    assert scored["redundancy_tau_0.6"] == pytest.approx(1.0)
    assert scored["mean_pairwise_similarity"] == pytest.approx(1.0)
    assert scored["relevance_jd"] == pytest.approx(1.0)
    assert scored["relevance_cv"] == pytest.approx(0.0)


def test_scorer_on_tiny_fake_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "fake-run"
    run_dir.mkdir()
    sets = [
        {"pair_id": "p1", "arm": "arm_a", "repeat_id": 1, "status": "ok", "questions": ["alpha beta", "gamma delta"]},
        {"pair_id": "p1", "arm": "arm_b", "repeat_id": 2, "status": "ok", "questions": ["alpha beta", "epsilon zeta"]},
    ]
    (run_dir / "all_sets.jsonl").write_text("".join(json.dumps(row) + "\n" for row in sets), encoding="utf-8")
    loaded = load_sets(run_dir)
    pairs = {"p1": {"pair_id": "p1", "jd_text_llm": "job", "cv_text_llm": "cv"}}
    classifier = CompetencyClassifier(
        client=None,  # type: ignore[arg-type]
        prompt_template="JD {{jd_text}}\n{{questions_json}}",
        prompt_hash="abc",
        batch_size=2,
        seed=42,
        temperature=0.0,
    )
    batches = plan_classifier_batches(loaded, pairs, classifier)
    assert len(batches) == 2
    sent = json.dumps([batch["messages"] for batch in batches])
    assert "arm_a" not in sent and "arm_b" not in sent
    labels = {}
    for row in loaded:
        for index, _ in enumerate(row["questions"]):
            labels[opaque_question_id(row, index)] = {"competency": "technical"}

    def embed(texts):
        return np.array([[float(len(text)), 1.0] for text in texts])

    config = load_metrics_config(ROOT)
    config = dict(config)
    config["n_questions"] = 2
    scored = score_sets(loaded, pairs, labels, embed=embed, metrics_config=config)
    out = tmp_path / "analysis" / "metrics_per_set.csv"
    write_metrics(out, scored, config["redundancy_taus"])
    with out.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {(row["pair_id"], row["repeat_id"], row["arm"]) for row in rows} == {("p1", "1", "arm_a"), ("p1", "2", "arm_b")}
    assert rows[0]["valid"] == "true"
    assert rows[0]["coverage_fraction"] != "TBD"
    assert rows[0]["relevance_jd"] != "TBD"
    assert "redundancy_tau_0.9" in rows[0]


def test_classifier_batches_are_blind_and_use_temperature_zero(tmp_path: Path) -> None:
    from qgen.evaluation.score_sets import classify_batches
    from qgen.llm.cache import LLMCache
    from qgen.llm.client import LLMClient, RunContext
    from qgen.config import load_config
    from tests.conftest import FakeProvider, write_project

    root = write_project(tmp_path)
    sets = [
        {"pair_id": "p1", "arm": "baseline_naive", "repeat_id": 1, "status": "ok", "questions": ["alpha", "beta"]},
        {"pair_id": "p1", "arm": "baseline_instructed", "repeat_id": 2, "status": "ok", "questions": ["gamma"]},
    ]
    pairs = {"p1": {"pair_id": "p1", "jd_text_llm": "job", "cv_text_llm": "cv"}}
    ids = [opaque_question_id(row, index) for row in sets for index, _ in enumerate(row["questions"])]
    reply = json.dumps({"items": [{"id": item, "competency": "technical"} for item in ids]})
    provider = FakeProvider([reply, reply])
    config = load_config(root)
    run = RunContext("score-test", "p1", "classifier", "classifier", experiments_dir=config.experiments_dir)
    client = LLMClient(run, config=config, providers={"glm": provider}, cache=LLMCache(root / ".cache" / "llm"))
    classifier = CompetencyClassifier(
        client,
        prompt_template="JD {{jd_text}}\n{{questions_json}}",
        prompt_hash="abc",
        batch_size=8,
        seed=42,
        temperature=0.0,
    )
    batches = plan_classifier_batches(sets, pairs, classifier)
    labels = classify_batches(classifier, batches, concurrency=1)
    assert set(labels) == set(ids)
    assert provider.calls[0]["temperature"] == 0.0
    sent = json.dumps(provider.calls[0]["messages"])
    assert "baseline_naive" not in sent and "baseline_instructed" not in sent


def test_classifier_retries_when_a_question_id_is_missing(tmp_path: Path) -> None:
    from qgen.evaluation.score_sets import classify_batches
    from qgen.llm.cache import LLMCache
    from qgen.llm.client import LLMClient, RunContext
    from qgen.config import load_config
    from tests.conftest import FakeProvider, write_project

    root = write_project(tmp_path)
    sets = [{"pair_id": "p1", "arm": "baseline_naive", "repeat_id": 1, "status": "ok", "questions": ["alpha", "beta"]}]
    pairs = {"p1": {"pair_id": "p1", "jd_text_llm": "job", "cv_text_llm": "cv"}}
    ids = [opaque_question_id(sets[0], index) for index, _ in enumerate(sets[0]["questions"])]
    incomplete = json.dumps({"items": [{"id": ids[0], "competency": "technical"}, {"id": "q-wrong", "competency": "behavioural"}]})
    complete = json.dumps({"items": [{"id": item, "competency": "technical"} for item in ids]})
    provider = FakeProvider([incomplete, complete])
    config = load_config(root)
    run = RunContext("score-retry", "p1", "classifier", "classifier", experiments_dir=config.experiments_dir)
    client = LLMClient(run, config=config, providers={"glm": provider}, cache=LLMCache(root / ".cache" / "llm"))
    classifier = CompetencyClassifier(
        client,
        prompt_template="JD {{jd_text}}\n{{questions_json}}",
        prompt_hash="abc",
        batch_size=8,
        seed=42,
        temperature=0.0,
    )
    labels = classify_batches(classifier, plan_classifier_batches(sets, pairs, classifier), concurrency=1)
    assert set(labels) == set(ids)
    assert len(provider.calls) == 2


def test_scorer_leaves_coverage_unset_without_labels(tmp_path: Path) -> None:
    sets = [{"pair_id": "p1", "arm": "arm_a", "repeat_id": 1, "status": "ok", "questions": ["alpha", "beta"]}]
    pairs = {"p1": {"pair_id": "p1", "jd_text_llm": "job", "cv_text_llm": "cv"}}

    def embed(texts):
        return np.ones((len(texts), 2))

    scored = score_sets(sets, pairs, {}, embed=embed, metrics_config=load_metrics_config(ROOT))
    assert scored[0]["coverage_fraction"] is None
    assert scored[0]["relevance_cv"] is not None

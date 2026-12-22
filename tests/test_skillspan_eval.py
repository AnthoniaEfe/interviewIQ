"""Skill extraction interface, metrics, and hybrid merge tests. No live LLM."""

from __future__ import annotations

from pathlib import Path

from qgen.evaluation.skillspan_eval import bootstrap_ci, score_sentences
from qgen.data.annotations import load_extraction_config
from qgen.extraction.hybrid import HybridExtractor
from qgen.extraction.lexical import LexicalExtractor
from qgen.extraction.llm_extractor import spans_from_prediction
from qgen.extraction.ner import NerExtractor, bio_tags_to_spans
from qgen.extraction.schema import Span


SENTENCE = {
    "id": "dev-1",
    "text": "Need strong communication skills and Python",
    "tokens": ["Need", "strong", "communication", "skills", "and", "Python"],
    "spans": [
        {"start": 5, "end": 32, "text": "strong communication skills", "type": "SKILL"},
        {"start": 37, "end": 43, "text": "Python", "type": "KNOWLEDGE"},
    ],
}


def test_lexical_matches_train_phrases_only() -> None:
    extractor = LexicalExtractor({"python": "KNOWLEDGE", "communication skills": "SKILL"})
    predicted = extractor.extract([SENTENCE])[0]
    texts = {(span.text, span.type) for span in predicted}
    assert ("Python", "KNOWLEDGE") in texts
    assert ("communication skills", "SKILL") in texts
    assert all(span.text != "Need" for span in predicted)


def test_strict_and_relaxed_f1() -> None:
    gold_pred = [
        Span("strong communication skills", 5, 32, "SKILL"),
        Span("Python", 37, 43, "KNOWLEDGE"),
    ]
    perfect = score_sentences([SENTENCE], [gold_pred])["metrics"]
    assert perfect["strict_overall"]["f1"] == 1.0
    partial = [Span("communication skills", 12, 32, "SKILL")]
    scored = score_sentences([SENTENCE], [partial])["metrics"]
    assert scored["strict_overall"]["f1"] == 0.0
    assert scored["relaxed_SKILL"]["recall"] == 1.0
    assert scored["token_KNOWLEDGE"]["f1"] == 0.0


def test_bootstrap_ci_contains_point_estimate() -> None:
    pred = [
        Span("strong communication skills", 5, 32, "SKILL"),
        Span("Python", 37, 43, "KNOWLEDGE"),
    ]
    intervals = bootstrap_ci([SENTENCE, SENTENCE], [pred, pred], n_boot=50, seed=42)
    row = intervals["strict_overall"]
    assert row["ci_low"] <= row["f1"] <= row["ci_high"]


def test_hybrid_unions_and_llm_offset_recovery() -> None:
    class Fixed:
        def __init__(self, name: str, spans: list[Span]) -> None:
            self.name = name
            self._spans = spans

        def extract(self, sentences):
            return [list(self._spans) for _ in sentences]

    hybrid = HybridExtractor(
        [
            Fixed("a", [Span("Python", 37, 43, "KNOWLEDGE")]),
            Fixed("b", [Span("communication skills", 12, 32, "SKILL")]),
        ]
    )
    merged = hybrid.extract([SENTENCE])[0]
    assert {(span.text, span.type) for span in merged} == {
        ("Python", "KNOWLEDGE"),
        ("communication skills", "SKILL"),
    }
    recovered = spans_from_prediction(SENTENCE, [{"text": "python", "type": "KNOWLEDGE"}])
    assert recovered[0].text == "Python"
    bio = bio_tags_to_spans("Python Java", [(0, 6), (7, 11)], ["B", "O"], "KNOWLEDGE")
    assert bio[0].text == "Python"


def test_single_task_ner_names() -> None:
    skill = NerExtractor(tasks=("skill",), name="skill_ner")
    knowledge = NerExtractor(tasks=("knowledge",), name="knowledge_ner")
    both = NerExtractor()
    assert skill.tasks == ("skill",)
    assert knowledge.tasks == ("knowledge",)
    assert both.tasks == ("skill", "knowledge")
    assert skill.name == "skill_ner"
    assert knowledge.name == "knowledge_ner"
    assert both.name == "ner"


def test_jobbert_hybrid_unions_mocked_heads() -> None:
    class Fixed:
        def __init__(self, name: str, spans: list[Span]) -> None:
            self.name = name
            self._spans = spans

        def extract(self, sentences):
            return [list(self._spans) for _ in sentences]

    hybrid = HybridExtractor(
        [
            Fixed("skill_ner", [Span("communication skills", 12, 32, "SKILL")]),
            Fixed("knowledge_ner", [Span("Python", 37, 43, "KNOWLEDGE")]),
        ]
    )
    merged = hybrid.extract([SENTENCE])[0]
    assert {(span.text, span.type) for span in merged} == {
        ("communication skills", "SKILL"),
        ("Python", "KNOWLEDGE"),
    }


def test_extraction_config_records_jobbert_hybrid() -> None:
    config = load_extraction_config(Path(__file__).resolve().parents[1])
    assert config["chosen_extractor"] == "hybrid"
    assert config["skill_model"] == "jjzha/jobbert_skill_extraction"
    assert config["knowledge_model"] == "jjzha/jobbert_knowledge_extraction"
    assert config["hybrid_components"] == ["skill_ner", "knowledge_ner"]

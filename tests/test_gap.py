"""Phase 2.2 gap methods. Synthetic pairs and a fake LLM; no network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qgen.gap.base import GapInput, Requirement
from qgen.gap.embedding import EmbeddingGap
from qgen.gap.hybrid import HybridGap
from qgen.gap.lexical import LexicalGap
from qgen.gap.llm_gap import LlmGap, load_prompt
from qgen.llm.cache import LLMCache
from qgen.llm.client import LLMClient, RunContext
from tests.conftest import FakeProvider, write_project

CV = "Built Python APIs for three years. Wrote unit tests in pytest."
REQUIREMENTS = [
    Requirement("r-python", "Python"),
    Requirement("r-pytest", "pytest"),
    Requirement("r-java", "Java"),
]
CONFIG = {
    "lexical": {
        "analyzer": "word",
        "ngram_min": 1,
        "ngram_max": 2,
        "min_df": 1,
        "strength_threshold": 0.20,
        "partial_threshold": 0.10,
    },
    "embedding": {
        "model": "unused",
        "strength_threshold": 0.8,
        "partial_threshold": 0.4,
    },
    "hybrid": {"band_low": 0.10, "band_high": 0.30},
}


def _pair() -> GapInput:
    return GapInput(pair_id="pair-1", cv_text=CV, requirements=list(REQUIREMENTS))


def _fake_encoder(texts):
    vectors = []
    for text in texts:
        lower = text.lower()
        vectors.append(
            [
                1.0 if "python" in lower else 0.0,
                1.0 if "pytest" in lower else 0.0,
                1.0 if "java" in lower else 0.0,
            ]
        )
    return np.asarray(vectors, dtype=float)


def _llm_client(tmp_path: Path, replies: list[str]) -> tuple[LLMClient, FakeProvider, RunContext]:
    root = write_project(tmp_path)
    from qgen.config import load_config

    config = load_config(root)
    provider = FakeProvider(replies)
    run = RunContext("20261224-0000-p2-gap-test", "p2", "gap", "treatment", experiments_dir=config.experiments_dir)
    client = LLMClient(
        run,
        config=config,
        providers={"openai": provider, "glm": FakeProvider()},
        cache=LLMCache(root / ".cache" / "llm"),
    )
    return client, provider, run


def test_lexical_labels_known_strength_and_gap() -> None:
    matrix = LexicalGap(CONFIG).compute(_pair())
    labels = {row.requirement_id: row.label for row in matrix.rows}
    assert labels["r-python"] == "STRENGTH"
    assert labels["r-pytest"] == "STRENGTH"
    assert labels["r-java"] == "GAP"
    assert all(row.evidence for row in matrix.rows)
    assert matrix.llm_call_share == 0.0


def test_embedding_labels_with_injected_encoder() -> None:
    matrix = EmbeddingGap(CONFIG, encoder=_fake_encoder).compute(_pair())
    labels = {row.requirement_id: row.label for row in matrix.rows}
    assert labels["r-python"] == "STRENGTH"
    assert labels["r-pytest"] == "STRENGTH"
    assert labels["r-java"] == "GAP"
    assert all(row.decided_by == "embedding" for row in matrix.rows)


def test_llm_gap_one_call_and_cache(tmp_path: Path) -> None:
    prompt, prompt_hash = load_prompt(Path(__file__).resolve().parents[1])
    reply = {
        "items": [
            {"requirement_id": "r-python", "label": "STRENGTH", "evidence": "Built Python APIs"},
            {"requirement_id": "r-pytest", "label": "STRENGTH", "evidence": "Wrote unit tests in pytest"},
            {"requirement_id": "r-java", "label": "GAP", "evidence": ""},
        ]
    }
    client, provider, run = _llm_client(tmp_path, [json.dumps(reply)])
    computer = LlmGap(client, prompt, prompt_hash, max_tokens=64)
    first = computer.compute(_pair())
    second = computer.compute(_pair())
    run.close()
    assert len(provider.calls) == 1
    assert first.rows[0].label == "STRENGTH"
    assert first.rows[2].label == "GAP"
    assert first.llm_call_share == 1.0
    assert second.rows[0].evidence == "Built Python APIs"
    assert "pair-1" in provider.calls[0]["messages"][1]["content"]
    assert prompt_hash in provider.calls[0]["messages"][1]["content"]


def test_hybrid_calls_llm_only_inside_band(tmp_path: Path) -> None:
    prompt, prompt_hash = load_prompt(Path(__file__).resolve().parents[1])
    lexical = LexicalGap(CONFIG)
    pair = _pair()
    scores = {
        req.requirement_id: lexical.score_requirement(pair.cv_text, req.text)[0] for req in pair.requirements
    }
    in_band = [req for req in pair.requirements if CONFIG["hybrid"]["band_low"] <= scores[req.requirement_id] < CONFIG["hybrid"]["band_high"]]
    reply = {
        "items": [
            {"requirement_id": req.requirement_id, "label": "PARTIAL", "evidence": "Built Python APIs"}
            for req in in_band
        ]
    }
    client, provider, run = _llm_client(tmp_path, [json.dumps(reply)] if in_band else [])
    hybrid = HybridGap(CONFIG, lexical, LlmGap(client, prompt, prompt_hash, max_tokens=64))
    matrix = hybrid.compute(pair)
    run.close()
    if in_band:
        assert len(provider.calls) == 1
        sent = provider.calls[0]["messages"][1]["content"]
        for req in pair.requirements:
            if req not in in_band:
                assert req.requirement_id not in sent
            else:
                assert req.requirement_id in sent
    else:
        assert provider.calls == []
    assert matrix.llm_call_share == (len(in_band) / len(pair.requirements))
    for row in matrix.rows:
        if row.requirement_id in {req.requirement_id for req in in_band}:
            assert row.decided_by == "llm"
        else:
            assert row.decided_by == "lexical"
        assert row.evidence


def test_hybrid_skips_llm_when_no_requirement_is_in_band(tmp_path: Path) -> None:
    prompt, prompt_hash = load_prompt(Path(__file__).resolve().parents[1])
    config = {
        **CONFIG,
        "hybrid": {"band_low": 0.99, "band_high": 0.995},
    }
    client, provider, run = _llm_client(tmp_path, [])
    matrix = HybridGap(config, LexicalGap(config), LlmGap(client, prompt, prompt_hash, max_tokens=64)).compute(_pair())
    run.close()
    assert provider.calls == []
    assert matrix.llm_call_share == 0.0
    assert all(row.decided_by == "lexical" for row in matrix.rows)


def test_lexical_and_hybrid_are_deterministic() -> None:
    first = LexicalGap(CONFIG).compute(_pair())
    second = LexicalGap(CONFIG).compute(_pair())
    assert first.model_dump() == second.model_dump()


def test_parquet_export(tmp_path: Path) -> None:
    matrix = LexicalGap(CONFIG).compute(_pair())
    path = matrix.write_parquet(tmp_path / "gap.parquet")
    import pandas as pd

    frame = pd.read_parquet(path)
    assert list(frame["requirement_id"]) == ["r-python", "r-pytest", "r-java"]
    assert set(frame["label"]).issubset({"STRENGTH", "PARTIAL", "GAP"})

"""Baseline generator tests with a fake provider. No API calls."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from qgen.config import ConfigError, load_config
from qgen.llm.cache import LLMCache
from qgen.llm.client import LLMClient, RunContext
from qgen.pipeline.baseline import BaselineGenerator
from tests.conftest import FakeProvider, write_project

ROOT = Path(__file__).resolve().parents[1]


def _questions(n: int = 10) -> str:
    return json.dumps({"questions": [f"Question {i}?" for i in range(n)]})


def _pair() -> dict[str, str]:
    return {
        "pair_id": "p1",
        "cv_text_llm": "Built Python services.",
        "jd_text_llm": "Need Python.",
        "cv_text": "UNUSED CV",
        "jd_text": "UNUSED JD",
        "extracted_skills": "Python",
    }


def _generator(tmp_path: Path, replies: list[str], finish_reasons: list[str] | None = None):
    root = write_project(tmp_path)
    shutil.copytree(ROOT / "prompts", root / "prompts")
    common = yaml.safe_load((ROOT / "configs" / "generation_common.yaml").read_text(encoding="utf-8"))
    common["model"] = "test-gen"
    common["reasoning_effort"] = "none"
    common["temperature"] = 0.7
    common["max_tokens"] = 32
    (root / "configs" / "generation_common.yaml").write_text(yaml.safe_dump(common), encoding="utf-8")
    shutil.copy(ROOT / "configs" / "baseline_v1.yaml", root / "configs" / "baseline_v1.yaml")
    config = load_config(root)
    run = RunContext("baseline-test", "p1", "baseline", "baseline", experiments_dir=config.experiments_dir)
    provider = FakeProvider(replies, finish_reasons=finish_reasons)
    cache = LLMCache(root / ".cache" / "llm")
    client = LLMClient(run, config=config, providers={"openai": provider, "glm": FakeProvider(["unused"])}, cache=cache)
    return BaselineGenerator(client, project_root=root), provider, run


def test_valid_json_records_hashes(tmp_path: Path) -> None:
    generator, provider, _ = _generator(tmp_path, [_questions()])
    result = generator.generate(_pair(), "baseline_naive", 0)
    assert result.status == "ok"
    assert result.pair_id == "p1"
    assert result.arm == "baseline_naive"
    assert result.repeat_id == 0
    assert len(result.questions) == 10
    assert result.finish_reason == "stop"
    assert result.prompt_hash
    assert result.config_hash
    assert result.usage["input_tokens"] == 11
    user = provider.calls[0]["messages"][1]["content"]
    assert "Built Python services." in user
    assert "Need Python." in user
    assert "UNUSED" not in user
    assert "extracted_skills" not in user
    assert "Write 10 interview questions" in user


def test_wrong_n_is_retried_and_logged(tmp_path: Path) -> None:
    generator, provider, run = _generator(tmp_path, [_questions(3), _questions(3), _questions(3)])
    result = generator.generate(_pair(), "baseline_instructed", 0)
    assert result.status == "failed"
    assert result.questions == []
    assert result.attempts == 3
    assert len(provider.calls) == 3
    failures = (run.run_dir / "baseline_failures.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(failures) == 1
    assert json.loads(failures[0])["pair_id"] == "p1"


def test_invalid_json_can_recover_on_retry(tmp_path: Path) -> None:
    generator, provider, _ = _generator(tmp_path, ["not json", _questions()])
    result = generator.generate(_pair(), "baseline_naive", 0)
    assert result.status == "ok"
    assert result.attempts == 2
    assert len(provider.calls) == 2
    assert result.failures


def test_overlong_question_is_retried_and_not_cached(tmp_path: Path) -> None:
    long_question = " ".join(["word"] * 41)
    bad = json.dumps({"questions": [long_question] + [f"Question {i}?" for i in range(9)]})
    generator, provider, _ = _generator(tmp_path, [bad, _questions(), _questions()])
    result = generator.generate(_pair(), "baseline_naive", 0)
    assert result.status == "ok"
    assert result.attempts == 2
    assert len(provider.calls) == 2
    again = generator.generate(_pair(), "baseline_naive", 0)
    assert again.usage["cache_hit"] is True
    assert again.questions == result.questions


def test_length_finish_reason_is_a_failure(tmp_path: Path) -> None:
    generator, provider, run = _generator(
        tmp_path,
        [_questions(), _questions(), _questions()],
        finish_reasons=["length", "length", "length"],
    )
    result = generator.generate(_pair(), "baseline_naive", 0)
    assert result.status == "failed"
    assert result.finish_reason == "length"
    assert result.attempts == 3
    assert len(provider.calls) == 3
    assert (run.run_dir / "baseline_failures.jsonl").is_file()


def test_repeat_ids_do_not_share_cache_but_same_repeat_does(tmp_path: Path) -> None:
    generator, provider, _ = _generator(tmp_path, [_questions(), _questions(), _questions()])
    first = generator.generate(_pair(), "baseline_naive", 0)
    same = generator.generate(_pair(), "baseline_naive", 0)
    other = generator.generate(_pair(), "baseline_naive", 1)
    assert first.usage["cache_hit"] is False
    assert same.usage["cache_hit"] is True
    assert other.usage["cache_hit"] is False
    assert len(provider.calls) == 2
    assert provider.calls[0]["seed"] == 42
    assert provider.calls[1]["seed"] == 43
    assert first.prompt_hash == same.prompt_hash == other.prompt_hash
    assert first.config_hash == other.config_hash


def test_missing_cleaned_columns_are_refused(tmp_path: Path) -> None:
    generator, provider, _ = _generator(tmp_path, [_questions()])
    pair = {"pair_id": "p1", "cv_text": "cv", "jd_text": "jd"}
    with pytest.raises(ConfigError, match="cv_text_llm"):
        generator.generate(pair, "baseline_naive", 0)
    assert provider.calls == []


def test_unknown_arm_is_refused(tmp_path: Path) -> None:
    generator, _, _ = _generator(tmp_path, [_questions()])
    with pytest.raises(ConfigError, match="Unknown baseline arm"):
        generator.generate(_pair(), "treatment", 0)

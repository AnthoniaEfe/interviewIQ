"""Unit tests for the Phase 0.1 LLM wrapper. Fake providers only; no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qgen.config import ConfigError, load_config
from qgen.llm.budget import BudgetExceededError
from qgen.llm.cache import LLMCache
from qgen.llm.client import LLMClient, RunContext, StructuredOutputError
from tests.conftest import FILLED_BUDGET, FILLED_MODELS, FakeProvider, write_project

MESSAGES = [{"role": "user", "content": "Say hello."}]
SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}


def test_repo_configs_raise_on_tbd() -> None:
    """Unset production placeholders must fail clearly; filled caps may load."""
    root = Path(__file__).resolve().parents[1]
    config = load_config(root)
    assert config.role_settings("generation").max_tokens == 559
    assert config.role_settings("classifier").max_tokens == 810
    assert config.models_raw["extraction"]["max_tokens"] == "TBD"
    assert config.role_settings("extraction").max_tokens == 8192
    assert config.extraction_output_cap() == 8192
    assert config.role_settings("judge").max_tokens == 782
    budget = config.budget()
    assert budget.per_run_cap == 5.0
    assert budget.phase_caps["p0"] == 5.0
    # Phase 1 pins stay in models.yaml. The Phase 2 extraction cap lives in extraction.yaml.
    assert config.models_raw["generation"]["model"] == "gpt-6-luna"
    assert config.models_raw["judge"]["model"] == "glm-5.3-flash"
    assert config.models_raw["judge"]["temperature"] == 0.0
    assert config.models_raw["classifier"]["temperature"] == 0.0
    assert config.model_price("gpt-6-luna").input_per_1m == 0.10
    assert config.model_price("glm-5.3-flash").output_per_1m == 0.50
    glm = config.provider_settings("glm")
    assert glm.base_url == "https://api.z.ai/api/paas/v4"
    assert glm.api_key_env == "ZAI_API_KEY"
    assert glm.structured_output == "json_object"
    assert glm.thinking == "enabled"


def test_complete_logs_required_fields(client_bundle) -> None:
    client, run, providers, _ = client_bundle
    result = client.complete("generation", MESSAGES, pair_id="pair-1")
    run.close()

    assert result.text == "hello from openai"
    assert result.cache_hit is False
    assert providers["openai"].calls  # one live fake call
    lines = (run.run_dir / "llm_calls.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    for field in (
        "timestamp",
        "phase",
        "stage",
        "role",
        "arm",
        "provider",
        "model",
        "prompt_hash",
        "input_tokens",
        "cached_tokens",
        "output_tokens",
        "cost_usd",
        "latency_s",
        "cache_hit",
        "pair_id",
    ):
        assert field in row
    assert row["role"] == "generation"
    assert row["provider"] == "openai"
    assert row["model"] == "test-gen"
    assert row["cache_hit"] is False
    assert row["pair_id"] == "pair-1"
    assert row["cost_usd"] > 0
    summary = json.loads((run.run_dir / "cost_summary.json").read_text(encoding="utf-8"))
    assert summary["totals"]["calls"] == 1
    assert summary["by_role"]["generation"]["calls"] == 1


def test_cache_hit_costs_zero_and_skips_provider(client_bundle) -> None:
    client, run, providers, _ = client_bundle
    first = client.complete("generation", MESSAGES)
    second = client.complete("generation", MESSAGES)
    run.close()

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.cost_usd == 0.0
    assert second.text == first.text
    assert len(providers["openai"].calls) == 1
    rows = [
        json.loads(line)
        for line in (run.run_dir / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[1]["cache_hit"] is True
    assert rows[1]["cost_usd"] == 0.0


def test_glm_role_uses_glm_provider(client_bundle) -> None:
    client, run, providers, _ = client_bundle
    result = client.complete("judge", MESSAGES)
    run.close()
    assert result.provider == "glm"
    assert result.model == "test-judge"
    assert len(providers["glm"].calls) == 1
    assert providers["openai"].calls == []
    call = providers["glm"].calls[0]
    assert call["temperature"] == 0.0
    assert call["top_p"] == 0.95
    assert call["reasoning_effort"] == "low"


def test_generation_passes_reasoning_effort_none(client_bundle) -> None:
    client, run, providers, _ = client_bundle
    client.complete("generation", MESSAGES)
    run.close()
    call = providers["openai"].calls[0]
    assert call["reasoning_effort"] == "none"
    assert call["top_p"] is None


def test_budget_aborts_before_call(tmp_path: Path) -> None:
    tight = dict(FILLED_BUDGET)
    tight["per_run_cap"] = 0.0000001
    root = write_project(tmp_path, budget=tight)
    config = load_config(root)
    fake = FakeProvider(["should-not-run"])
    run = RunContext("run-budget", "p0", "smoke", "infra", experiments_dir=config.experiments_dir)
    client = LLMClient(
        run,
        config=config,
        providers={"openai": fake, "glm": fake},
        cache=LLMCache(root / ".cache" / "llm"),
    )
    with pytest.raises(BudgetExceededError, match="per_run_cap"):
        client.complete("generation", MESSAGES)
    assert fake.calls == []
    run.close()


def test_structured_output_retries_then_succeeds(project_root: Path) -> None:
    fake = FakeProvider(["not-json", '{"ok": true}'])
    config = load_config(project_root)
    run = RunContext("run-schema", "p0", "smoke", "infra", experiments_dir=config.experiments_dir)
    client = LLMClient(
        run,
        config=config,
        providers={"openai": fake, "glm": fake},
        cache=LLMCache(project_root / ".cache" / "llm"),
    )
    result = client.complete("extraction", MESSAGES, response_schema=SCHEMA)
    run.close()
    assert result.parsed == {"ok": True}
    assert len(fake.calls) == 2
    rows = [
        json.loads(line)
        for line in (run.run_dir / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["error"]
    assert rows[1]["error"] is None


def test_structured_output_fails_after_retry_cap(project_root: Path) -> None:
    fake = FakeProvider(["nope", "still-nope", "again-nope"])
    config = load_config(project_root)
    run = RunContext("run-schema-fail", "p0", "smoke", "infra", experiments_dir=config.experiments_dir)
    client = LLMClient(
        run,
        config=config,
        providers={"openai": fake, "glm": fake},
        cache=LLMCache(project_root / ".cache" / "llm"),
    )
    with pytest.raises(StructuredOutputError):
        client.complete("extraction", MESSAGES, response_schema=SCHEMA)
    run.close()
    # first attempt + retry_cap(2) = 3 calls
    assert len(fake.calls) == 3


def test_dry_run_makes_no_provider_calls(project_root: Path, fake_providers) -> None:
    config = load_config(project_root)
    run = RunContext(
        "run-dry",
        "p0",
        "smoke",
        "infra",
        experiments_dir=config.experiments_dir,
        dry_run=True,
    )
    client = LLMClient(
        run,
        config=config,
        providers=fake_providers,
        cache=LLMCache(project_root / ".cache" / "llm"),
    )
    from qgen.llm.client import DryRunCall

    report = client.estimate_calls([DryRunCall(role="generation", messages=MESSAGES)])
    run.close()
    assert report["calls"] == 1
    assert report["estimated_usd"] > 0
    assert fake_providers["openai"].calls == []
    assert (run.run_dir / "dry_run_estimate.json").is_file()
    # Dry-run must not write paid-call logs.
    log_path = run.run_dir / "llm_calls.jsonl"
    assert (not log_path.exists()) or log_path.read_text(encoding="utf-8") == ""


def test_override_model_is_rejected(client_bundle) -> None:
    client, run, _, _ = client_bundle
    with pytest.raises(ConfigError, match="not allowed"):
        client.complete("generation", MESSAGES, model="other")
    run.close()


def test_override_reasoning_effort_is_rejected(client_bundle) -> None:
    client, run, _, _ = client_bundle
    with pytest.raises(ConfigError, match="not allowed"):
        client.complete("generation", MESSAGES, reasoning_effort="high")
    run.close()


def test_cache_key_includes_top_p_and_reasoning_effort(project_root: Path) -> None:
    """Changing a pinned decoding param must miss the cache, not reuse the old answer."""
    from qgen.llm.cache import cache_key, prompt_hash

    hashed = prompt_hash(MESSAGES)
    base = {
        "temperature": 0.0,
        "max_tokens": 32,
        "seed": None,
        "top_p": 0.95,
        "reasoning_effort": "low",
        "structured_output": "json_object",
        "thinking": "enabled",
        "response_schema": None,
    }
    changed = dict(base)
    changed["top_p"] = 0.8
    assert cache_key("test-judge", base, hashed) != cache_key("test-judge", changed, hashed)


def test_unknown_role_is_rejected(client_bundle) -> None:
    client, run, _, _ = client_bundle
    with pytest.raises(ConfigError, match="Unknown LLM role"):
        client.complete("writer", MESSAGES)
    run.close()


def test_tbd_price_raises(tmp_path: Path) -> None:
    pricing = {
        "test-gen": {
            "input_per_1m": "TBD",
            "cached_input_per_1m": 0.5,
            "output_per_1m": 2.0,
            "currency": "USD",
            "source_url": "https://example.invalid/pricing",
            "retrieved_on": "2026-12-21",
        }
    }
    root = write_project(tmp_path, pricing=pricing)
    config = load_config(root)
    with pytest.raises(ConfigError, match="pricing.test-gen.input_per_1m"):
        config.model_price("test-gen")


def test_gap_role_uses_extraction_settings(project_root: Path) -> None:
    config = load_config(project_root)
    settings = config.role_settings("gap")
    assert settings.model == FILLED_MODELS["extraction"]["model"]
    assert settings.role == "gap"
    assert settings.reasoning_effort == "none"


def test_glm_request_uses_json_object_and_thinking() -> None:
    from qgen.llm.client import build_chat_request

    request = build_chat_request(
        model="glm-5.3-flash",
        messages=MESSAGES,
        temperature=0.0,
        max_tokens=32,
        seed=None,
        response_schema=SCHEMA,
        top_p=0.95,
        reasoning_effort="low",
        structured_output="json_object",
        thinking="enabled",
    )
    assert request["response_format"] == {"type": "json_object"}
    assert request["extra_body"] == {"thinking": {"type": "enabled"}}
    assert request["top_p"] == 0.95
    assert request["reasoning_effort"] == "low"
    assert request["max_tokens"] == 32
    assert "seed" not in request


def test_openai_request_uses_json_schema() -> None:
    from qgen.llm.client import build_chat_request

    request = build_chat_request(
        model="gpt-6-luna",
        messages=MESSAGES,
        temperature=0.0,
        max_tokens=32,
        seed=None,
        response_schema=SCHEMA,
        reasoning_effort="none",
        structured_output="json_schema",
    )
    assert request["response_format"]["type"] == "json_schema"
    assert request["reasoning_effort"] == "none"
    assert "extra_body" not in request
    assert "top_p" not in request
    luna = build_chat_request(
        model="gpt-6-luna",
        messages=MESSAGES,
        temperature=0.7,
        max_tokens=4096,
        seed=42,
        response_schema=SCHEMA,
        reasoning_effort="none",
        structured_output="json_schema",
        token_limit_field="max_completion_tokens",
    )
    assert luna["max_completion_tokens"] == 4096
    assert "max_tokens" not in luna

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
    """Production YAML still has TBD placeholders; using them must fail clearly."""
    root = Path(__file__).resolve().parents[1]
    config = load_config(root)
    with pytest.raises(ConfigError, match="TBD"):
        config.role_settings("generation")
    with pytest.raises(ConfigError, match="TBD"):
        config.budget()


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


def test_kimi_role_uses_kimi_provider(client_bundle) -> None:
    client, run, providers, _ = client_bundle
    result = client.complete("judge", MESSAGES)
    run.close()
    assert result.provider == "kimi"
    assert result.model == "test-judge"
    assert len(providers["kimi"].calls) == 1
    assert providers["openai"].calls == []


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
        providers={"openai": fake, "kimi": fake},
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
        providers={"openai": fake, "kimi": fake},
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
        providers={"openai": fake, "kimi": fake},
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

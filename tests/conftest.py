"""Shared fixtures for LLM-wrapper tests. No network calls."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from qgen.config import load_config
from qgen.llm.cache import LLMCache
from qgen.llm.client import LLMClient, ProviderResponse, RunContext

FILLED_MODELS = {
    "generation": {
        "provider": "openai",
        "model": "test-gen",
        "temperature": 0.7,
        "max_tokens": 32,
        "seed": 42,
        "reasoning_effort": "none",
    },
    "extraction": {
        "provider": "openai",
        "model": "test-extract",
        "temperature": 0.0,
        "max_tokens": 32,
        "reasoning_effort": "none",
    },
    "judge": {
        "provider": "glm",
        "model": "test-judge",
        "temperature": 0.0,
        "top_p": 0.95,
        "max_tokens": 32,
        "reasoning_effort": "low",
    },
    "classifier": {
        "provider": "glm",
        "model": "test-classify",
        "temperature": 0.0,
        "top_p": 0.95,
        "max_tokens": 32,
        "reasoning_effort": "low",
    },
    "providers": {
        "openai": {
            "base_url": None,
            "api_key_env": "OPENAI_API_KEY",
            "structured_output": "json_schema",
        },
        "glm": {
            "base_url": "https://example.invalid/v1",
            "api_key_env": "ZAI_API_KEY",
            "structured_output": "json_object",
            "thinking": "enabled",
        },
    },
    "embeddings": {"filter_model": "unused", "eval_model": "unused"},
}

FILLED_PRICING = {
    "test-gen": {
        "input_per_1m": 1.0,
        "cached_input_per_1m": 0.5,
        "output_per_1m": 2.0,
        "currency": "USD",
        "source_url": "https://example.invalid/pricing",
        "retrieved_on": "2026-12-21",
    },
    "test-extract": {
        "input_per_1m": 1.0,
        "cached_input_per_1m": 0.5,
        "output_per_1m": 2.0,
        "currency": "USD",
        "source_url": "https://example.invalid/pricing",
        "retrieved_on": "2026-12-21",
    },
    "test-judge": {
        "input_per_1m": 1.0,
        "cached_input_per_1m": 0.5,
        "output_per_1m": 2.0,
        "currency": "USD",
        "source_url": "https://example.invalid/pricing",
        "retrieved_on": "2026-12-21",
    },
    "test-classify": {
        "input_per_1m": 1.0,
        "cached_input_per_1m": 0.5,
        "output_per_1m": 2.0,
        "currency": "USD",
        "source_url": "https://example.invalid/pricing",
        "retrieved_on": "2026-12-21",
    },
}

FILLED_BUDGET = {
    "currency": "USD",
    "per_run_cap": 1.0,
    "phase_caps": {"p0": 5.0, "p1": 5.0, "p2": 5.0, "p3": 5.0},
    "retry_cap": 2,
}


class FakeProvider:
    """Deterministic stand-in for OpenAI/GLM. Records calls; never uses the network."""

    def __init__(self, replies: list[str] | None = None, finish_reasons: list[str] | None = None) -> None:
        self.replies = list(replies or ["ok"])
        self.finish_reasons = list(finish_reasons or [])
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        seed: int | None,
        response_schema: Any,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
    ) -> ProviderResponse:
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
                "response_schema": response_schema,
                "top_p": top_p,
                "reasoning_effort": reasoning_effort,
            }
        )
        if not self.replies:
            raise AssertionError("FakeProvider ran out of canned replies.")
        text = self.replies.pop(0)
        finish_reason = self.finish_reasons.pop(0) if self.finish_reasons else "stop"
        return ProviderResponse(
            text=text,
            input_tokens=11,
            cached_tokens=0,
            output_tokens=7,
            finish_reason=finish_reason,
        )


def write_project(root: Path, *, models=None, pricing=None, budget=None) -> Path:
    configs = root / "configs"
    configs.mkdir(parents=True)
    (root / "experiments").mkdir()
    (configs / "models.yaml").write_text(yaml.safe_dump(models or FILLED_MODELS), encoding="utf-8")
    (configs / "pricing.yaml").write_text(yaml.safe_dump(pricing or FILLED_PRICING), encoding="utf-8")
    (configs / "budget.yaml").write_text(yaml.safe_dump(budget or FILLED_BUDGET), encoding="utf-8")
    return root


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    return write_project(tmp_path)


@pytest.fixture
def fake_providers() -> dict[str, FakeProvider]:
    return {
        "openai": FakeProvider(["hello from openai"]),
        "glm": FakeProvider(["hello from glm"]),
    }


@pytest.fixture
def client_bundle(project_root: Path, fake_providers: dict[str, FakeProvider]):
    config = load_config(project_root)
    run = RunContext(
        "20261221-0000-p0-test",
        "p0",
        "smoke",
        "infra",
        experiments_dir=config.experiments_dir,
    )
    cache = LLMCache(project_root / ".cache" / "llm")
    client = LLMClient(run, config=config, providers=fake_providers, cache=cache)
    return client, run, fake_providers, config

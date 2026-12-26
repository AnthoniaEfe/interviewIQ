#!/usr/bin/env python3
"""Tiny live smoke test for the LLM wrapper (max 3 calls per provider).

Serves: RO3 | Phase 0.1.

Default mode is ``--dry-run``: count tokens, estimate USD, print the estimate
against budget caps, and make **no** API calls. Pass ``--live`` only after
reviewing that estimate. This script is the only place Phase 0.1 may touch a
real API, and the user runs it themselves.

Usage:
    python scripts/smoke_llm.py --dry-run
    python scripts/smoke_llm.py --live
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError, load_config
from qgen.llm.client import DryRunCall, LLMClient, RunContext

MAX_CALLS_PER_PROVIDER = 3

# Tiny schema used only to exercise structured-output validation.
SMOKE_SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}, "echo": {"type": "string"}},
    "required": ["ok", "echo"],
    "additionalProperties": False,
}

# Two calls per provider, under the hard cap of three.
SMOKE_CALLS = [
    DryRunCall(
        role="generation",
        messages=[
            {
                "role": "user",
                "content": "Reply with the single word: pong",
            }
        ],
        pair_id="smoke-openai-generation",
    ),
    DryRunCall(
        role="extraction",
        messages=[
            {
                "role": "user",
                "content": 'Return JSON only: {"ok": true, "echo": "extract"}',
            }
        ],
        response_schema=SMOKE_SCHEMA,
        pair_id="smoke-openai-extraction",
    ),
    DryRunCall(
        role="judge",
        messages=[
            {
                "role": "user",
                "content": "Reply with the single word: pong",
            }
        ],
        pair_id="smoke-glm-judge",
    ),
    DryRunCall(
        role="classifier",
        messages=[
            {
                "role": "user",
                "content": 'Return JSON only: {"ok": true, "echo": "classify"}',
            }
        ],
        response_schema=SMOKE_SCHEMA,
        pair_id="smoke-glm-classifier",
    ),
]


def _run_id(suffix: str) -> str:
    return datetime.now().strftime("%Y%m%d-%H%M") + f"-p0-smoke-{suffix}"


def _count_by_provider(calls: list[DryRunCall], config) -> dict[str, int]:
    counts: dict[str, int] = {}
    for call in calls:
        provider = config.role_settings(call.role).provider
        counts[provider] = counts.get(provider, 0) + 1
        if counts[provider] > MAX_CALLS_PER_PROVIDER:
            raise ConfigError(
                f"Smoke test planned {counts[provider]} calls for {provider}; "
                f"max is {MAX_CALLS_PER_PROVIDER}."
            )
    return counts


def _collect_config_blockers(config) -> list[str]:
    """Return every TBD/missing field that blocks a smoke-test cost estimate."""
    from qgen.config import is_unset

    blockers: list[str] = []
    models: set[str] = set()
    for role_key in ("generation", "extraction", "judge", "classifier"):
        block = config.models_raw.get(role_key) or {}
        for field in ("provider", "model", "temperature", "max_tokens"):
            value = block.get(field)
            if role_key == "extraction" and field == "max_tokens" and is_unset(value):
                value = config.extraction_output_cap()
            if is_unset(value):
                blockers.append(f"models.{role_key}.{field} is TBD or missing")
        model = block.get("model")
        if not is_unset(model):
            models.add(str(model))
    if not config.pricing_raw:
        blockers.append("configs/pricing.yaml has no model price entries")
    for model in sorted(models):
        price = config.pricing_raw.get(model) or {}
        for field in (
            "input_per_1m",
            "cached_input_per_1m",
            "output_per_1m",
            "currency",
            "source_url",
            "retrieved_on",
        ):
            if is_unset(price.get(field)):
                blockers.append(f"pricing.{model}.{field} is TBD or missing")
    budget = config.budget_raw
    if is_unset(budget.get("currency")):
        blockers.append("budget.currency is TBD or missing")
    if is_unset(budget.get("per_run_cap")):
        blockers.append("budget.per_run_cap is TBD or missing")
    if is_unset(budget.get("retry_cap")):
        blockers.append("budget.retry_cap is TBD or missing")
    phase_caps = budget.get("phase_caps") or {}
    for phase, cap in phase_caps.items():
        if is_unset(cap):
            blockers.append(f"budget.phase_caps.{phase} is TBD or missing")
    providers = config.models_raw.get("providers") or {}
    glm = providers.get("glm") or {}
    if is_unset(glm.get("base_url")):
        blockers.append("providers.glm.base_url is TBD or missing")
    if is_unset(glm.get("api_key_env")):
        blockers.append("providers.glm.api_key_env is TBD or missing")
    openai = providers.get("openai") or {}
    if is_unset(openai.get("api_key_env")):
        blockers.append("providers.openai.api_key_env is TBD or missing")
    return blockers


def run_dry_run() -> int:
    config = load_config(ROOT)
    blockers = _collect_config_blockers(config)
    if blockers:
        print("Smoke-test dry run cannot estimate USD yet. Blocking config values:")
        for item in blockers:
            print(f"  - {item}")
        print("No API calls were made.")
        return 2
    _count_by_provider(SMOKE_CALLS, config)
    run_id = _run_id("dry")
    with RunContext(
        run_id,
        "p0",
        "smoke",
        "infra",
        experiments_dir=config.experiments_dir,
        dry_run=True,
    ) as run:
        client = LLMClient(run, config=config)
        report = client.estimate_calls(SMOKE_CALLS)
    print(f"run_id: {run_id}")
    print(f"planned calls: {report['calls']} {report['calls_by_provider']}")
    print(f"input tokens: {report['input_tokens']}")
    print(f"output tokens (upper bound = max_tokens): {report['output_tokens_upper_bound']}")
    print(f"estimated USD: {report['estimated_usd']:.6f}")
    print(report["budget_report"])
    print("No API calls were made.")
    return 0


def run_live() -> int:
    config = load_config(ROOT)
    _count_by_provider(SMOKE_CALLS, config)
    run_id = _run_id("live")
    with RunContext(
        run_id,
        "p0",
        "smoke",
        "infra",
        experiments_dir=config.experiments_dir,
        dry_run=False,
    ) as run:
        client = LLMClient(run, config=config)
        for call in SMOKE_CALLS:
            result = client.complete(
                call.role,
                call.messages,
                response_schema=call.response_schema,
                pair_id=call.pair_id,
            )
            preview = result.text.replace("\n", " ")[:80]
            print(f"{call.role} cache_hit={result.cache_hit} cost=${result.cost_usd:.6f} :: {preview}")
        summary = run.logger.records
        total = sum(row.cost_usd for row in summary)
    print(f"run_id: {run_id}")
    print(f"live calls logged: {len(summary)}  total USD: {total:.6f}")
    print("Update docs/costs.md with this run after reviewing llm_calls.jsonl.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 0.1 LLM smoke test")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=False, help="Estimate only (default)")
    mode.add_argument("--live", action="store_true", help="Make at most 3 calls per provider")
    args = parser.parse_args(argv)
    live = bool(args.live)
    try:
        return run_live() if live else run_dry_run()
    except ConfigError as exc:
        print(f"Smoke test cannot estimate or run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Single LLM entry point used by every later pipeline stage.

Serves: RO3 | Phase 0.1.

All generation, extraction, judging, and classification calls go through
:meth:`LLMClient.complete`. The client looks up the provider and model from
config, counts tokens, checks the budget, consults the disk cache, then either
returns a dry-run estimate or calls an OpenAI-compatible adapter. Structured
JSON answers are validated against a schema, with a bounded number of retries.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Self

import jsonschema
from jsonschema import ValidationError as SchemaValidationError

from qgen.config import AppConfig, ConfigError, RoleSettings, load_config
from qgen.llm.budget import BudgetExceededError, BudgetGuard
from qgen.llm.cache import LLMCache, cache_key, prompt_hash
from qgen.llm.cost import (
    CallLogRecord,
    CostLogger,
    compute_cost_usd,
    estimate_call_cost_usd,
    phase_spend_usd,
    utc_now_iso,
)
from qgen.llm.tokens import count_chat_tokens, count_text_tokens


class StructuredOutputError(RuntimeError):
    """Raised when the model cannot produce schema-valid JSON within the retry cap."""

    def __init__(self, message: str, *, response: ProviderResponse | None = None) -> None:
        super().__init__(message)
        self.response = response


@dataclass
class ProviderResponse:
    """Normalised adapter result. Token counts come from the provider when present."""

    text: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    finish_reason: str | None = None
    reasoning_tokens: int = 0


class Provider(Protocol):
    """OpenAI-compatible chat adapter. Tests inject a fake that never uses the network."""

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        seed: int | None,
        response_schema: Mapping[str, Any] | None,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
    ) -> ProviderResponse:
        ...


def build_chat_request(
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    seed: int | None,
    response_schema: Mapping[str, Any] | None,
    top_p: float | None = None,
    reasoning_effort: str | None = None,
    structured_output: str = "json_schema",
    thinking: str | None = None,
    token_limit_field: str = "max_tokens",
) -> dict[str, Any]:
    """Build the Chat Completions payload from config-resolved decoding params.

    OpenAI structured output uses ``json_schema``. GLM uses ``json_object`` and
    relies on local schema validation. GLM thinking is sent in ``extra_body``
    because the OpenAI SDK does not treat ``thinking`` as a native field.
    ``gpt-6-luna`` rejects ``max_tokens`` and requires ``max_completion_tokens``.
    GLM keeps ``max_tokens``. The integer cap is the role value from config
    (generation 4096, classifier 2048 as of 2026-12-23).
    """
    if token_limit_field not in {"max_tokens", "max_completion_tokens"}:
        raise ValueError(f"Unsupported token limit field: {token_limit_field}")
    request: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        token_limit_field: max_tokens,
    }
    if seed is not None:
        request["seed"] = seed
    if top_p is not None:
        request["top_p"] = top_p
    if reasoning_effort is not None:
        request["reasoning_effort"] = reasoning_effort
    if thinking:
        request["extra_body"] = {"thinking": {"type": thinking}}
    if response_schema is not None:
        if structured_output == "json_object":
            request["response_format"] = {"type": "json_object"}
        else:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "qgen_structured_output",
                    "schema": dict(response_schema),
                    "strict": True,
                },
            }
    return request


class OpenAICompatibleProvider:
    """Adapter for OpenAI and for GLM on Z.AI, which exposes an OpenAI-compatible API.

    Base URL, API-key environment variable, JSON mode, and thinking are read from
    configs/models.yaml. Structured JSON is still validated locally.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None,
        structured_output: str = "json_schema",
        thinking: str | None = None,
        token_limit_field: str = "max_tokens",
    ) -> None:
        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)
        self.structured_output = structured_output
        self.thinking = thinking
        self.token_limit_field = token_limit_field

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        seed: int | None,
        response_schema: Mapping[str, Any] | None,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
    ) -> ProviderResponse:
        request = build_chat_request(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            response_schema=response_schema,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            structured_output=self.structured_output,
            thinking=self.thinking,
            token_limit_field=self.token_limit_field,
        )
        try:
            raw = self._client.chat.completions.create(**request)
        except Exception as exc:
            # Some OpenAI-compatible servers reject json_schema. Fall back to json_object
            # and rely on local schema validation rather than failing the whole role.
            message = str(exc).lower()
            schema_rejected = (
                response_schema is not None
                and self.structured_output != "json_object"
                and ("json_schema" in message or "response_format" in message)
            )
            if not schema_rejected:
                raise
            request["response_format"] = {"type": "json_object"}
            raw = self._client.chat.completions.create(**request)

        first = raw.choices[0]
        choice = first.message
        text = choice.content or ""
        usage = raw.usage
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cached_tokens = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)
        completion_details = getattr(usage, "completion_tokens_details", None)
        reasoning_tokens = int(getattr(completion_details, "reasoning_tokens", 0) or 0) if completion_details is not None else 0
        finish_reason = getattr(first, "finish_reason", None)
        if input_tokens == 0:
            input_tokens = count_chat_tokens(model, messages)
        if output_tokens == 0:
            output_tokens = count_text_tokens(model, text)
        return ProviderResponse(
            text=text,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            finish_reason=None if finish_reason is None else str(finish_reason),
            reasoning_tokens=reasoning_tokens,
        )


@dataclass
class CompletionResult:
    """Value returned to callers. ``parsed`` is set only for structured output."""

    text: str
    parsed: Any | None
    role: str
    provider: str
    model: str
    prompt_hash: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float
    cache_hit: bool
    dry_run: bool = False
    finish_reason: str | None = None
    reasoning_tokens: int = 0
    repeat_id: int | None = None


@dataclass
class DryRunCall:
    """One planned call used by :meth:`LLMClient.estimate_calls`."""

    role: str
    messages: list[dict[str, Any]]
    response_schema: Mapping[str, Any] | None = None
    pair_id: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)


class RunContext:
    """Owns one experiment run: identifiers, log directory, and cost summary.

    ``run_id`` should follow ``YYYYMMDD-HHMM-<short-name>``. ``phase`` is
    ``p0``…``p3``. Use as a context manager so ``cost_summary.json`` is written
    even if a later step fails after some calls succeeded.
    """

    def __init__(
        self,
        run_id: str,
        phase: str,
        stage: str,
        arm: str,
        *,
        experiments_dir: Path,
        dry_run: bool = False,
    ) -> None:
        if not run_id:
            raise ConfigError("run_id must be a non-empty string.")
        self.run_id = run_id
        self.phase = phase
        self.stage = stage
        self.arm = arm
        self.dry_run = dry_run
        self.run_dir = Path(experiments_dir) / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = CostLogger(self.run_dir)
        self._closed = False

    def set_stage(self, stage: str) -> None:
        self.stage = stage

    def close(self) -> dict[str, Any]:
        if self._closed:
            if self.logger.summary_path.is_file():
                return json.loads(self.logger.summary_path.read_text(encoding="utf-8"))
            return {}
        summary = self.logger.write_summary(run_id=self.run_id, phase=self.phase)
        self._closed = True
        return summary

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def _parse_json_text(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return json.loads(stripped)


def validate_structured_output(text: str, schema: Mapping[str, Any]) -> Any:
    """Parse JSON and validate it against ``schema``. Raises on failure."""
    parsed = _parse_json_text(text)
    jsonschema.validate(instance=parsed, schema=dict(schema))
    return parsed


class LLMClient:
    """The only object that may call a language-model API.

    Serves: RO3. Later modules must use :meth:`complete` rather than constructing
    provider SDKs themselves, so caching, costing, and budget checks stay complete.
    """

    def __init__(
        self,
        run: RunContext,
        *,
        config: AppConfig | None = None,
        providers: Mapping[str, Provider] | None = None,
        cache: LLMCache | None = None,
    ) -> None:
        self.run = run
        self.config = config or load_config()
        self._injected_providers = dict(providers) if providers is not None else None
        self._live_providers: dict[str, Provider] = {}
        self.cache = cache if cache is not None else LLMCache(self.config.cache_dir)
        self._local = threading.local()
        # Budget caps are required even in dry-run, because the estimate is printed
        # against those caps. Tests pass filled fixture configs.
        budget = self.config.budget()
        already = phase_spend_usd(
            self.config.experiments_dir, run.phase, exclude_run_id=run.run_id
        )
        self.budget = BudgetGuard(budget, phase=run.phase, phase_already_spent_usd=already)
        self.budget.record_spend(run.logger.total_cost_usd())

    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        response_schema: Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> CompletionResult:
        """Run one chat completion for ``role``.

        ``overrides`` may include ``temperature``, ``max_tokens``, ``seed``, and
        ``pair_id``. Provider, model, ``top_p``, and ``reasoning_effort`` always
        come from config.
        """
        pair_id = overrides.pop("pair_id", None)
        repeat_id = overrides.pop("repeat_id", None)
        max_attempts = overrides.pop("max_attempts", None)
        arm = overrides.pop("arm", None)
        accept = overrides.pop("accept", None)
        settings = self.config.role_settings(role, overrides)
        previous_arm = getattr(self._local, "arm", None)
        previous_repeat = getattr(self._local, "repeat_id", None)
        self._local.arm = None if arm is None else str(arm)
        self._local.repeat_id = None if repeat_id is None else int(repeat_id)
        try:
            return self._complete_resolved(
                settings,
                messages,
                response_schema,
                pair_id=pair_id,
                repeat_id=self._local.repeat_id,
                max_attempts=max_attempts,
                accept=accept,
            )
        finally:
            self._local.arm = previous_arm
            self._local.repeat_id = previous_repeat

    def _complete_resolved(
        self,
        settings: RoleSettings,
        messages: list[dict[str, Any]],
        response_schema: Mapping[str, Any] | None,
        *,
        pair_id: str | None,
        repeat_id: int | None,
        max_attempts: int | None,
        accept: Callable[[Any], None] | None = None,
    ) -> CompletionResult:
        role = settings.role
        provider_cfg = self.config.provider_settings(settings.provider)
        hashed = prompt_hash(messages, response_schema)
        input_tokens = count_chat_tokens(settings.model, messages)
        price = self.config.model_price(settings.model)

        if self.run.dry_run:
            estimated = estimate_call_cost_usd(
                price, input_tokens=input_tokens, max_output_tokens=settings.max_tokens
            )
            return CompletionResult(
                text="",
                parsed=None,
                role=role,
                provider=settings.provider,
                model=settings.model,
                prompt_hash=hashed,
                input_tokens=input_tokens,
                cached_tokens=0,
                output_tokens=settings.max_tokens,
                cost_usd=estimated,
                cache_hit=False,
                dry_run=True,
                repeat_id=repeat_id,
            )

        params = {
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "seed": settings.seed,
            "top_p": settings.top_p,
            "reasoning_effort": settings.reasoning_effort,
            "structured_output": provider_cfg.structured_output,
            "thinking": provider_cfg.thinking,
            "response_schema": dict(response_schema) if response_schema is not None else None,
        }
        if repeat_id is not None:
            # Repeats of the same prompt must not reuse another repeat's cached reply.
            params["repeat_id"] = int(repeat_id)
        active_arm = getattr(self._local, "arm", None)
        if active_arm is not None:
            # Arms stay separate even if two arms were given the same prompt text.
            params["arm"] = str(active_arm)
        key = cache_key(settings.model, params, hashed)
        cached = self.cache.get(key)
        if cached is not None and accept is not None:
            try:
                accept(cached.get("parsed"))
            except (ConfigError, ValueError):
                self.cache.delete(key)
                cached = None
        if cached is not None:
            return self._result_from_cache(
                cached,
                settings=settings,
                hashed=hashed,
                pair_id=pair_id,
            )

        retry_cap = self.config.budget().retry_cap
        last_error: Exception | None = None
        attempts = retry_cap + 1 if response_schema is not None else 1
        if max_attempts is not None:
            attempts = max(1, int(max_attempts))
        working_messages = list(messages)

        for attempt in range(1, attempts + 1):
            estimated = estimate_call_cost_usd(
                price,
                input_tokens=count_chat_tokens(settings.model, working_messages),
                max_output_tokens=settings.max_tokens,
            )
            self.budget.check_before_call(estimated, reserve=True)
            started = time.perf_counter()
            try:
                provider = self._provider_for(settings.provider)
                response = provider.complete(
                    model=settings.model,
                    messages=working_messages,
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                    seed=settings.seed,
                    response_schema=response_schema,
                    top_p=settings.top_p,
                    reasoning_effort=settings.reasoning_effort,
                )
            except Exception as exc:
                latency = time.perf_counter() - started
                self._log_call(
                    settings=settings,
                    hashed=hashed,
                    pair_id=pair_id,
                    input_tokens=input_tokens,
                    cached_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    latency_s=latency,
                    cache_hit=False,
                    error=str(exc),
                    attempt=attempt,
                )
                self.budget.release_reservation(estimated)
                raise

            latency = time.perf_counter() - started
            self.budget.release_reservation(estimated)
            cost = compute_cost_usd(
                price,
                input_tokens=response.input_tokens,
                cached_tokens=response.cached_tokens,
                output_tokens=response.output_tokens,
                cache_hit=False,
            )
            parsed: Any | None = None
            schema_error: str | None = None
            if response_schema is not None:
                try:
                    parsed = validate_structured_output(response.text, response_schema)
                except (json.JSONDecodeError, SchemaValidationError, ValueError) as exc:
                    schema_error = f"{type(exc).__name__}: {exc}"
                    last_error = exc
            if schema_error is None and str(getattr(response, "finish_reason", "") or "") == "length":
                schema_error = "finish_reason=length"
                last_error = ValueError(schema_error)
            if schema_error is None and accept is not None:
                try:
                    accept(parsed)
                except (ConfigError, ValueError) as exc:
                    schema_error = f"{type(exc).__name__}: {exc}"
                    last_error = exc

            self._log_call(
                settings=settings,
                hashed=hashed,
                pair_id=pair_id,
                input_tokens=response.input_tokens,
                cached_tokens=response.cached_tokens,
                output_tokens=response.output_tokens,
                cost_usd=cost,
                latency_s=latency,
                cache_hit=False,
                error=schema_error,
                attempt=attempt,
                reasoning_tokens=int(getattr(response, "reasoning_tokens", 0) or 0),
                finish_reason=getattr(response, "finish_reason", None),
            )
            self.budget.record_spend(cost)

            if schema_error is None:
                record = {
                    "text": response.text,
                    "parsed": parsed,
                    "input_tokens": response.input_tokens,
                    "cached_tokens": response.cached_tokens,
                    "output_tokens": response.output_tokens,
                    "provider": settings.provider,
                    "model": settings.model,
                    "finish_reason": getattr(response, "finish_reason", None),
                    "reasoning_tokens": int(getattr(response, "reasoning_tokens", 0) or 0),
                }
                self.cache.set(key, record)
                return CompletionResult(
                    text=response.text,
                    parsed=parsed,
                    role=role,
                    provider=settings.provider,
                    model=settings.model,
                    prompt_hash=hashed,
                    input_tokens=response.input_tokens,
                    cached_tokens=response.cached_tokens,
                    output_tokens=response.output_tokens,
                    cost_usd=cost,
                    cache_hit=False,
                    finish_reason=getattr(response, "finish_reason", None),
                    reasoning_tokens=int(getattr(response, "reasoning_tokens", 0) or 0),
                    repeat_id=repeat_id,
                )

            # Ask again with the validator error; do not cache invalid JSON.
            working_messages = list(messages) + [
                {
                    "role": "user",
                    "content": (
                        "The previous reply was not valid JSON for the required schema. "
                        f"Error: {schema_error}. Reply with JSON only."
                    ),
                }
            ]

        raise StructuredOutputError(
            f"Structured output failed after {attempts} attempt(s) for role {role!r}: {last_error}",
            response=response,
        )

    def estimate_calls(self, calls: list[DryRunCall]) -> dict[str, Any]:
        """Dry-run helper: count tokens and USD for ``calls`` with no API traffic."""
        if not self.run.dry_run:
            raise ConfigError("estimate_calls requires RunContext(dry_run=True).")
        rows: list[dict[str, Any]] = []
        total_cost = 0.0
        total_in = 0
        total_out = 0
        by_provider: dict[str, int] = {}
        for call in calls:
            result = self.complete(
                call.role,
                call.messages,
                response_schema=call.response_schema,
                pair_id=call.pair_id,
                **call.overrides,
            )
            total_cost += result.cost_usd
            total_in += result.input_tokens
            total_out += result.output_tokens
            by_provider[result.provider] = by_provider.get(result.provider, 0) + 1
            rows.append(
                {
                    "role": result.role,
                    "provider": result.provider,
                    "model": result.model,
                    "input_tokens": result.input_tokens,
                    "output_tokens_upper_bound": result.output_tokens,
                    "cost_usd": result.cost_usd,
                    "pair_id": call.pair_id,
                }
            )
        within_budget = True
        budget_error = None
        try:
            self.budget.check_before_call(total_cost)
        except BudgetExceededError as exc:
            within_budget = False
            budget_error = str(exc)
        report = {
            "calls": len(calls),
            "calls_by_provider": by_provider,
            "input_tokens": total_in,
            "output_tokens_upper_bound": total_out,
            "estimated_usd": total_cost,
            "within_budget": within_budget,
            "budget_error": budget_error,
            "budget_report": self.budget.dry_run_report(total_cost),
            "rows": rows,
        }
        estimate_path = self.run.run_dir / "dry_run_estimate.json"
        estimate_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    def _result_from_cache(
        self,
        cached: Mapping[str, Any],
        *,
        settings: RoleSettings,
        hashed: str,
        pair_id: str | None,
    ) -> CompletionResult:
        self._log_call(
            settings=settings,
            hashed=hashed,
            pair_id=pair_id,
            input_tokens=int(cached.get("input_tokens") or 0),
            cached_tokens=int(cached.get("cached_tokens") or 0),
            output_tokens=int(cached.get("output_tokens") or 0),
            cost_usd=0.0,
            latency_s=0.0,
            cache_hit=True,
            error=None,
            attempt=None,
            reasoning_tokens=int(cached.get("reasoning_tokens") or 0),
            finish_reason=cached.get("finish_reason"),
        )
        return CompletionResult(
            text=str(cached.get("text") or ""),
            parsed=cached.get("parsed"),
            role=settings.role,
            provider=settings.provider,
            model=settings.model,
            prompt_hash=hashed,
            input_tokens=int(cached.get("input_tokens") or 0),
            cached_tokens=int(cached.get("cached_tokens") or 0),
            output_tokens=int(cached.get("output_tokens") or 0),
            cost_usd=0.0,
            cache_hit=True,
            finish_reason=cached.get("finish_reason"),
            reasoning_tokens=int(cached.get("reasoning_tokens") or 0),
            repeat_id=getattr(self._local, "repeat_id", None),
        )

    def _provider_for(self, provider_name: str) -> Provider:
        if self._injected_providers is not None:
            if provider_name not in self._injected_providers:
                raise ConfigError(f"No injected provider named {provider_name!r}.")
            return self._injected_providers[provider_name]
        if provider_name not in self._live_providers:
            settings = self.config.provider_settings(provider_name)
            api_key = os.environ.get(settings.api_key_env, "")
            if not api_key:
                raise ConfigError(
                    f"Environment variable {settings.api_key_env} is empty. "
                    "Set it in .env; never put API keys in code or logs."
                )
            self._live_providers[provider_name] = OpenAICompatibleProvider(
                api_key=api_key,
                base_url=settings.base_url,
                structured_output=settings.structured_output,
                thinking=settings.thinking,
                token_limit_field=(
                    "max_completion_tokens" if provider_name == "openai" else "max_tokens"
                ),
            )
        return self._live_providers[provider_name]

    def _log_call(
        self,
        *,
        settings: RoleSettings,
        hashed: str,
        pair_id: str | None,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        cost_usd: float,
        latency_s: float,
        cache_hit: bool,
        error: str | None,
        attempt: int | None,
        reasoning_tokens: int = 0,
        finish_reason: str | None = None,
    ) -> None:
        self.run.logger.append(
            CallLogRecord(
                timestamp=utc_now_iso(),
                phase=self.run.phase,
                stage=self.run.stage,
                role=settings.role,
                arm=getattr(self._local, "arm", None) or self.run.arm,
                provider=settings.provider,
                model=settings.model,
                prompt_hash=hashed,
                input_tokens=input_tokens,
                cached_tokens=cached_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
                latency_s=latency_s,
                cache_hit=cache_hit,
                pair_id=pair_id,
                error=error,
                attempt=attempt,
                repeat_id=getattr(self._local, "repeat_id", None),
                reasoning_tokens=reasoning_tokens,
                finish_reason=finish_reason,
            )
        )

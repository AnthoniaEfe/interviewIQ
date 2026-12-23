"""Price LLM usage from configs/pricing.yaml and write per-run cost artifacts.

Serves: RO3 | Phase 0.1.

Cost is computed as
``(uncached_input * input_price + cached_input * cached_price + output * output_price) / 1e6``.
Prices are never hardcoded. Every call, including cache hits, is appended to
``experiments/<run_id>/llm_calls.jsonl``. At run end the wrapper writes
``cost_summary.json`` with totals by role, arm, and stage so later tables can
read a single file.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qgen.config import ModelPrice

TOKENS_PER_MILLION = 1_000_000

# Fields required by rule 08. Extra fields (error, attempt) are allowed for failures.
CALL_LOG_FIELDS = (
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
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_cost_usd(
    price: ModelPrice,
    *,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    cache_hit: bool,
) -> float:
    """Return USD for one call. Disk-cache hits always cost 0."""
    if cache_hit:
        return 0.0
    cached = max(0, min(cached_tokens, input_tokens))
    uncached = max(0, input_tokens - cached)
    cost = (
        uncached * price.input_per_1m
        + cached * price.cached_input_per_1m
        + output_tokens * price.output_per_1m
    ) / TOKENS_PER_MILLION
    return float(cost)


def estimate_call_cost_usd(
    price: ModelPrice,
    *,
    input_tokens: int,
    max_output_tokens: int,
) -> float:
    """Upper-bound cost before a call: assume no provider prompt-cache and max output."""
    return compute_cost_usd(
        price,
        input_tokens=input_tokens,
        cached_tokens=0,
        output_tokens=max_output_tokens,
        cache_hit=False,
    )


@dataclass
class CallLogRecord:
    """One row in llm_calls.jsonl."""

    timestamp: str
    phase: str
    stage: str
    role: str
    arm: str
    provider: str
    model: str
    prompt_hash: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    cache_hit: bool
    pair_id: str | None
    error: str | None = None
    attempt: int | None = None
    repeat_id: int | None = None
    reasoning_tokens: int = 0
    finish_reason: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


class CostLogger:
    """Append-only JSONL logger plus in-memory totals for cost_summary.json."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "llm_calls.jsonl"
        self.summary_path = self.run_dir / "cost_summary.json"
        self.records: list[CallLogRecord] = []
        self._lock = threading.Lock()
        if self.log_path.is_file():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.records.append(CallLogRecord(**json.loads(line)))

    def append(self, record: CallLogRecord) -> None:
        with self._lock:
            self.records.append(record)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")

    def total_cost_usd(self) -> float:
        return float(sum(r.cost_usd for r in self.records))

    def write_summary(self, *, run_id: str, phase: str) -> dict[str, Any]:
        summary = build_cost_summary(self.records, run_id=run_id, phase=phase)
        self.summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary


def _empty_bucket() -> dict[str, float | int]:
    return {
        "calls": 0,
        "cache_hits": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
    }


def _add_to_bucket(bucket: dict[str, float | int], record: CallLogRecord) -> None:
    bucket["calls"] = int(bucket["calls"]) + 1
    bucket["cache_hits"] = int(bucket["cache_hits"]) + int(record.cache_hit)
    bucket["input_tokens"] = int(bucket["input_tokens"]) + record.input_tokens
    bucket["cached_tokens"] = int(bucket["cached_tokens"]) + record.cached_tokens
    bucket["output_tokens"] = int(bucket["output_tokens"]) + record.output_tokens
    bucket["cost_usd"] = float(bucket["cost_usd"]) + record.cost_usd


def build_cost_summary(
    records: Iterable[CallLogRecord],
    *,
    run_id: str,
    phase: str,
) -> dict[str, Any]:
    """Aggregate call logs into the cost_summary.json contract."""
    totals = _empty_bucket()
    by_role: dict[str, dict[str, float | int]] = defaultdict(_empty_bucket)
    by_arm: dict[str, dict[str, float | int]] = defaultdict(_empty_bucket)
    by_stage: dict[str, dict[str, float | int]] = defaultdict(_empty_bucket)
    for record in records:
        _add_to_bucket(totals, record)
        _add_to_bucket(by_role[record.role], record)
        _add_to_bucket(by_arm[record.arm], record)
        _add_to_bucket(by_stage[record.stage], record)
    return {
        "run_id": run_id,
        "phase": phase,
        "totals": totals,
        "by_role": dict(by_role),
        "by_arm": dict(by_arm),
        "by_stage": dict(by_stage),
    }


def phase_spend_usd(experiments_dir: Path, phase: str, *, exclude_run_id: str | None = None) -> float:
    """Sum cost_summary.json totals for finished runs in ``phase``.

    Used by the budget guard so a new run cannot silently exceed the phase cap.
    """
    if not experiments_dir.is_dir():
        return 0.0
    spent = 0.0
    for summary_path in experiments_dir.glob("*/cost_summary.json"):
        if exclude_run_id and summary_path.parent.name == exclude_run_id:
            continue
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("phase") != phase:
            continue
        totals = payload.get("totals") or {}
        spent += float(totals.get("cost_usd") or 0.0)
    return spent

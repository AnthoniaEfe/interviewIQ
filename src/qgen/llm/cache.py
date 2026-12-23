"""Disk cache for LLM responses.

Serves: RO3 | Phase 0.1.

A *cache* stores a previous answer so an identical request is not paid for
twice. The key is ``(model, params, prompt_hash)`` as required by the cost
rules. Cache hits still get a log row with ``cache_hit=true`` and ``cost_usd=0``.
The cache lives under ``.cache/llm`` so later arms and ablations can reuse
extraction results.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from diskcache import Cache


def canonical_json(payload: Any) -> str:
    """Stable JSON so the same messages always hash to the same prompt_hash."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def prompt_hash(messages: Any, response_schema: Mapping[str, Any] | None = None) -> str:
    """SHA-256 of the messages (and schema, if structured output is requested)."""
    blob = canonical_json({"messages": messages, "response_schema": response_schema})
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_key(model: str, params: Mapping[str, Any], hashed_prompt: str) -> str:
    """Build the disk-cache key from model, decoding params, and prompt hash."""
    blob = canonical_json({"model": model, "params": dict(params), "prompt_hash": hashed_prompt})
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class LLMCache:
    """Tiny diskcache wrapper. Values are JSON-serialisable response records."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._cache = Cache(str(directory))

    def get(self, key: str) -> dict[str, Any] | None:
        value = self._cache.get(key, default=None)
        if value is None:
            return None
        if not isinstance(value, dict):
            raise TypeError(f"Corrupt cache entry for key {key}: expected a mapping.")
        return value

    def set(self, key: str, value: Mapping[str, Any]) -> None:
        self._cache.set(key, dict(value))

    def delete(self, key: str) -> None:
        self._cache.delete(key)

    def close(self) -> None:
        self._cache.close()

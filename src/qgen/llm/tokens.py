"""Count prompt tokens without calling a paid API.

Serves: RO3 | Phase 0.1.

A *token* is a sub-word unit that providers bill for. Counting tokens locally
lets a dry run estimate cost before any request is sent. OpenAI encodings come
from ``tiktoken``. If a model has no registered encoding (common for Kimi until
the name is pinned), the wrapper falls back to ``cl100k_base``. If the encoding
files are not on disk and cannot be downloaded, a deterministic regex split is
used so tests and dry runs never need the network. Live calls still prefer the
provider's reported usage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

import tiktoken

# Chat messages are billed with a small per-message overhead used by OpenAI's
# public counting recipe. These are tokenizer-format constants, not prices.
_TOKENS_PER_MESSAGE = 4
_TOKENS_PER_REPLY = 2
_FALLBACK_ENCODING = "cl100k_base"
_APPROX_NAME = "approx_regex"
_APPROX_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def encoding_for_model(model: str) -> tuple[tiktoken.Encoding | None, str]:
    """Return a tiktoken encoding and the encoding name actually used.

    ``encoding`` is None when only the offline regex fallback is available.
    """
    encoding: tiktoken.Encoding | None = None
    try:
        encoding = tiktoken.encoding_for_model(model)
        return encoding, encoding.name
    except KeyError:
        # Unknown model name (typical for a pinned Kimi id): use a common OpenAI encoding.
        encoding = None
    except Exception:  # noqa: BLE001  # encoding files may be missing or download may fail
        encoding = None
    try:
        encoding = tiktoken.get_encoding(_FALLBACK_ENCODING)
        return encoding, _FALLBACK_ENCODING
    except Exception:  # noqa: BLE001  # stay offline-safe for tests and dry runs
        return None, _APPROX_NAME


def _approx_count(text: str) -> int:
    if not text:
        return 0
    return len(_APPROX_RE.findall(text))


def count_text_tokens(model: str, text: str) -> int:
    """Count tokens in a single string."""
    encoding, _ = encoding_for_model(model)
    if encoding is None:
        return _approx_count(text or "")
    return len(encoding.encode(text or ""))


def count_chat_tokens(model: str, messages: Iterable[Mapping[str, Any]]) -> int:
    """Estimate chat-completion input tokens for ``messages``.

    This is a local estimate used for dry-run and pre-call budget checks.
    Live calls prefer the provider's reported usage when it is available.
    """
    encoding, _ = encoding_for_model(model)
    total = 0
    for message in messages:
        total += _TOKENS_PER_MESSAGE
        for key, value in message.items():
            if value is None:
                continue
            piece = str(value)
            total += len(encoding.encode(piece)) if encoding is not None else _approx_count(piece)
            if key == "name":
                total += 1
    total += _TOKENS_PER_REPLY
    return total

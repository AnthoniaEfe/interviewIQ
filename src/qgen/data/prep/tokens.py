"""Token counts for preprocessing budget estimates.

Serves: RO3 | Phase 0 preprocessing.

OpenAI models are counted with ``tiktoken`` through the shared LLM helper.
Unknown or non-OpenAI models (GLM, and previously Kimi) use the same helper's
approximate encoding fallback so estimates stay local and deterministic.
"""

from __future__ import annotations

from qgen.llm.tokens import count_chat_tokens, count_text_tokens, encoding_for_model


def count_tokens(text: str | None, *, model: str = "gpt-6-luna") -> int:
    """Count tokens in ``text`` for ``model`` without calling a provider."""
    return count_text_tokens(model, "" if text is None else str(text))


def count_message_tokens(messages: list[dict[str, str]], *, model: str = "gpt-6-luna") -> int:
    """Estimate chat-prompt tokens for a list of role/content messages."""
    return count_chat_tokens(model, messages)


def tokenizer_name(model: str) -> str:
    """Return the encoding name actually used for ``model``."""
    _, name = encoding_for_model(model)
    return name

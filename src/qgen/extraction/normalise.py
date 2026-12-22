"""Offset recovery, token snapping, and span cleanup.

Serves: RO1 | Phase 0.5.

Extractors that only return surface strings must recover character offsets
before scoring. Token snapping expands a match to SkillSpan whitespace tokens
so strict span F1 is not lost to a one-character boundary error.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from qgen.extraction.schema import SPAN_TYPES, Span


def _detokenise(tokens: Sequence[str]) -> str:
    return " ".join(str(token) for token in tokens)


def _token_offsets(tokens: Sequence[str]) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for index, token in enumerate(tokens):
        if index:
            cursor += 1
        start = cursor
        cursor += len(str(token))
        offsets.append((start, cursor))
    return offsets

_WORD_RE = re.compile(r"\S+")


def whitespace_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def sentence_tokens(text: str, tokens: Sequence[str] | None = None) -> list[str]:
    """Prefer stored SkillSpan tokens when they rebuild the sentence."""
    if tokens:
        rebuilt = _detokenise(tokens)
        if rebuilt == text:
            return [str(token) for token in tokens]
    return whitespace_tokens(text)


def offsets_for(text: str, tokens: Sequence[str]) -> list[tuple[int, int]]:
    if _detokenise(tokens) == text:
        return _token_offsets(tokens)
    found: list[tuple[int, int]] = []
    cursor = 0
    for token in tokens:
        start = text.find(token, cursor)
        if start < 0:
            start = cursor
        end = start + len(token)
        found.append((start, end))
        cursor = end
    return found


def locate_text(sentence: str, needle: str, *, used: set[tuple[int, int]] | None = None) -> tuple[int, int] | None:
    """Find ``needle`` in ``sentence``. Prefer unused exact matches, then casefold."""
    if not needle:
        return None
    used = used or set()
    for flags in (0, re.IGNORECASE):
        pattern = re.compile(re.escape(needle), flags)
        for match in pattern.finditer(sentence):
            span = (match.start(), match.end())
            if span not in used:
                return span
    return None


def snap_to_tokens(text: str, start: int, end: int, tokens: Sequence[str] | None = None) -> tuple[int, int]:
    """Expand ``[start, end)`` to covering whitespace/SkillSpan tokens."""
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))
    token_list = sentence_tokens(text, tokens)
    offsets = offsets_for(text, token_list)
    covered = [pair for pair in offsets if pair[0] < end and pair[1] > start]
    if not covered:
        return start, end
    return covered[0][0], covered[-1][1]


def clean_spans(text: str, spans: Sequence[Span], tokens: Sequence[str] | None = None) -> list[Span]:
    """Drop invalid spans, snap offsets, and remove exact duplicates."""
    cleaned: list[Span] = []
    seen: set[tuple[int, int, str]] = set()
    for span in spans:
        span_type = str(span.type).upper()
        if span_type not in SPAN_TYPES:
            continue
        start, end = snap_to_tokens(text, int(span.start), int(span.end), tokens)
        if start >= end:
            continue
        key = (start, end, span_type)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(Span(text=text[start:end], start=start, end=end, type=span_type))
    cleaned.sort(key=lambda item: (item.start, item.end, item.type))
    return cleaned


def resolve_overlaps(spans: Sequence[Span]) -> list[Span]:
    """Keep the longer span when two same-type spans overlap."""
    kept: list[Span] = []
    for span in sorted(spans, key=lambda item: (-(item.end - item.start), item.start, item.type)):
        conflict = False
        for other in kept:
            if other.type != span.type:
                continue
            if span.start < other.end and other.start < span.end:
                conflict = True
                break
        if not conflict:
            kept.append(span)
    kept.sort(key=lambda item: (item.start, item.end, item.type))
    return kept

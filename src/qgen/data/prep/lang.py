"""Language detection with a fixed seed.

Serves: RO3 | Phase 0 preprocessing.

A *language detector* guesses the dominant language of a string and returns a
confidence in ``[0, 1]``. The seed is fixed so repeated calls on the same text
return the same pair. ``langdetect`` is used when installed; otherwise a
deterministic script-and-stopword fallback is used.
"""

from __future__ import annotations

import re

_LATIN_RE = re.compile(r"[A-Za-z]")
_CYRILLIC_RE = re.compile(r"[А-Яа-яІіЇїЄєҐґ]")
_EN_HINTS = frozenset(
    {"the", "and", "with", "for", "experience", "developer", "engineer", "using"}
)


def _fallback_detect(text: str) -> tuple[str, float]:
    latin = len(_LATIN_RE.findall(text))
    cyrillic = len(_CYRILLIC_RE.findall(text))
    total = latin + cyrillic
    if total == 0:
        return "unknown", 0.0
    tokens = {token.lower() for token in re.findall(r"\w+", text, flags=re.UNICODE)}
    if cyrillic > latin:
        confidence = cyrillic / total
        return "uk", round(confidence, 4)
    confidence = latin / total
    if tokens & _EN_HINTS or latin:
        return "en", round(confidence, 4)
    return "unknown", 0.0


def detect_language(text: str | None, *, seed: int = 42) -> tuple[str, float]:
    """Return ``(language_code, confidence)`` for ``text``.

    ``seed`` is applied to ``langdetect`` when that library is installed.
    """
    value = "" if text is None else str(text).strip()
    if not value:
        return "unknown", 0.0
    try:
        from langdetect import DetectorFactory, detect_langs
    except ImportError:
        return _fallback_detect(value)

    DetectorFactory.seed = int(seed)
    try:
        ranked = detect_langs(value)
    except Exception:  # noqa: BLE001  # empty/numeric strings can fail inside langdetect
        return _fallback_detect(value)
    if not ranked:
        return _fallback_detect(value)
    best = ranked[0]
    return str(best.lang), round(float(best.prob), 4)

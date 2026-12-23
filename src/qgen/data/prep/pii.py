"""PII scrubbing and audit scans for CV/JD text.

Serves: RO3 | Phase 0 preprocessing.

*PII* is personally identifying information such as an email, phone number, or
person name. Scrubbers replace matches with stable placeholders and count each
entity type. ``scan_for_pii`` reports remaining matches without rewriting text.
spaCy PERSON labels become ``[NAME]`` when the configured model is installed.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Any

from qgen.data.anonymise import (
    EMAIL_RE,
    HANDLE_RE,
    HONORIFIC_NAME_RE,
    LABELLED_NAME_RE,
    PHONE_RE,
    SKYPE_RE,
    SOCIAL_URL_RE,
    URL_RE,
    _looks_like_phone,
    _redact_header_name,
)

# A contact needs a colon, or a hyphen followed by a handle that looks like an account.
# Hyphenated compounds such as Signal-R, signal-slot, and Viber-bot are not contacts.
MESSENGER_RE = re.compile(
    r"\b(?:skype|telegram|whatsapp|viber|signal|discord)"
    r"(?:"
    r"[ \t]*:[ \t]*@?[A-Za-z0-9._+][A-Za-z0-9._+\-]*"
    r"|[ \t]+-[ \t]+@?[A-Za-z0-9._+][A-Za-z0-9._+\-]*"
    r")",
    re.IGNORECASE,
)
TELEGRAM_HANDLE_RE = re.compile(r"(?<!\w)(?:t\.me/|telegram\.me/)[A-Za-z0-9_]{3,}", re.IGNORECASE)

# Partially masked numbers such as +61 4XX XXX XXX still identify a phone contact.
MASKED_PHONE_RE = re.compile(r"\+\d{1,3}[\s\-.]+[xX*\d]{1,4}(?:[\s\-.]+[xX*\d]{2,4}){2,4}")
EMPLOYER_RE = re.compile(
    r"\b(?:[A-Z][\w&.\-]*\s+){0,3}[A-Z][\w&.\-]*\s+"
    r"(?:Inc\.?|LLC|Ltd\.?|GmbH|OÜ|OU|Corp\.?|Corporation|Limited|S\.A\.|BV|PLC|LLP)\b"
)
ENTITY_ORDER = ("EMAIL", "URL", "HANDLE", "MESSENGER", "PHONE", "NAME")


def _count_sub(pattern: re.Pattern[str], text: str, placeholder: str) -> tuple[str, int]:
    matches = list(pattern.finditer(text))
    if not matches:
        return text, 0
    return pattern.sub(placeholder, text), len(matches)


def _scrub_phones(text: str) -> tuple[str, int]:
    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        raw = match.group(0)
        if _looks_like_phone(raw):
            count += 1
            return "[PHONE]"
        return raw

    return PHONE_RE.sub(replace, text), count


@lru_cache(maxsize=1)
def _spacy_nlp(model_name: str) -> Any | None:
    try:
        import spacy
    except ImportError:
        return None
    try:
        return spacy.load(model_name)
    except OSError:
        return None


def _scrub_spacy_names(text: str, model_name: str) -> tuple[str, int]:
    nlp = _spacy_nlp(model_name)
    if nlp is None or not text:
        return text, 0
    doc = nlp(text)
    spans = [(ent.start_char, ent.end_char) for ent in doc.ents if ent.label_ == "PERSON"]
    if not spans:
        return text, 0
    pieces: list[str] = []
    cursor = 0
    for start, end in spans:
        pieces.append(text[cursor:start])
        pieces.append("[NAME]")
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces), len(spans)


def _scrub_regex_names(text: str) -> tuple[str, int]:
    count = 0
    labelled = list(LABELLED_NAME_RE.finditer(text))
    text = LABELLED_NAME_RE.sub("[NAME]", text)
    count += len(labelled)
    honorific = list(HONORIFIC_NAME_RE.finditer(text))
    text = HONORIFIC_NAME_RE.sub("[NAME]", text)
    count += len(honorific)
    before = text
    text = _redact_header_name(text)
    if text != before:
        count += 1
    return text, count


def scrub_pii(
    text: str | None,
    *,
    spacy_model: str = "en_core_web_sm",
    use_spacy: bool = True,
) -> tuple[str, dict[str, int]]:
    """Return scrubbed text and a count per entity type. Deterministic."""
    value = "" if text is None else str(text)
    counts = {name: 0 for name in ENTITY_ORDER}

    value, counts["EMAIL"] = _count_sub(EMAIL_RE, value, "[EMAIL]")
    value, url_count = _count_sub(URL_RE, value, "[URL]")
    value, social_count = _count_sub(SOCIAL_URL_RE, value, "[URL]")
    value, telegram_count = _count_sub(TELEGRAM_HANDLE_RE, value, "[URL]")
    counts["URL"] = url_count + social_count + telegram_count
    value, messenger_a = _count_sub(MESSENGER_RE, value, "[HANDLE]")
    value, messenger_b = _count_sub(SKYPE_RE, value, "[HANDLE]")
    counts["MESSENGER"] = messenger_a + messenger_b
    value, counts["HANDLE"] = _count_sub(HANDLE_RE, value, "[HANDLE]")
    value, masked = _count_sub(MASKED_PHONE_RE, value, "[PHONE]")
    value, counts["PHONE"] = _scrub_phones(value)
    counts["PHONE"] += masked

    value, _ = _count_sub(EMPLOYER_RE, value, "[COMPANY]")

    name_count = 0
    if use_spacy:
        value, spacy_names = _scrub_spacy_names(value, spacy_model)
        name_count += spacy_names
    value, regex_names = _scrub_regex_names(value)
    name_count += regex_names
    counts["NAME"] = name_count
    return value, counts


def scan_for_pii(
    text: str | None,
    *,
    spacy_model: str = "en_core_web_sm",
    use_spacy: bool = True,
) -> dict[str, Any]:
    """Find PII spans for audits without returning a rewritten document."""
    value = "" if text is None else str(text)
    findings: dict[str, list[str]] = {name: [] for name in ENTITY_ORDER}
    findings["EMAIL"] = [match.group(0) for match in EMAIL_RE.finditer(value)]
    findings["URL"] = (
        [match.group(0) for match in URL_RE.finditer(value)]
        + [match.group(0) for match in SOCIAL_URL_RE.finditer(value)]
        + [match.group(0) for match in TELEGRAM_HANDLE_RE.finditer(value)]
    )
    findings["MESSENGER"] = [match.group(0) for match in MESSENGER_RE.finditer(value)]
    findings["HANDLE"] = [match.group(0) for match in HANDLE_RE.finditer(value)]
    masked_phones = [match.group(0) for match in MASKED_PHONE_RE.finditer(value)]
    phone_text = MASKED_PHONE_RE.sub("[PHONE]", value)
    findings["PHONE"] = masked_phones + [
        match.group(0) for match in PHONE_RE.finditer(phone_text) if _looks_like_phone(match.group(0))
    ]
    names = [match.group(0) for match in LABELLED_NAME_RE.finditer(value)]
    names.extend(match.group(0) for match in HONORIFIC_NAME_RE.finditer(value))
    if use_spacy:
        nlp = _spacy_nlp(spacy_model)
        if nlp is not None and value:
            names.extend(ent.text for ent in nlp(value).ents if ent.label_ == "PERSON")
    findings["NAME"] = names
    counts = {key: len(items) for key, items in findings.items()}
    return {
        "counts": counts,
        "findings": findings,
        "total": int(sum(counts.values())),
        "spacy_available": _spacy_nlp(spacy_model) is not None if use_spacy else False,
    }


def merge_counts(rows: list[dict[str, int]]) -> dict[str, int]:
    total: Counter[str] = Counter()
    for row in rows:
        total.update(row)
    return dict(total)

"""Deterministic PII redaction for CV and JD text.

Serves: RO1, RO3 | Phase 0.3.

*Anonymisation* replaces personal identifiers with stable placeholders so later
pipeline steps can use the text without exposing emails, phones, URLs, social
handles, or person names. The same input always yields the same output. This
module uses regular expressions only: spaCy is not installed in the current
environment, so free-text names that do not match a labelled, honorific, or
first-line header pattern may remain. A seeded audit sample is written for
manual review.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
URL_RE = re.compile(
    r"\b(?:https?://|www\.)(?![.\s]*$)[^\s<>()]*[A-Za-z0-9][^\s<>()]*",
    re.IGNORECASE,
)
# Profile paths that identify a person even without a scheme.
SOCIAL_URL_RE = re.compile(
    r"\b(?:linkedin\.com/(?:in|pub)/|github\.com/|t\.me/|telegram\.me/|"
    r"facebook\.com/|fb\.com/|twitter\.com/|x\.com/|instagram\.com/)"
    r"[A-Za-z0-9._\-/]+",
    re.IGNORECASE,
)
HANDLE_RE = re.compile(r"(?<![\w.])@[A-Za-z0-9_]{2,30}\b")
SKYPE_RE = re.compile(
    r"\b(?:skype|telegram|whatsapp)(?:[ \t]*:[ \t]*@?[A-Za-z0-9._+][A-Za-z0-9._+\-]*|[ \t]+-[ \t]+@?[A-Za-z0-9._+][A-Za-z0-9._+\-]*)",
    re.IGNORECASE,
)
# Require enough digits to avoid years and version numbers such as 2019-2021 or 3.11.2.
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s\-.]*)?(?:\(?\d{2,4}\)?[\s\-.]*){2,4}\d{2,4}(?!\w)"
)
LABELLED_NAME_RE = re.compile(
    r"\b(?:full\s+name|candidate\s+name|contact\s+person|my\s+name\s+is|"
    r"(?<!organization\s)(?<!organisation\s)(?<!company\s)(?<!project\s)(?<!product\s)(?<!file\s)(?<!user\s)name)"
    r"\s*[:\-]\s*"
    r"([A-ZÀ-ÖØ-ÞА-ЯІЇЄҐ][\w'’\-]+(?:\s+[A-ZÀ-ÖØ-ÞА-ЯІЇЄҐ][\w'’\-]+){0,3})",
    re.IGNORECASE,
)
HONORIFIC_NAME_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+"
    r"[A-ZÀ-ÖØ-ÞА-ЯІЇЄҐ][\w'’\-]+(?:\s+[A-ZÀ-ÖØ-ÞА-ЯІЇЄҐ][\w'’\-]+){0,2}"
)
TWO_TOKEN_NAME_RE = re.compile(
    r"\b([A-ZÀ-ÖØ-ÞА-ЯІЇЄҐ][a-zà-öø-ÿа-яіїєґ'’\-]{1,30})\s+"
    r"([A-ZÀ-ÖØ-ÞА-ЯІЇЄҐ][a-zà-öø-ÿа-яіїєґ'’\-]{1,30})\b"
)

# Tokens that look capitalised in CVs/JDs but are roles, places, or tech, not names.
NAME_STOPWORDS = frozenset(
    {
        "senior",
        "junior",
        "middle",
        "lead",
        "principal",
        "staff",
        "chief",
        "head",
        "software",
        "hardware",
        "full",
        "stack",
        "front",
        "back",
        "end",
        "web",
        "mobile",
        "data",
        "machine",
        "learning",
        "project",
        "product",
        "program",
        "delivery",
        "quality",
        "assurance",
        "business",
        "system",
        "systems",
        "network",
        "security",
        "cloud",
        "devops",
        "developer",
        "engineer",
        "manager",
        "analyst",
        "architect",
        "designer",
        "consultant",
        "specialist",
        "administrator",
        "director",
        "officer",
        "intern",
        "trainee",
        "python",
        "java",
        "javascript",
        "react",
        "angular",
        "node",
        "linux",
        "windows",
        "android",
        "united",
        "states",
        "kingdom",
        "new",
        "york",
        "san",
        "francisco",
        "los",
        "angeles",
        "hong",
        "kong",
        "south",
        "north",
        "latin",
        "eastern",
        "western",
        "remote",
        "office",
        "team",
        "human",
        "resources",
        "computer",
        "science",
        "information",
        "technology",
        "bachelor",
        "master",
        "degree",
        "university",
        "institute",
        "college",
        "looking",
        "experience",
        "responsibilities",
        "requirements",
        "about",
        "company",
        "client",
        "ukraine",
        "kyiv",
        "kiev",
        "lviv",
        "kharkiv",
        "odesa",
        "odessa",
        "dnipro",
        "poland",
        "germany",
        "english",
        "ukrainian",
        "russian",
    }
)


def _digit_count(value: str) -> int:
    return sum(ch.isdigit() for ch in value)


def _looks_like_phone(value: str) -> bool:
    digits = _digit_count(value)
    if digits < 9 or digits > 15:
        return False
    # Pure year ranges such as 2018-2022 have 8 digits and a single hyphen.
    stripped = value.strip()
    if re.fullmatch(r"\d{4}\s*[-–]\s*\d{4}", stripped):
        return False
    # Salary bands such as 45000 - 80000 or 12.000-18.000.
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+\s*[-–]\s*\d{1,3}(?:[.,]\d{3})+", stripped):
        return False
    if re.fullmatch(r"\d{4,6}\s*[-–]\s*\d{4,6}", stripped):
        return False
    return True


def _redact_phones(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        return "[PHONE]" if _looks_like_phone(raw) else raw

    return PHONE_RE.sub(replace, text)


def _header_name_candidate(line: str) -> bool:
    """True when a short first line looks like a person-name header, not a job title."""
    stripped = line.strip()
    if not stripped or len(stripped) > 40:
        return False
    match = TWO_TOKEN_NAME_RE.fullmatch(stripped)
    if match is None:
        return False
    first, second = match.group(1), match.group(2)
    return first.lower() not in NAME_STOPWORDS and second.lower() not in NAME_STOPWORDS


def _redact_header_name(text: str) -> str:
    """Redact a person name only when it occupies the first non-empty line.

    Applying a two-token capitalisation rule to the whole document over-redacts
    product names such as ``Spring Boot``. Header-only matching is narrower and
    is why a manual audit sample is still required.
    """
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        ending = ""
        body = line
        if body.endswith("\r\n"):
            body, ending = body[:-2], "\r\n"
        elif body.endswith("\n"):
            body, ending = body[:-1], "\n"
        if _header_name_candidate(body):
            lines[index] = "[NAME]" + ending
        break
    return "".join(lines)


def _redact_literals(text: str, literals: Iterable[str]) -> str:
    cleaned = text
    ordered = sorted({item.strip() for item in literals if item and item.strip()}, key=len, reverse=True)
    for literal in ordered:
        if len(literal) < 2:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(literal)}(?!\w)", re.IGNORECASE)
        cleaned = pattern.sub("[COMPANY]", cleaned)
    return cleaned


def anonymise_text(text: str | None, *, extra_literals: Iterable[str] | None = None) -> str:
    """Replace identifiers in ``text`` with deterministic placeholders.

    ``extra_literals`` are record-specific strings such as a JD company name.
    """
    if text is None:
        return ""
    cleaned = str(text)
    if extra_literals:
        cleaned = _redact_literals(cleaned, extra_literals)
    cleaned = EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = URL_RE.sub("[URL]", cleaned)
    cleaned = SOCIAL_URL_RE.sub("[URL]", cleaned)
    cleaned = SKYPE_RE.sub("[HANDLE]", cleaned)
    cleaned = HANDLE_RE.sub("[HANDLE]", cleaned)
    cleaned = _redact_phones(cleaned)
    cleaned = LABELLED_NAME_RE.sub("[NAME]", cleaned)
    cleaned = HONORIFIC_NAME_RE.sub("[NAME]", cleaned)
    cleaned = _redact_header_name(cleaned)
    return cleaned

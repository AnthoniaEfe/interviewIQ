"""Unicode, markup, and lexical normalisation for CV/JD text.

Serves: RO3 | Phase 0 preprocessing.

*NFKC* folds compatibility characters (for example full-width letters) onto a
canonical form. *Mojibake* is text that was decoded with the wrong character
set, such as ``cafÃ©`` instead of ``café``. *Lexical form* is a lowercase,
punctuation-normalised string used for matching, not for prompts.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Mapping

try:
    import ftfy
except ImportError:  # pragma: no cover - optional until the environment is filled
    ftfy = None

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_CODE_RE = re.compile(r"`{1,3}([^`]*)`{1,3}")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_|~~)")
_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PUNCT_RE = re.compile(r"[^\w\s.+#/-]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

# Common UTF-8 bytes that were misread as Latin-1 / Windows-1252.
_MOJIBAKE_HINTS = ("Ã", "Â", "â€", "ðŸ", "Ð", "Ñ")


def _fallback_mojibake(text: str) -> str:
    if not any(hint in text for hint in _MOJIBAKE_HINTS):
        return text
    for encoding in ("latin-1", "cp1252"):
        try:
            repaired = text.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if repaired != text:
            return repaired
    return text


def normalise_unicode(text: str | None) -> str:
    """Repair mojibake, then apply NFKC normalisation."""
    if text is None:
        return ""
    value = str(text)
    if value.isascii():
        return value
    if ftfy is not None:
        value = ftfy.fix_text(value)
    else:
        value = _fallback_mojibake(value)
    return unicodedata.normalize("NFKC", value)


def clean_whitespace(text: str | None) -> str:
    """Collapse runs of spaces and blank lines; strip ends."""
    if text is None:
        return ""
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    value = _WHITESPACE_RE.sub(" ", value)
    value = "\n".join(line.strip() for line in value.split("\n"))
    value = _MULTI_NEWLINE_RE.sub("\n\n", value)
    return value.strip()


def strip_html_markdown(text: str | None) -> str:
    """Remove HTML tags and light Markdown markers; keep the visible words."""
    if text is None:
        return ""
    value = html.unescape(str(text))
    value = _HTML_TAG_RE.sub(" ", value)
    value = _MD_LINK_RE.sub(r"\1", value)
    value = _MD_CODE_RE.sub(r"\1", value)
    value = _MD_HEADING_RE.sub("", value)
    value = _MD_EMPHASIS_RE.sub("", value)
    return value


def light_clean(text: str | None) -> str:
    """Case-preserving clean: unicode, markup, then whitespace."""
    return clean_whitespace(strip_html_markdown(normalise_unicode(text)))


def lexical_form(text: str | None, aliases: Mapping[str, str] | None = None) -> str:
    """Lowercase matching form with punctuation normalised and aliases applied.

    Aliases are a matching aid only. Prompt text must keep the original wording.
    When ``aliases`` is omitted, approved rows from ``configs/skill_aliases.yaml``
    are used. Until the candidate CSV is approved, that map is empty.
    """
    from qgen.data.prep.aliases import apply_aliases, load_approved_aliases

    value = light_clean(text).lower()
    mapping = load_approved_aliases() if aliases is None else aliases
    value = apply_aliases(value, mapping)
    value = value.replace("c++", "cplusplus").replace("c#", "csharp")
    value = _PUNCT_RE.sub(" ", value)
    value = _SPACE_RE.sub(" ", value)
    return value.strip()

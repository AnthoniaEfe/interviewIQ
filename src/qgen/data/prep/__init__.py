"""Reusable Phase 0 preprocessing utilities. Serves: RO3."""

from qgen.data.prep.aliases import apply_aliases, apply_aliases_for_matching, load_approved_aliases
from qgen.data.prep.dedupe import dedupe_records, exact_dedupe, near_duplicate_clusters
from qgen.data.prep.lang import detect_language
from qgen.data.prep.manifest import write_manifest
from qgen.data.prep.pii import scan_for_pii, scrub_pii
from qgen.data.prep.text import (
    clean_whitespace,
    lexical_form,
    light_clean,
    normalise_unicode,
    strip_html_markdown,
)
from qgen.data.prep.tokens import count_tokens

__all__ = [
    "apply_aliases",
    "apply_aliases_for_matching",
    "clean_whitespace",
    "count_tokens",
    "dedupe_records",
    "detect_language",
    "exact_dedupe",
    "lexical_form",
    "light_clean",
    "load_approved_aliases",
    "near_duplicate_clusters",
    "normalise_unicode",
    "scan_for_pii",
    "scrub_pii",
    "strip_html_markdown",
    "write_manifest",
]

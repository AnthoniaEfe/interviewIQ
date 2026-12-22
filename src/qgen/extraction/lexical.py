"""Dictionary skill extractor built from SkillSpan TRAIN only.

Serves: RO1 | Phase 0.5.

A *lexicon* is a list of phrases seen as labelled spans. Matching uses the
longest token n-gram whose lexical form is in the train lexicon. Dev and test
labels are never added to the dictionary.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from qgen.data.prep.text import lexical_form
from qgen.extraction.normalise import offsets_for, sentence_tokens
from qgen.extraction.schema import Span

_KEEP_RE = re.compile(r"[a-z0-9]", re.IGNORECASE)


def load_train_lexicon(path: Path) -> dict[str, str]:
    """Return lexical-form → type. Ties prefer the more frequent SkillSpan type."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    lexicon: dict[str, str] = {}
    for key, meta in raw.items():
        phrase = str(key).strip()
        if not phrase or not _KEEP_RE.search(phrase):
            continue
        if isinstance(meta, Mapping):
            skill_count = int(meta.get("skill_count", 0))
            knowledge_count = int(meta.get("knowledge_count", 0))
            span_type = "SKILL" if skill_count > knowledge_count else str(meta.get("type", "KNOWLEDGE"))
            if skill_count == knowledge_count:
                span_type = str(meta.get("type", "KNOWLEDGE"))
        else:
            span_type = "KNOWLEDGE"
        lexicon[phrase] = span_type if span_type in {"SKILL", "KNOWLEDGE"} else "KNOWLEDGE"
    return lexicon


class LexicalExtractor:
    """Longest-match dictionary extractor."""

    name = "lexical"

    def __init__(self, lexicon: Mapping[str, str]) -> None:
        self.lexicon = dict(lexicon)
        self.max_tokens = max((len(key.split()) for key in self.lexicon), default=1)

    @classmethod
    def from_lexicon_file(cls, path: Path) -> "LexicalExtractor":
        return cls(load_train_lexicon(path))

    def extract(self, sentences: Sequence[Mapping[str, Any]]) -> list[list[Span]]:
        return [self._extract_one(sentence) for sentence in sentences]

    def _extract_one(self, sentence: Mapping[str, Any]) -> list[Span]:
        text = "" if sentence.get("text") is None else str(sentence["text"])
        tokens = sentence_tokens(text, sentence.get("tokens"))
        offsets = offsets_for(text, tokens)
        spans: list[Span] = []
        index = 0
        while index < len(tokens):
            matched = None
            limit = min(self.max_tokens, len(tokens) - index)
            for width in range(limit, 0, -1):
                piece = tokens[index : index + width]
                key = lexical_form(" ".join(piece), aliases={})
                if key in self.lexicon:
                    start = offsets[index][0]
                    end = offsets[index + width - 1][1]
                    matched = Span(
                        text=text[start:end],
                        start=start,
                        end=end,
                        type=self.lexicon[key],
                    )
                    index += width
                    break
            if matched is None:
                index += 1
            else:
                spans.append(matched)
        return spans

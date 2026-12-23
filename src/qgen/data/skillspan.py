"""Inspect and convert the official SkillSpan splits.

Serves: RO1 | Phase 0 preprocessing.

*BIO* tagging marks the Beginning, Inside, and Outside of a labelled span.
SkillSpan stores two BIO layers: SKILL and KNOWLEDGE. *Detokenisation* rebuilds
a sentence string from tokens so later extractors can use character offsets.
The documented rule is: join tokens with a single ASCII space. That rule makes
``text[start:end]`` identical to the space-joined span tokens.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from qgen.config import find_project_root, load_yaml
from qgen.data.loaders import dataset_dir, load_skillspan_conll, load_skillspan_json
from qgen.data.prep.manifest import write_manifest
from qgen.data.prep.text import lexical_form

SPLITS = ("train", "dev", "test")
SOURCES = ("house", "tech")
SPAN_TYPES = {"tags_skill": "SKILL", "tags_knowledge": "KNOWLEDGE"}
DEV_SLICE_N = 50
DETOKENISATION_RULE = "Join tokens with a single ASCII space; no punctuation reattachment."


class SkillSpanOffsetError(ValueError):
    """Raised when a converted span does not match the rebuilt sentence text."""


def processed_dir(project_root: Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else find_project_root()
    path = root / "data" / "processed"
    path.mkdir(parents=True, exist_ok=True)
    return path


def interim_dir(project_root: Path | None = None) -> Path:
    root = Path(project_root) if project_root is not None else find_project_root()
    path = root / "data" / "interim"
    path.mkdir(parents=True, exist_ok=True)
    return path


def detokenise(tokens: Sequence[str]) -> str:
    """Rebuild sentence text with the documented single-space rule."""
    return " ".join(str(token) for token in tokens)


def token_offsets(tokens: Sequence[str]) -> list[tuple[int, int]]:
    """Return character offsets for each token in ``detokenise(tokens)``."""
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for index, token in enumerate(tokens):
        if index:
            cursor += 1
        start = cursor
        cursor += len(str(token))
        offsets.append((start, cursor))
    return offsets


def _is_begin(tag: str) -> bool:
    return tag == "B" or tag.startswith("B-")


def _is_inside(tag: str) -> bool:
    return tag == "I" or tag.startswith("I-")


def bio_to_token_spans(tags: Sequence[str]) -> tuple[list[tuple[int, int]], int]:
    """Convert one BIO tag sequence to half-open token spans.

    An ``I`` tag with no preceding ``B``/``I`` is treated as a new span and
    counted as an orphan. The official test split contains one such skill tag.
    """
    spans: list[tuple[int, int]] = []
    start: int | None = None
    orphan_i = 0
    padded = list(tags) + ["O"]
    prev = "O"
    for index, raw in enumerate(padded):
        tag = str(raw)
        if _is_begin(tag):
            if start is not None:
                spans.append((start, index))
            start = index
        elif _is_inside(tag):
            if start is None or not (_is_begin(prev) or _is_inside(prev)):
                orphan_i += 1
                if start is not None:
                    spans.append((start, index))
                start = index
        else:
            if start is not None:
                spans.append((start, index))
                start = None
        prev = tag
    return spans, orphan_i


def token_spans_to_bio(n_tokens: int, spans: Sequence[tuple[int, int]]) -> list[str]:
    """Convert token spans back to compact BIO tags."""
    tags = ["O"] * n_tokens
    for start, end in spans:
        if start < 0 or end > n_tokens or start >= end:
            raise ValueError(f"Invalid token span {(start, end)} for length {n_tokens}")
        tags[start] = "B"
        for index in range(start + 1, end):
            tags[index] = "I"
    return tags


def _odd_token(token: str) -> bool:
    for char in token:
        category = unicodedata.category(char)
        if category.startswith("C") and char not in {"\t"}:
            return True
        if ord(char) > 127 and category[0] not in {"L", "N", "P", "Z"}:
            return True
        if char in {"•", "☞", "⌲", "·", "\u200d"}:
            return True
    return False


def inspect_skillspan(project_root: Path | None = None) -> dict[str, Any]:
    """Measure official SkillSpan files. Does not write processed conversions."""
    root = Path(project_root) if project_root is not None else find_project_root()
    report: dict[str, Any] = {
        "format": {
            "json": "JSON Lines: idx, tokens, tags_skill, tags_knowledge, source",
            "conll": "token, skill tag, knowledge tag; blank line separates sentences",
            "json_tags": ["B", "I", "O"],
            "conll_tags": ["B-Skill", "I-Skill", "B-Knowledge", "I-Knowledge", "O"],
            "label_scheme": "BIO with two layers: SKILL and KNOWLEDGE",
        },
        "splits": {},
        "conll_sentence_counts": {},
        "detokenisation_rule": DETOKENISATION_RULE,
    }
    for split in SPLITS:
        rows = load_skillspan_json(split, root)
        source_counts = Counter(str(row.get("source")) for row in rows)
        n_tokens = 0
        skill_lens: list[int] = []
        know_lens: list[int] = []
        orphan_i = 0
        overlap_tokens = 0
        nested = 0
        partial_overlap = 0
        odd = Counter()
        texts = Counter()
        tagset = Counter()
        for row in rows:
            tokens = [str(token) for token in row["tokens"]]
            n_tokens += len(tokens)
            texts[detokenise(tokens)] += 1
            for token in tokens:
                if _odd_token(token):
                    odd[token] += 1
            skill_spans, o1 = bio_to_token_spans(row["tags_skill"])
            know_spans, o2 = bio_to_token_spans(row["tags_knowledge"])
            orphan_i += o1 + o2
            skill_lens.extend(end - start for start, end in skill_spans)
            know_lens.extend(end - start for start, end in know_spans)
            for tag in list(row["tags_skill"]) + list(row["tags_knowledge"]):
                tagset[str(tag)] += 1
            skill_tok = {index for start, end in skill_spans for index in range(start, end)}
            know_tok = {index for start, end in know_spans for index in range(start, end)}
            overlap_tokens += len(skill_tok & know_tok)
            for s1, e1 in skill_spans:
                for s2, e2 in know_spans:
                    contained = (s1 <= s2 and e2 <= e1) or (s2 <= s1 and e1 <= e2)
                    disjoint = e1 <= s2 or e2 <= s1
                    if contained and (s1, e1) != (s2, e2):
                        nested += 1
                    elif not disjoint and not contained:
                        partial_overlap += 1
        report["splits"][split] = {
            "sentences": len(rows),
            "source": dict(source_counts),
            "unique_idx": len({row.get("idx") for row in rows}),
            "tokens": n_tokens,
            "skill_spans": len(skill_lens),
            "knowledge_spans": len(know_lens),
            "avg_skill_span_len": (sum(skill_lens) / len(skill_lens)) if skill_lens else None,
            "avg_knowledge_span_len": (sum(know_lens) / len(know_lens)) if know_lens else None,
            "orphan_i_tags": orphan_i,
            "skill_knowledge_overlap_tokens": overlap_tokens,
            "nested_cross_type_spans": nested,
            "partial_overlap_cross_type_spans": partial_overlap,
            "duplicate_sentence_extra": int(sum(count - 1 for count in texts.values() if count > 1)),
            "unique_sentence_texts": len(texts),
            "tag_counts": dict(tagset),
            "odd_token_types": len(odd),
            "odd_token_occurrences": int(sum(odd.values())),
            "odd_token_examples": [{"token": token, "count": count} for token, count in odd.most_common(12)],
        }
        report["conll_sentence_counts"][split] = {
            source: len(load_skillspan_conll(source, split, root)) for source in SOURCES
        }
    return report


def anonymise_tokens(tokens: Sequence[str]) -> list[str]:
    """Replace tokens covered by a PII match. Token count stays the same."""
    from qgen.data.anonymise import EMAIL_RE, HANDLE_RE, HONORIFIC_NAME_RE, LABELLED_NAME_RE, PHONE_RE, SKYPE_RE, SOCIAL_URL_RE, URL_RE, _looks_like_phone
    from qgen.data.prep.pii import MASKED_PHONE_RE, MESSENGER_RE, TELEGRAM_HANDLE_RE

    values = [str(token) for token in tokens]
    text = detokenise(values)
    offsets = token_offsets(values)
    replacements: dict[int, str] = {}

    def cover(pattern: re.Pattern[str], placeholder: str, predicate=None) -> None:
        for match in pattern.finditer(text):
            if predicate is not None and not predicate(match.group(0)):
                continue
            start, end = match.span()
            for index, (tok_start, tok_end) in enumerate(offsets):
                if tok_start < end and tok_end > start:
                    replacements.setdefault(index, placeholder)

    cover(EMAIL_RE, "[EMAIL]")
    cover(URL_RE, "[URL]")
    cover(SOCIAL_URL_RE, "[URL]")
    cover(TELEGRAM_HANDLE_RE, "[URL]")
    cover(MESSENGER_RE, "[HANDLE]")
    cover(SKYPE_RE, "[HANDLE]")
    cover(HANDLE_RE, "[HANDLE]")
    cover(MASKED_PHONE_RE, "[PHONE]")
    cover(PHONE_RE, "[PHONE]", _looks_like_phone)
    cover(LABELLED_NAME_RE, "[NAME]")
    cover(HONORIFIC_NAME_RE, "[NAME]")
    return [replacements.get(index, token) for index, token in enumerate(values)]


def sentence_to_record(row: Mapping[str, Any], *, split: str, row_index: int) -> dict[str, Any]:
    """Convert one official JSON sentence to the processed span record."""
    tokens = anonymise_tokens([str(token) for token in row["tokens"]])
    text = detokenise(tokens)
    offsets = token_offsets(tokens)
    spans: list[dict[str, Any]] = []
    for tag_key, span_type in SPAN_TYPES.items():
        token_spans, _ = bio_to_token_spans(row[tag_key])
        for start_tok, end_tok in token_spans:
            start = offsets[start_tok][0]
            end = offsets[end_tok - 1][1]
            span_text = detokenise(tokens[start_tok:end_tok])
            if text[start:end] != span_text:
                raise SkillSpanOffsetError(
                    f"Offset mismatch in {split} row {row_index}: "
                    f"{text[start:end]!r} != {span_text!r}"
                )
            spans.append(
                {
                    "start": start,
                    "end": end,
                    "text": span_text,
                    "type": span_type,
                }
            )
    spans.sort(key=lambda item: (item["start"], item["end"], item["type"]))
    source = str(row.get("source") or "")
    idx = row.get("idx")
    return {
        "id": f"{split}-{row_index:05d}",
        "split": split,
        "source": source,
        "idx": idx,
        "tokens": tokens,
        "text": text,
        "spans": spans,
    }


def validate_record_offsets(record: Mapping[str, Any]) -> None:
    text = str(record["text"])
    tokens = list(record["tokens"])
    if detokenise(tokens) != text:
        raise SkillSpanOffsetError(f"{record.get('id')} text does not match detokenised tokens")
    for span in record["spans"]:
        extracted = text[int(span["start"]) : int(span["end"])]
        if extracted != span["text"]:
            raise SkillSpanOffsetError(
                f"{record.get('id')} span {span} extracted {extracted!r}"
            )


def build_train_lexicon(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a normalised span lexicon from TRAIN records only."""
    counts: dict[str, Counter[str]] = {}
    for record in records:
        if record.get("split") != "train":
            raise ValueError("Lexicon builder received a non-train record.")
        for span in record["spans"]:
            key = lexical_form(str(span["text"]), aliases={})
            if not key:
                continue
            counts.setdefault(key, Counter())[str(span["type"])] += 1
    lexicon: dict[str, Any] = {}
    for key, type_counts in sorted(counts.items()):
        skill_n = int(type_counts.get("SKILL", 0))
        know_n = int(type_counts.get("KNOWLEDGE", 0))
        span_type = "SKILL" if skill_n > know_n else "KNOWLEDGE"
        if skill_n == know_n:
            span_type = "SKILL" if skill_n else "KNOWLEDGE"
        lexicon[key] = {
            "type": span_type,
            "count": skill_n + know_n,
            "skill_count": skill_n,
            "knowledge_count": know_n,
        }
    return lexicon


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def convert_skillspan(project_root: Path | None = None) -> dict[str, Any]:
    """Inspect, convert official splits, validate offsets, and write artefacts."""
    root = Path(project_root) if project_root is not None else find_project_root()
    inspect_report = inspect_skillspan(root)
    inspect_path = interim_dir(root) / "skillspan_inspect.json"
    inspect_path.write_text(json.dumps(inspect_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    seed = int(load_yaml(root / "configs" / "data.yaml").get("seed", 42))
    out_dir = processed_dir(root)
    converted: dict[str, list[dict[str, Any]]] = {}
    n_spans = 0
    for split in SPLITS:
        rows = load_skillspan_json(split, root)
        records = [sentence_to_record(row, split=split, row_index=index) for index, row in enumerate(rows)]
        for record in records:
            validate_record_offsets(record)
            n_spans += len(record["spans"])
        converted[split] = records
        _write_jsonl(out_dir / f"skillspan_{split}.jsonl", records)

    lexicon = build_train_lexicon(converted["train"])
    lexicon_path = out_dir / "skillspan_lexicon.json"
    lexicon_path.write_text(json.dumps(lexicon, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rng = random.Random(seed)
    dev_records = list(converted["dev"])
    slice_n = min(DEV_SLICE_N, len(dev_records))
    slice_records = rng.sample(dev_records, slice_n) if slice_n else []
    slice_records.sort(key=lambda item: str(item["id"]))
    slice_path = out_dir / "skillspan_dev_slice50.jsonl"
    _write_jsonl(slice_path, slice_records)

    input_files = [dataset_dir("skillspan", root) / "json" / f"{split}.json" for split in SPLITS]
    output_files = [
        out_dir / "skillspan_train.jsonl",
        out_dir / "skillspan_dev.jsonl",
        out_dir / "skillspan_test.jsonl",
        lexicon_path,
        slice_path,
        inspect_path,
    ]
    step_counts = [
        {"step": "inspect", "sentences": {split: inspect_report["splits"][split]["sentences"] for split in SPLITS}},
        {
            "step": "convert",
            "sentences": {split: len(converted[split]) for split in SPLITS},
            "spans_validated": n_spans,
        },
        {"step": "lexicon_train_only", "entries": len(lexicon)},
        {"step": "dev_slice50", "sentences": len(slice_records), "seed": seed},
    ]
    manifest = write_manifest(
        out_dir / "skillspan.manifest.json",
        project_root=root,
        input_files=input_files,
        output_files=output_files,
        config={"seed": seed, "detokenisation_rule": DETOKENISATION_RULE, "splits": list(SPLITS)},
        step_counts=step_counts,
        extra={
            "duplicates_recorded_not_dropped": {
                split: inspect_report["splits"][split]["duplicate_sentence_extra"] for split in SPLITS
            },
            "offset_validation": "100% of spans matched text[start:end]",
        },
    )
    return {
        "inspect": inspect_report,
        "n_spans_validated": n_spans,
        "lexicon_entries": len(lexicon),
        "dev_slice": len(slice_records),
        "manifest": manifest,
        "outputs": [str(path.relative_to(root)) for path in output_files],
    }

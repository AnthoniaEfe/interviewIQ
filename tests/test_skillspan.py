"""SkillSpan conversion tests: BIO round-trip, offsets, train-only lexicon."""

from __future__ import annotations

import json
from pathlib import Path

from qgen.data.skillspan import (
    bio_to_token_spans,
    build_train_lexicon,
    convert_skillspan,
    sentence_to_record,
    token_spans_to_bio,
    validate_record_offsets,
)


def test_bio_spans_round_trip() -> None:
    tags = ["O", "B", "I", "I", "O", "B", "O"]
    spans, orphan = bio_to_token_spans(tags)
    assert orphan == 0
    assert spans == [(1, 4), (5, 6)]
    assert token_spans_to_bio(len(tags), spans) == tags


def test_orphan_inside_tag_starts_a_span() -> None:
    tags = ["O", "I", "I", "O"]
    spans, orphan = bio_to_token_spans(tags)
    assert orphan == 1
    assert spans == [(1, 3)]


def test_character_offsets_match_joined_span_tokens() -> None:
    row = {
        "idx": 1,
        "tokens": ["Need", "strong", "communication", "skills", "and", "Python"],
        "tags_skill": ["O", "B", "I", "I", "O", "O"],
        "tags_knowledge": ["O", "O", "O", "O", "O", "B"],
        "source": "tech",
    }
    record = sentence_to_record(row, split="dev", row_index=0)
    validate_record_offsets(record)
    skill = next(span for span in record["spans"] if span["type"] == "SKILL")
    know = next(span for span in record["spans"] if span["type"] == "KNOWLEDGE")
    assert skill["text"] == "strong communication skills"
    assert record["text"][skill["start"] : skill["end"]] == skill["text"]
    assert know["text"] == "Python"
    assert record["text"][know["start"] : know["end"]] == "Python"


def _write_skillspan_fixture(root: Path) -> None:
    (root / "configs").mkdir()
    (root / "configs" / "models.yaml").write_text("generation: {}\n", encoding="utf-8")
    (root / "configs" / "data.yaml").write_text("seed: 42\n", encoding="utf-8")
    json_dir = root / "data" / "raw" / "skillspan" / "json"
    json_dir.mkdir(parents=True)
    rows = {
        "train": [
            {
                "idx": 1,
                "tokens": ["Python", "and", "SQL"],
                "tags_skill": ["O", "O", "O"],
                "tags_knowledge": ["B", "O", "B"],
                "source": "tech",
            }
        ],
        "dev": [
            {
                "idx": 1,
                "tokens": ["Teamwork", "matters"],
                "tags_skill": ["B", "O"],
                "tags_knowledge": ["O", "O"],
                "source": "house",
            }
        ],
        "test": [
            {
                "idx": 1,
                "tokens": ["Kubernetes", "cluster"],
                "tags_skill": ["O", "O"],
                "tags_knowledge": ["B", "O"],
                "source": "tech",
            }
        ],
    }
    for split, payload in rows.items():
        path = json_dir / f"{split}.json"
        path.write_text("".join(json.dumps(row) + "\n" for row in payload), encoding="utf-8")
    conll_dir = root / "data" / "raw" / "skillspan" / "conll"
    conll_dir.mkdir(parents=True)
    for source in ("house", "tech"):
        for split in ("train", "dev", "test"):
            (conll_dir / f"skillspan_{source}_{split}.conll").write_text("X\tO\tO\n\n", encoding="utf-8")


def test_lexicon_uses_train_only(tmp_path: Path) -> None:
    _write_skillspan_fixture(tmp_path)
    report = convert_skillspan(tmp_path)
    lexicon = json.loads((tmp_path / "data" / "processed" / "skillspan_lexicon.json").read_text(encoding="utf-8"))
    assert "python" in lexicon
    assert "sql" in lexicon
    assert "teamwork" not in lexicon
    assert "kubernetes" not in lexicon
    train_records = [
        json.loads(line)
        for line in (tmp_path / "data" / "processed" / "skillspan_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rebuilt = build_train_lexicon(train_records)
    assert rebuilt == lexicon
    assert report["n_spans_validated"] == 4

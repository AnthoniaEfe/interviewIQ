"""Gap-annotation packet, import, and agreement tests. No LLM calls."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from qgen.config import ConfigError
from qgen.data.annotations import (
    ALLOWED_LABELS,
    PACKET_FIELDS,
    AnnotationError,
    agreement_report,
    assert_sample_coverage,
    build_packet_rows,
    cohens_kappa,
    import_packets,
    load_human_annotation_cap,
    packet_forbidden_fields,
    require_chosen_extractor,
    require_human_row_cap,
    sample_annotation_rows,
    spans_to_requirements,
    split_jd_sentences,
    validate_packet_rows,
    write_gap_labels,
    write_packet,
)
from qgen.extraction.schema import Span


def _completed_rows(labels: list[str], pair_id: str = "p1") -> list[dict]:
    rows = []
    for index, label in enumerate(labels, start=1):
        rows.append(
            {
                "pair_id": pair_id,
                "requirement_id": f"{pair_id}::r{index}",
                "requirement_text": f"req{index}",
                "cv_text": "Synthetic CV.",
                "label": label,
                "evidence_span": "span" if label != "GAP" else "",
                "added_by_annotator": False,
            }
        )
    return rows


def test_chosen_extractor_refuses_tbd() -> None:
    with pytest.raises(ConfigError, match="TBD"):
        require_chosen_extractor({"chosen_extractor": "TBD", "allowed_extractors": ["lexical", "ner"]})


def test_chosen_extractor_accepts_hybrid() -> None:
    assert (
        require_chosen_extractor(
            {"chosen_extractor": "hybrid", "allowed_extractors": ["lexical", "ner", "llm", "hybrid"]}
        )
        == "hybrid"
    )


def test_jd_sentence_offsets_and_requirement_ids() -> None:
    jd = "Need Python. SQL required."
    sentences = split_jd_sentences(jd)
    assert [item["text"] for item in sentences] == ["Need Python.", "SQL required."]
    assert jd[sentences[0]["start"] : sentences[0]["end"]] == "Need Python."
    requirements = spans_to_requirements(
        "p1",
        jd,
        [
            (sentences[0], [Span(text="Python", start=5, end=11, type="KNOWLEDGE")]),
            (sentences[1], [Span(text="SQL", start=0, end=3, type="KNOWLEDGE")]),
        ],
    )
    assert [row["requirement_text"] for row in requirements] == ["Python", "SQL"]
    assert requirements[0]["requirement_id"].startswith("p1::r")


def test_packet_hides_tier_and_shuffles() -> None:
    pairs = pd.DataFrame(
        [
            {
                "pair_id": "p1",
                "cv_text": "Synthetic CV mentions Python.",
                "tier": "strong",
                "gold": True,
            }
        ]
    )
    requirements = {
        "p1": [
            {"requirement_id": "p1::r1", "requirement_text": "Python"},
            {"requirement_id": "p1::r2", "requirement_text": "SQL"},
            {"requirement_id": "p1::r3", "requirement_text": "Docker"},
        ]
    }
    first = build_packet_rows(pairs, requirements, seed=42)
    second = build_packet_rows(pairs, requirements, seed=42)
    shuffled = build_packet_rows(pairs, requirements, seed=7)
    assert [row["requirement_id"] for row in first] == [row["requirement_id"] for row in second]
    assert {row["requirement_id"] for row in first} == {"p1::r1", "p1::r2", "p1::r3"}
    # A seed changes presentation order; membership stays the same.
    assert [row["requirement_id"] for row in shuffled] != ["p1::r1", "p1::r2", "p1::r3"] or [
        row["requirement_id"] for row in first
    ] != ["p1::r1", "p1::r2", "p1::r3"]
    assert all(row["label"] == "" for row in first)
    assert all(list(row) == list(PACKET_FIELDS) or set(row) == set(PACKET_FIELDS) for row in first)
    assert all(packet_forbidden_fields(row) == [] for row in first)
    assert "tier" not in first[0]


def test_import_rejects_bad_label_and_incomplete(tmp_path: Path) -> None:
    good = [
        {
            "pair_id": "p1",
            "requirement_id": "p1::r1",
            "requirement_text": "Python",
            "cv_text": "Used Python.",
            "label": "STRENGTH",
            "evidence_span": "Python",
            "added_by_annotator": False,
        }
    ]
    validate_packet_rows(good, expected_requirement_ids=["p1::r1"])
    bad = [dict(good[0], label="MAYBE")]
    with pytest.raises(AnnotationError, match="invalid label"):
        validate_packet_rows(bad)
    with pytest.raises(AnnotationError, match="incomplete"):
        validate_packet_rows(good, expected_requirement_ids=["p1::r1", "p1::r2"])


def test_import_and_agreement(tmp_path: Path) -> None:
    blank_dir = tmp_path / "blank"
    completed_dir = tmp_path / "completed"
    blank_dir.mkdir()
    completed_dir.mkdir()

    def write_pair(directory: Path, annotator: str, rows: list[dict]) -> Path:
        path = directory / f"{annotator}_batch01.jsonl"
        write_packet(path.with_suffix(""), rows)
        return path

    blank_a = [{**row, "label": "", "evidence_span": ""} for row in _completed_rows(["", "", ""])]
    # blank labels are stored as empty strings
    for row in blank_a:
        row["label"] = ""
        row["evidence_span"] = ""
    blank_b = blank_a
    write_pair(blank_dir, "A", blank_a)
    write_pair(blank_dir, "B", blank_b)
    a = write_pair(completed_dir, "A", _completed_rows(["STRENGTH", "PARTIAL", "GAP"]))
    b = write_pair(completed_dir, "B", _completed_rows(["STRENGTH", "GAP", "GAP"]))
    frame = import_packets([a, b], expected_dir=blank_dir)
    write_gap_labels(frame, tmp_path / "gap_labels.parquet")
    report = agreement_report(frame, annotator_a="A", annotator_b="B", double_pair_ids=["p1"])
    assert report["n_double"] == 3
    assert report["percent_agreement"] == pytest.approx(2 / 3)
    assert report["n_disagreements"] == 1
    assert set(ALLOWED_LABELS) <= set(report["confusion_matrix"])
    assert cohens_kappa(["STRENGTH", "STRENGTH"], ["STRENGTH", "STRENGTH"]) == 1.0
    assert cohens_kappa(
        ["STRENGTH", "PARTIAL", "GAP", "STRENGTH"],
        ["STRENGTH", "GAP", "GAP", "STRENGTH"],
    ) == pytest.approx(0.6)


def test_human_annotation_cap_is_fifty() -> None:
    root = Path(__file__).resolve().parents[1]
    assert load_human_annotation_cap(root) == 50
    require_human_row_cap(50, 50)
    with pytest.raises(AnnotationError, match="capped at 50"):
        require_human_row_cap(51, 50)


def test_annotation_sample_is_capped_and_spread() -> None:
    pairs = pd.DataFrame(
        [
            {"pair_id": f"p{index}", "cv_text": f"CV {index}."}
            for index in range(1, 41)
        ]
    )
    requirements = {
        f"p{index}": [
            {"requirement_id": f"p{index}::r1", "requirement_text": "Python"},
            {"requirement_id": f"p{index}::r2", "requirement_text": "SQL"},
        ]
        for index in range(1, 41)
    }
    first = sample_annotation_rows(pairs, requirements, n_rows=50, seed=42)
    second = sample_annotation_rows(pairs, requirements, n_rows=50, seed=42)
    assert len(first) == 50
    assert [row["requirement_id"] for row in first] == [row["requirement_id"] for row in second]
    assert len({row["pair_id"] for row in first}) == 40
    assert all(packet_forbidden_fields(row) == [] for row in first)
    labels = pd.DataFrame(
        [
            {"annotator_id": annotator, "requirement_id": row["requirement_id"]}
            for annotator in ("A", "B")
            for row in first
        ]
    )
    assert_sample_coverage(
        labels,
        {"requirement_ids": [row["requirement_id"] for row in first]},
        annotators=["A", "B"],
    )
    with pytest.raises(AnnotationError, match="missing"):
        assert_sample_coverage(labels[labels["annotator_id"] == "A"], {"requirement_ids": [first[0]["requirement_id"]]}, annotators=["A", "B"])

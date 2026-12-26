"""Browser gold-gap labelling page builder. No API calls."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from qgen.data.annotations import PACKET_FIELDS, AnnotationError, write_packet

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("export_gap_labeler", ROOT / "scripts" / "export_gap_labeler.py")
assert SPEC and SPEC.loader
labeler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(labeler)


def _write_blank_packet(directory: Path, stem: str) -> None:
    write_packet(
        directory / stem,
        [
            {
                "pair_id": "p1",
                "requirement_id": "p1::r1",
                "requirement_text": "Explain </script> caching.",
                "cv_text": "Built caches in Python.",
                "label": "STRENGTH",
                "evidence_span": "should be cleared",
                "added_by_annotator": False,
            }
        ],
    )


def test_export_embeds_blank_blinded_packets(tmp_path: Path) -> None:
    packets = tmp_path / "packets"
    packets.mkdir()
    _write_blank_packet(packets, "A_batch01")
    loaded = labeler.load_annotator_packets(packets, "A")
    assert loaded[0]["name"] == "A_batch01"
    assert loaded[0]["rows"][0]["label"] == ""
    assert loaded[0]["rows"][0]["evidence_span"] == ""
    assert list(loaded[0]["rows"][0]) == list(PACKET_FIELDS)
    template = labeler.TEMPLATE.read_text(encoding="utf-8")
    page = labeler.render_page(template, "A", loaded)
    assert '{"annotator":"","packets":[]}' not in page
    assert "</script> caching" not in page
    assert "\\u003c/script> caching." in page
    embedded = page.split('id="embedded-packets" type="application/json">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(embedded)
    assert payload["annotator"] == "A"
    assert payload["packets"][0]["rows"][0]["requirement_text"] == "Explain </script> caching."
    assert "sampling_tier" not in page
    assert "STRENGTH" in page and "PARTIAL" in page and "GAP" in page
    assert "Download current batch CSV" in page


def test_export_writes_one_page_per_annotator(tmp_path: Path) -> None:
    packets = tmp_path / "packets"
    packets.mkdir()
    _write_blank_packet(packets, "A_batch01")
    write_packet(
        packets / "B_batch01",
        [
            {
                "pair_id": "p1",
                "requirement_id": "p1::r1",
                "requirement_text": "Python",
                "cv_text": "Used Python.",
                "label": "",
                "evidence_span": "",
                "added_by_annotator": False,
            }
        ],
    )
    written = labeler.export_pages(packets, tmp_path / "out", ["A", "B"])
    assert [path.name for path in written] == ["gap_labeler_A.html", "gap_labeler_B.html"]
    page_b = written[1].read_text(encoding="utf-8")
    payload = json.loads(page_b.split('id="embedded-packets" type="application/json">', 1)[1].split("</script>", 1)[0])
    assert payload["annotator"] == "B"
    assert payload["packets"][0]["rows"][0]["requirement_text"] == "Python"


def test_blank_packet_csv_roundtrip_keeps_fields(tmp_path: Path) -> None:
    packets = tmp_path / "packets"
    packets.mkdir()
    _write_blank_packet(packets, "A_batch01")
    rows = list(csv.DictReader((packets / "A_batch01.csv").open(encoding="utf-8")))
    assert list(rows[0].keys()) == list(PACKET_FIELDS)


def test_export_refuses_more_than_fifty_rows(tmp_path: Path) -> None:
    packets = tmp_path / "packets"
    packets.mkdir()
    write_packet(
        packets / "A_batch01",
        [
            {
                "pair_id": "p1",
                "requirement_id": f"p1::r{index}",
                "requirement_text": "Python",
                "cv_text": "Used Python.",
                "label": "",
                "evidence_span": "",
                "added_by_annotator": False,
            }
            for index in range(1, 52)
        ],
    )
    with pytest.raises(AnnotationError, match="capped at 50"):
        labeler.load_annotator_packets(packets, "A")

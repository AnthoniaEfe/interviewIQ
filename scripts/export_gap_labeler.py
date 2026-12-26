#!/usr/bin/env python3
"""Embed blinded gold packets into standalone gap-labelling pages.

Serves: RO1 | Phase 0.6.

The pages keep sampling tier and model predictions hidden. Completed CSV
downloads keep the original packet filenames so ``scripts/import_annotations.py``
can check completeness.

Usage:
    python scripts/export_gap_labeler.py
    python scripts/export_gap_labeler.py --annotator A
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.annotations import (
    PACKET_FIELDS,
    AnnotationError,
    load_human_annotation_cap,
    packet_annotator_id,
    read_packet,
    require_human_row_cap,
)

TEMPLATE = ROOT / "src" / "qgen" / "data" / "gap_labeler.html"
PLACEHOLDER = '{"annotator":"","packets":[]}'
DEFAULT_PACKETS = ROOT / "data" / "annotations" / "packets"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "annotations"


def _json_for_html(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")


def load_annotator_packets(packet_dir: Path, annotator: str) -> list[dict[str, Any]]:
    files = sorted(packet_dir.glob(f"{annotator}_batch*.jsonl"))
    if not files:
        files = sorted(packet_dir.glob(f"{annotator}_batch*.csv"))
    if not files:
        raise FileNotFoundError(f"No packets for annotator {annotator} in {packet_dir}")
    packets: list[dict[str, Any]] = []
    for path in files:
        if packet_annotator_id(path) != annotator:
            raise ValueError(f"Packet {path.name} does not belong to annotator {annotator}.")
        rows = []
        for row in read_packet(path):
            rows.append({field: row.get(field, "") for field in PACKET_FIELDS})
            rows[-1]["label"] = ""
            rows[-1]["evidence_span"] = ""
            rows[-1]["added_by_annotator"] = False
        packets.append({"name": path.stem, "rows": rows})
    total = sum(len(packet["rows"]) for packet in packets)
    require_human_row_cap(total, load_human_annotation_cap(ROOT))
    return packets


def render_page(template: str, annotator: str, packets: list[dict[str, Any]]) -> str:
    if PLACEHOLDER not in template:
        raise ValueError("Gap labeler template is missing the embedded packet placeholder.")
    payload = {"annotator": annotator, "packets": packets}
    return template.replace(PLACEHOLDER, _json_for_html(payload), 1)


def export_pages(
    packet_dir: Path,
    output_dir: Path,
    annotators: list[str],
    template_path: Path = TEMPLATE,
) -> list[Path]:
    template = template_path.read_text(encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for annotator in annotators:
        packets = load_annotator_packets(packet_dir, annotator)
        page = render_page(template, annotator, packets)
        path = output_dir / f"gap_labeler_{annotator}.html"
        path.write_text(page, encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Export browser pages for gold gap annotation.")
    parser.add_argument("--packets", type=Path, default=DEFAULT_PACKETS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--annotator", choices=("A", "B", "all"), default="all")
    args = parser.parse_args()
    annotators = ["A", "B"] if args.annotator == "all" else [args.annotator]
    try:
        written = export_pages(args.packets, args.output_dir, annotators)
    except (AnnotationError, FileNotFoundError, ValueError) as exc:
        print(f"Gap labeler export failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"pages": [str(path) for path in written]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

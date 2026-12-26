#!/usr/bin/env python3
"""Validate completed gap-annotation packets and write long-format labels.

Serves: RO1 | Phase 0.6.

Usage:
    python scripts/import_annotations.py data/annotations/completed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.annotations import (
    AnnotationError,
    assert_sample_coverage,
    import_packets,
    load_annotation_sample,
    load_extraction_config,
    write_gap_labels,
)


def _packet_files(directory: Path) -> list[Path]:
    files = sorted(directory.glob("*.jsonl"))
    if files:
        return files
    return sorted(directory.glob("*.csv"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Import completed gap-annotation packets.")
    parser.add_argument("packet_dir", type=Path)
    parser.add_argument(
        "--expected-dir",
        type=Path,
        default=ROOT / "data" / "annotations" / "packets",
        help="Blank exported packets used to check completeness.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "annotations" / "gap_labels.parquet",
    )
    args = parser.parse_args()
    try:
        files = _packet_files(args.packet_dir)
        if not files:
            raise AnnotationError(f"No JSONL or CSV packets found in {args.packet_dir}")
        if not args.expected_dir.is_dir():
            raise AnnotationError(
                f"Blank packet directory not found: {args.expected_dir}. Export packets first."
            )
        frame = import_packets(files, expected_dir=args.expected_dir)
        config = load_extraction_config(ROOT)
        sample = load_annotation_sample(ROOT / "data" / "annotations" / "gap_annotation_sample.json")
        assert_sample_coverage(frame, sample, annotators=config["annotators"])
        write_gap_labels(frame, args.output)
    except (AnnotationError, FileNotFoundError) as exc:
        print(f"Annotation import failed: {exc}", file=sys.stderr)
        return 2
    summary = {
        "n_rows": int(len(frame)),
        "annotators": sorted(frame["annotator_id"].astype(str).unique()),
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

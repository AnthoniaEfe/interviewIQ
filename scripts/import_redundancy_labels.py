#!/usr/bin/env python3
"""Import completed redundancy-calibration packets.

Serves: RO2, RO4-ii | Phase 2.6.

Usage:
    python scripts/import_redundancy_labels.py data/annotations/redundancy
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.diversity.calibration import (
    CalibrationError,
    adjudicate_labels,
    import_redundancy_labels,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Import redundancy calibration labels.")
    parser.add_argument("packet_dir", type=Path)
    args = parser.parse_args()
    packet_dir = args.packet_dir
    try:
        manifest = json.loads((packet_dir / "manifest.json").read_text(encoding="utf-8"))
        sample = json.loads((packet_dir / "sample.json").read_text(encoding="utf-8"))
        with (packet_dir / "A.csv").open(encoding="utf-8", newline="") as handle:
            human_ids = [row["item_id"] for row in csv.DictReader(handle)]
        if int(manifest.get("n_human_rows") or 0) != len(human_ids):
            raise CalibrationError("Packet A row count does not match the manifest.")
        labels = import_redundancy_labels(
            {"A": packet_dir / "A.csv", "B": packet_dir / "B.csv"},
            human_ids,
        )
        out = packet_dir / "labels.parquet"
        labels.to_parquet(out, index=False)
        agreed = adjudicate_labels(labels)
        agreed.to_csv(packet_dir / "adjudicated.csv", index=False)
        print(json.dumps({"n_labels": len(labels), "n_agreed": len(agreed), "n_sample": len(sample)}))
        return 0
    except (CalibrationError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

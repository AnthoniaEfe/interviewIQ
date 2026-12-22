#!/usr/bin/env python3
"""Recompute the frozen pair-id hash and fail on mismatch.

Serves: RO3 | Phase 0.4.

Usage:
    python scripts/verify_splits.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.splits import SplitError, verify_splits


def main() -> int:
    try:
        result = verify_splits(ROOT / "data" / "splits")
    except SplitError as exc:
        print(f"Split verification failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

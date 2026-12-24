#!/usr/bin/env python3
"""Fail if any Phase 1 baseline freeze hash has changed.

Serves: RO3 | Phase 1.9. No API calls.

Usage:
    python scripts/verify_baseline_freeze.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.evaluation.baseline_freeze import BaselineFreezeError, verify_freeze


def main() -> int:
    try:
        result = verify_freeze(ROOT)
    except BaselineFreezeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

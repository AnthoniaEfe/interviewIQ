#!/usr/bin/env python3
"""Write experiments/BASELINE_FREEZE.json for the Phase 1 baselines.

Serves: RO3 | Phase 1.9. No API calls.

Usage:
    python scripts/freeze_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.evaluation.baseline_freeze import BaselineFreezeError, write_freeze


def main() -> int:
    try:
        path = write_freeze(ROOT)
    except BaselineFreezeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({"freeze": str(path.relative_to(ROOT))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

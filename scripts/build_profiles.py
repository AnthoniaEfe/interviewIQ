#!/usr/bin/env python3
"""Build CV and JD profiles for frozen dev and test documents.

Serves: RO1 | Phase 2.1.

Dry-run is the default. Live extraction is refused until extraction.max_tokens
is set or --max-tokens is passed after approval.

Usage:
    python scripts/build_profiles.py
    python scripts/build_profiles.py --max-tokens 2048
    python scripts/build_profiles.py --live --max-tokens 2048
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError
from qgen.profiling.build import build_profiles


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract structured CV and JD profiles.")
    parser.add_argument("--live", action="store_true", help="Call the API. Refused unless this flag is set.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Output cap override for estimate or live.")
    parser.add_argument("--limit", type=int, default=None, help="Optional document cap for debugging.")
    args = parser.parse_args()
    try:
        report = build_profiles(ROOT, live=args.live, max_tokens=args.max_tokens, limit=args.limit)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in report if k != "failures"}, indent=2))
    if report.get("failures"):
        print(json.dumps(report["failures"], indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Mine skill-alias candidates for manual approval. No LLM calls.

Serves: RO1, RO4-i | Phase 0 preprocessing.

Usage:
    python scripts/build_alias_candidates.py
    python scripts/build_alias_candidates.py --promote
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.freeze import verify_preprocessing_freeze
from qgen.data.prep.aliases import build_alias_candidates, promote_approved_candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or promote skill alias candidates.")
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Copy CSV rows marked approved into configs/skill_aliases.yaml.",
    )
    args = parser.parse_args()
    verify_preprocessing_freeze(ROOT)
    if args.promote:
        aliases = promote_approved_candidates(ROOT)
        print(json.dumps({"approved_aliases": len(aliases)}, indent=2))
        return 0
    report = build_alias_candidates(ROOT)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

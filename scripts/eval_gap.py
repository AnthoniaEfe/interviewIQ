#!/usr/bin/env python3
"""Evaluate gap methods on dev-gold and JobFit validation.

Serves: RO1, RO4-i | Phase 2.3.

Dry-run is the default. Phase 2.3 refuses --split test and JobFit test.

Usage:
    python scripts/eval_gap.py --split dev --methods lexical,embedding,llm,hybrid
    python scripts/eval_gap.py --split dev --methods llm,hybrid --live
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
from qgen.gap.eval_gold import GapEvalError
from qgen.gap.eval_run import run_eval_gap


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate gap methods on development data.")
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    parser.add_argument("--methods", default="lexical,embedding,llm,hybrid")
    parser.add_argument("--jobfit", action="store_true", default=True, help="Also estimate or score JobFit validation.")
    parser.add_argument("--no-jobfit", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=None)
    args = parser.parse_args()
    try:
        methods = [item.strip() for item in args.methods.split(",") if item.strip()]
        payload = run_eval_gap(
            ROOT,
            split=args.split,
            methods=methods,
            live=args.live,
            max_tokens=args.max_tokens,
            include_jobfit=not args.no_jobfit,
        )
    except (GapEvalError, ConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

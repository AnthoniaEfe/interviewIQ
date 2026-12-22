#!/usr/bin/env python3
"""Filter and anonymise Djinni CVs and JDs into data/processed/.

Serves: RO1, RO3 | Phase 0.3.

Reads configs/data.yaml, never writes to data/raw/, and makes no LLM calls.

Usage:
    python scripts/clean_djinni.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError
from qgen.data.djinni import run_djinni_cleaning


def main() -> int:
    try:
        report = run_djinni_cleaning(ROOT)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"Djinni cleaning cannot run: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

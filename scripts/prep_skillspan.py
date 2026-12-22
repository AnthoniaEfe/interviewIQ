#!/usr/bin/env python3
"""Inspect and convert official SkillSpan splits. No LLM calls.

Serves: RO1 | Phase 0 preprocessing.

Usage:
    python scripts/prep_skillspan.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.skillspan import convert_skillspan


def main() -> int:
    print("Step A: inspecting official SkillSpan files.", flush=True)
    report = convert_skillspan(ROOT)
    inspect = report["inspect"]
    summary = {
        "splits": {
            split: {
                "sentences": inspect["splits"][split]["sentences"],
                "source": inspect["splits"][split]["source"],
                "tokens": inspect["splits"][split]["tokens"],
                "skill_spans": inspect["splits"][split]["skill_spans"],
                "knowledge_spans": inspect["splits"][split]["knowledge_spans"],
            }
            for split in ("train", "dev", "test")
        },
        "n_spans_validated": report["n_spans_validated"],
        "lexicon_entries": report["lexicon_entries"],
        "dev_slice": report["dev_slice"],
        "outputs": report["outputs"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

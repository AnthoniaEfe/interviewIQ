#!/usr/bin/env python3
"""Run official SkillSpan JobBERT NER models. Inference only; no training.

Serves: RO1 | Phase 0.5.

Usage:
    python scripts/ner_skillspan.py --input texts.json --output spans.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.extraction.ner import DEFAULT_KNOWLEDGE_MODEL, DEFAULT_SKILL_MODEL, NerExtractor


def main() -> int:
    parser = argparse.ArgumentParser(description="SkillSpan NER inference helper.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--skill-model", default=DEFAULT_SKILL_MODEL)
    parser.add_argument("--knowledge-model", default=DEFAULT_KNOWLEDGE_MODEL)
    parser.add_argument("--tasks", default="skill,knowledge")
    args = parser.parse_args()
    texts = json.loads(Path(args.input).read_text(encoding="utf-8"))
    tasks = tuple(item.strip() for item in str(args.tasks).split(",") if item.strip())
    extractor = NerExtractor(
        skill_model=args.skill_model,
        knowledge_model=args.knowledge_model,
        tasks=tasks,
    )
    sentences = [{"text": str(text)} for text in texts]
    spans = extractor._extract_inprocess([row["text"] for row in sentences])
    Path(args.output).write_text(json.dumps(spans, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Encode texts with a local sentence-transformers model. No LLM calls.

Serves: RO3 | Phase 0.4.

Used when the project interpreter cannot import sentence-transformers but
another local interpreter already has the model stack installed.

Usage:
    python scripts/embed_texts.py --model NAME --input texts.json --output vectors.npy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Local sentence-transformer encoding.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    texts = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if not isinstance(texts, list):
        raise SystemExit("Input JSON must be a list of strings.")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model)
    vectors = model.encode(
        [str(text) for text in texts],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 50,
    )
    np.save(args.output, np.asarray(vectors, dtype=np.float64))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

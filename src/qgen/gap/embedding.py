"""Sentence-embedding gap computer.

Serves: RO1 | Phase 2.2.

A *sentence embedding* is a numeric vector for a sentence. Cosine similarity
near 1 means two sentences are close in meaning. Evaluation later uses a
different encoder so this filter model is not reused as the metric.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from qgen.gap.base import GapInput, best_evidence, require_number, split_sentences
from qgen.gap.matrix import GapMatrix, GapRow, label_from_score

Encoder = Callable[[Sequence[str]], np.ndarray]


def _cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_norm = np.linalg.norm(left, axis=1, keepdims=True)
    right_norm = np.linalg.norm(right, axis=1, keepdims=True)
    left_safe = np.divide(left, left_norm, out=np.zeros_like(left), where=left_norm > 0)
    right_safe = np.divide(right, right_norm, out=np.zeros_like(right), where=right_norm > 0)
    return left_safe @ right_safe.T


def load_sentence_encoder(model_name: str) -> Encoder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def encode(texts: Sequence[str]) -> np.ndarray:
        vectors = model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=float)

    return encode


class EmbeddingGap:
    """Label each requirement from embedding similarity to CV sentences."""

    name = "embedding"

    def __init__(self, config: Mapping[str, Any], encoder: Encoder | None = None) -> None:
        embedding = dict(config.get("embedding") or {})
        self.model_name = str(embedding.get("model") or "sentence-transformers/all-MiniLM-L6-v2")
        self.strength_threshold = require_number({"embedding": embedding}, "embedding.strength_threshold")
        self.partial_threshold = require_number({"embedding": embedding}, "embedding.partial_threshold")
        self.encoder = encoder or load_sentence_encoder(self.model_name)

    def compute(self, pair: GapInput) -> GapMatrix:
        sentences = split_sentences(pair.cv_text) or [pair.cv_text]
        sentence_vecs = self.encoder(sentences)
        rows: list[GapRow] = []
        for requirement in pair.requirements:
            req_vec = self.encoder([requirement.text])
            sims = _cosine(req_vec, sentence_vecs).ravel()
            score = float(np.max(sims)) if len(sims) else 0.0
            score = max(0.0, min(1.0, score))
            rows.append(
                GapRow(
                    pair_id=pair.pair_id,
                    requirement_id=requirement.requirement_id,
                    requirement_text=requirement.text,
                    label=label_from_score(
                        score,
                        strength_threshold=self.strength_threshold,
                        partial_threshold=self.partial_threshold,
                    ),
                    score=score,
                    evidence=best_evidence(pair.cv_text, requirement.text, scores=sims.tolist()),
                    method=self.name,
                    decided_by="embedding",
                )
            )
        return GapMatrix(pair_id=pair.pair_id, method=self.name, rows=rows, llm_call_share=0.0)

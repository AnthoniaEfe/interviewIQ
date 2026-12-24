"""TF-IDF lexical gap computer.

Serves: RO1, RO4-i | Phase 2.2.

*TF-IDF* weights a term by how often it appears in a text and how rare it is
across the compared texts. Cosine similarity of those vectors is the lexical
score for one requirement against CV sentences.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from qgen.data.prep.text import lexical_form
from qgen.gap.base import GapInput, best_evidence, require_number, split_sentences
from qgen.gap.matrix import GapMatrix, GapRow, label_from_score


def _bm25_scores(docs: list[list[str]], query: list[str], *, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Okapi BM25 scores of ``query`` against tokenised CV sentences."""
    n_docs = len(docs)
    if n_docs == 0:
        return np.zeros(0, dtype=float)
    avgdl = sum(len(doc) for doc in docs) / n_docs
    df: dict[str, int] = {}
    for doc in docs:
        for token in set(doc):
            df[token] = df.get(token, 0) + 1
    scores = np.zeros(n_docs, dtype=float)
    for index, doc in enumerate(docs):
        tf: dict[str, int] = {}
        for token in doc:
            tf[token] = tf.get(token, 0) + 1
        length = len(doc) or 1
        total = 0.0
        for token in query:
            freq = tf.get(token, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df.get(token, 0) + 0.5) / (df.get(token, 0) + 0.5))
            denom = freq + k1 * (1.0 - b + b * length / (avgdl or 1.0))
            total += idf * (freq * (k1 + 1.0) / denom)
        scores[index] = total
    return scores


class LexicalGap:
    """Label each requirement from TF-IDF or BM25 similarity to the CV."""

    name = "lexical"

    def __init__(self, config: Mapping[str, Any]) -> None:
        lexical = dict(config.get("lexical") or {})
        self.variant = str(lexical.get("variant") or "tfidf")
        if self.variant not in {"tfidf", "bm25"}:
            raise ValueError(f"Unknown lexical variant {self.variant!r}.")
        self.analyzer = str(lexical.get("analyzer") or "word")
        self.ngram_range = (int(lexical.get("ngram_min") or 1), int(lexical.get("ngram_max") or 2))
        self.min_df = int(lexical.get("min_df") or 1)
        self.strength_threshold = require_number({"lexical": lexical}, "lexical.strength_threshold")
        self.partial_threshold = require_number({"lexical": lexical}, "lexical.partial_threshold")

    def score_requirement(self, cv_text: str, requirement: str) -> tuple[float, str]:
        sentences = split_sentences(cv_text) or [cv_text]
        docs = [lexical_form(sentence, aliases={}) for sentence in sentences]
        query = lexical_form(requirement, aliases={})
        if not query or not any(docs):
            return 0.0, sentences[0] if sentences else ""
        if self.variant == "bm25":
            raw = _bm25_scores([doc.split() for doc in docs], query.split())
            peak = float(np.max(raw)) if len(raw) else 0.0
            sims = raw / peak if peak > 0 else np.zeros_like(raw)
        else:
            vectorizer = TfidfVectorizer(
                analyzer=self.analyzer,
                ngram_range=self.ngram_range,
                min_df=self.min_df,
            )
            matrix = vectorizer.fit_transform([*docs, query])
            sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        best = float(np.max(sims)) if len(sims) else 0.0
        evidence = best_evidence(cv_text, requirement, scores=sims.tolist())
        return max(0.0, min(1.0, best)), evidence

    def compute(self, pair: GapInput) -> GapMatrix:
        rows: list[GapRow] = []
        for requirement in pair.requirements:
            score, evidence = self.score_requirement(pair.cv_text, requirement.text)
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
                    evidence=evidence,
                    method=self.name,
                    decided_by="lexical",
                )
            )
        return GapMatrix(pair_id=pair.pair_id, method=self.name, rows=rows, llm_call_share=0.0)

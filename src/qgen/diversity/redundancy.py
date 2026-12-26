"""Semantic redundancy filter for interview questions.

Serves: RO2, RO4-ii | Phase 2.6.

A *sentence embedding* is a numeric vector for a question. *Cosine similarity*
is near 1 when two questions point in a similar semantic direction. The
treatment filter uses ``embeddings.filter_model``. Evaluation metrics keep a
different encoder so the same model is not used for both filtering and scoring.

A candidate is rejected when its maximum similarity to any already accepted
question is strictly greater than the threshold for *its own* dimension
(adaptive mode) or the global threshold (fixed mode).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qgen.config import ConfigError, is_unset, load_yaml, require_set
from qgen.evaluation.metrics import DIMENSIONS, cosine_similarity, pairwise_cosine

Embedder = Callable[[Sequence[str]], np.ndarray]


class RedundancyError(ValueError):
    """Raised when embeddings, thresholds, or filter inputs are invalid."""


def load_redundancy_config(project_root: Path) -> dict[str, Any]:
    path = Path(project_root) / "configs" / "redundancy.yaml"
    raw = load_yaml(path)
    if not isinstance(raw, dict):
        raise ConfigError("configs/redundancy.yaml must be a mapping.")
    return raw


def load_thresholds(project_root: Path) -> dict[str, Any]:
    path = Path(project_root) / "configs" / "thresholds.yaml"
    raw = load_yaml(path)
    if not isinstance(raw, dict):
        raise ConfigError("configs/thresholds.yaml must be a mapping.")
    return raw


def require_fitted_thresholds(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return numeric thresholds or refuse TBD values."""
    if str(raw.get("status") or "TBD").upper() == "TBD" or is_unset(raw.get("global_tau")):
        raise RedundancyError("Redundancy thresholds are TBD until fit_thresholds writes them.")
    global_tau = float(raw["global_tau"])
    adaptive_raw = raw.get("adaptive") or {}
    if not isinstance(adaptive_raw, Mapping):
        raise RedundancyError("thresholds.adaptive must be a mapping of dimension to tau.")
    adaptive: dict[str, float] = {}
    for dimension in DIMENSIONS:
        if dimension not in adaptive_raw or is_unset(adaptive_raw.get(dimension)):
            raise RedundancyError(f"Adaptive threshold for {dimension} is TBD or missing.")
        adaptive[dimension] = float(adaptive_raw[dimension])
    return {"global_tau": global_tau, "adaptive": adaptive, "status": "fitted"}


def text_cache_key(model_name: str, text: str) -> str:
    payload = f"{model_name}\n{text}".encode()
    return hashlib.sha256(payload).hexdigest()


class EmbeddingCache:
    """Disk cache of local question embeddings keyed by model and text hash."""

    def __init__(
        self,
        cache_dir: Path,
        embedder: Embedder,
        *,
        model_name: str,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.model_name = str(model_name)
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors: list[np.ndarray | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_texts: list[str] = []
        for index, text in enumerate(texts):
            key = text_cache_key(self.model_name, str(text))
            path = self._path(key)
            if path.is_file():
                payload = json.loads(path.read_text(encoding="utf-8"))
                vectors[index] = np.asarray(payload["vector"], dtype=float)
                self.hits += 1
            else:
                missing_idx.append(index)
                missing_texts.append(str(text))
                self.misses += 1
        if missing_texts:
            fresh = np.asarray(self.embedder(missing_texts), dtype=float)
            if fresh.ndim != 2 or fresh.shape[0] != len(missing_texts):
                raise RedundancyError("Embedder must return one vector per text.")
            for offset, index in enumerate(missing_idx):
                vector = np.asarray(fresh[offset], dtype=float)
                vectors[index] = vector
                key = text_cache_key(self.model_name, missing_texts[offset])
                self._path(key).write_text(
                    json.dumps({"model": self.model_name, "vector": vector.tolist()}),
                    encoding="utf-8",
                )
        return np.vstack([np.asarray(item, dtype=float) for item in vectors])


def pairwise_cosine_from_texts(
    texts: Sequence[str],
    cache: EmbeddingCache,
) -> np.ndarray:
    """Square cosine matrix for a list of questions."""
    if not texts:
        raise RedundancyError("Pairwise cosine needs at least one text.")
    return pairwise_cosine(cache.encode(texts))


def max_similarity_to_accepted(
    candidate: Sequence[float],
    accepted: Sequence[Sequence[float]],
) -> float:
    accepted_list = list(accepted)
    if not accepted_list:
        return 0.0
    return max(cosine_similarity(candidate, item) for item in accepted_list)


@dataclass
class FilterDecision:
    kept: bool
    max_similarity: float
    threshold: float
    dimension: str
    reason: str


class RedundancyFilter:
    """Reject a candidate that is too similar to an already accepted question."""

    def __init__(
        self,
        cache: EmbeddingCache,
        *,
        mode: str,
        global_tau: float,
        tau_by_dimension: Mapping[str, float] | None = None,
    ) -> None:
        if mode not in {"fixed", "adaptive"}:
            raise RedundancyError("Filter mode must be 'fixed' or 'adaptive'.")
        self.cache = cache
        self.mode = mode
        self.global_tau = float(global_tau)
        self.tau_by_dimension = {str(key): float(value) for key, value in (tau_by_dimension or {}).items()}
        if mode == "adaptive":
            missing = [dimension for dimension in DIMENSIONS if dimension not in self.tau_by_dimension]
            if missing:
                raise RedundancyError(f"Adaptive filter is missing thresholds for {missing}.")

    def threshold_for(self, dimension: str) -> float:
        if dimension not in DIMENSIONS:
            raise RedundancyError(f"Unknown competency dimension {dimension!r}.")
        if self.mode == "fixed":
            return self.global_tau
        return float(self.tau_by_dimension[dimension])

    def decide(
        self,
        candidate: Mapping[str, Any],
        accepted: Sequence[Mapping[str, Any]],
    ) -> FilterDecision:
        dimension = str(candidate.get("dimension") or "")
        tau = self.threshold_for(dimension)
        texts = [str(candidate["text"])] + [str(item["text"]) for item in accepted]
        vectors = self.cache.encode(texts)
        similarity = max_similarity_to_accepted(vectors[0], vectors[1:])
        # The user rule is strict: reject only when similarity exceeds tau.
        rejected = bool(accepted) and similarity > tau
        return FilterDecision(
            kept=not rejected,
            max_similarity=float(similarity),
            threshold=tau,
            dimension=dimension,
            reason="redundant" if rejected else "kept",
        )

    def filter(
        self,
        candidates: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for item in candidates:
            decision = self.decide(item, accepted)
            row = dict(item)
            row["max_similarity"] = decision.max_similarity
            row["threshold"] = decision.threshold
            if decision.kept:
                accepted.append(row)
            else:
                rejected.append(row)
        return {"accepted": accepted, "rejected": rejected, "mode": self.mode}


def filter_model_name(project_root: Path) -> str:
    models = load_yaml(Path(project_root) / "configs" / "models.yaml")
    embeddings = models.get("embeddings") or {}
    return str(require_set(embeddings.get("filter_model"), "models.embeddings.filter_model"))

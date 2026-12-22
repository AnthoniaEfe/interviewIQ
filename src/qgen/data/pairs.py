"""Construct stratified Djinni CV–JD pairs.

Serves: RO3 | Phase 0.4.

Djinni has no native CV–JD link. A *pair* is one processed CV joined to one
processed JD. *Cosine similarity* between sentence embeddings measures how
close two texts are in meaning: 1 is identical direction, 0 is unrelated.
Tiers are heuristics for the later gap study:

- strong: same ``primary_keyword`` and similarity at or above the keyword's
    strong quantile among same-keyword candidate scores
- partial: same ``primary_keyword`` and similarity between the partial-low
    and strong quantiles
- weak: different ``primary_keyword`` (cross-role), preferring lower similarity

Embeddings run locally with sentence-transformers. This module makes no LLM
calls. Candidate sampling and greedy selection use seed 42 from config.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from qgen.config import ConfigError, require_set
from qgen.data.qa_preprocessing import (
    NEAR_DUP_BANDS,
    NEAR_DUP_PERMUTATIONS,
    _minhash,
    _shingles,
)

TIERS = ("strong", "partial", "weak")


class Embedder(Protocol):
    """Maps a list of texts to L2-normalised row vectors."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        ...


@dataclass(frozen=True)
class PairingConfig:
    """Numbers that control candidate sampling, tiering, and pair counts."""

    seed: int
    total: int
    per_tier: int
    candidate_cvs_per_keyword: int
    candidate_jds_per_keyword: int
    strong_quantile: float
    partial_low_quantile: float
    filter_model: str
    near_dup_threshold: float


class SentenceTransformerEmbedder:
    """Local sentence-transformers encoder. Downloads the model on first use."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 50,
        )
        return np.asarray(vectors, dtype=np.float64)


class SubprocessEmbedder:
    """Run sentence-transformers in another local interpreter.

    Used only when the current interpreter cannot import the package. The
    helper still loads ``embeddings.filter_model`` and writes local vectors.
    """

    def __init__(self, model_name: str, python_executable: str, helper: Path) -> None:
        self.model_name = model_name
        self.python_executable = python_executable
        self.helper = helper

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "texts.json"
            output_path = Path(tmp) / "vectors.npy"
            input_path.write_text(json.dumps(list(texts), ensure_ascii=False), encoding="utf-8")
            result = subprocess.run(
                [
                    self.python_executable,
                    str(self.helper),
                    "--model",
                    self.model_name,
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    "Local embedding helper failed:\n"
                    + (result.stderr or result.stdout or f"exit {result.returncode}")
                )
            return np.load(output_path)


def make_embedder(model_name: str, *, project_root: Path) -> Embedder:
    """Prefer in-process sentence-transformers; fall back to a helper interpreter."""
    try:
        import sentence_transformers  # noqa: F401

        return SentenceTransformerEmbedder(model_name)
    except ImportError:
        python_executable = os.environ.get("QGEN_EMBED_PYTHON")
        if not python_executable:
            raise RuntimeError(
                "sentence-transformers is not installed in this interpreter. "
                "Install it in the project venv, or set QGEN_EMBED_PYTHON to a "
                "local interpreter that already has sentence-transformers."
            ) from None
        helper = project_root / "scripts" / "embed_texts.py"
        if not helper.is_file():
            raise RuntimeError(f"Embedding helper not found: {helper}")
        return SubprocessEmbedder(model_name, python_executable, helper)


def load_pairing_config(
    data_cfg: Mapping[str, Any],
    models_cfg: Mapping[str, Any],
    prep_cfg: Mapping[str, Any],
) -> PairingConfig:
    """Read pairing settings and refuse TBD embedding names."""
    pairs = data_cfg.get("pairs") or {}
    embeddings = models_cfg.get("embeddings") or {}
    near_dup = prep_cfg.get("near_dup") or {}
    config = PairingConfig(
        seed=int(require_set(data_cfg.get("seed"), "data.seed")),
        total=int(require_set(pairs.get("total"), "data.pairs.total")),
        per_tier=int(require_set(pairs.get("per_tier"), "data.pairs.per_tier")),
        candidate_cvs_per_keyword=int(
            require_set(pairs.get("candidate_cvs_per_keyword"), "data.pairs.candidate_cvs_per_keyword")
        ),
        candidate_jds_per_keyword=int(
            require_set(pairs.get("candidate_jds_per_keyword"), "data.pairs.candidate_jds_per_keyword")
        ),
        strong_quantile=float(
            require_set(pairs.get("strong_quantile"), "data.pairs.strong_quantile")
        ),
        partial_low_quantile=float(
            require_set(pairs.get("partial_low_quantile"), "data.pairs.partial_low_quantile")
        ),
        filter_model=str(require_set(embeddings.get("filter_model"), "models.embeddings.filter_model")),
        near_dup_threshold=float(near_dup.get("threshold", 0.90)),
    )
    if config.per_tier * len(TIERS) != config.total:
        raise ConfigError("data.pairs.per_tier * 3 must equal data.pairs.total")
    if not 0.0 < config.partial_low_quantile < config.strong_quantile < 1.0:
        raise ConfigError("Pair quantiles must satisfy 0 < partial_low < strong < 1")
    return config


def pair_id_for(cv_id: str, jd_id: str) -> str:
    return f"{cv_id}__{jd_id}"


def allocate_keyword_quotas(keywords: Sequence[str], n: int) -> dict[str, int]:
    """Split ``n`` slots across sorted keywords as evenly as possible."""
    ordered = sorted(keywords)
    if not ordered:
        raise ValueError("Cannot allocate pair quotas with no shared keywords.")
    base, remainder = divmod(n, len(ordered))
    return {keyword: base + (1 if index < remainder else 0) for index, keyword in enumerate(ordered)}


def _drop_near_dup_extras(
    frame: pd.DataFrame,
    *,
    text_key: str,
    threshold: float,
    seed: int,
) -> pd.DataFrame:
    """Keep one row per near-duplicate cluster so splits cannot leak near-copies."""
    if frame.empty:
        return frame
    ids = frame["id"].astype(str).tolist()
    texts = frame[text_key].fillna("").astype(str).tolist()
    drop: set[str] = set()
    clusters = _near_dup_member_lists(ids, texts, threshold=threshold, seed=seed)
    for members in clusters:
        keep = sorted(members)[0]
        drop.update(member for member in members if member != keep)
    return frame[~frame["id"].astype(str).isin(drop)].copy()


def _near_dup_member_lists(
    ids: Sequence[str],
    texts: Sequence[str],
    *,
    threshold: float,
    seed: int,
) -> list[list[str]]:
    """Return near-duplicate id clusters using the QA MinHash+Jaccard rule."""
    from collections import defaultdict

    n = len(ids)
    if n < 2:
        return []
    shingle_sets = [_shingles(text) for text in texts]
    signatures = [_minhash(shingles, NEAR_DUP_PERMUTATIONS, seed) for shingles in shingle_sets]
    rows_per_band = NEAR_DUP_PERMUTATIONS // NEAR_DUP_BANDS
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for index, signature in enumerate(signatures):
        for band in range(NEAR_DUP_BANDS):
            start = band * rows_per_band
            key = (band, tuple(int(v) for v in signature[start : start + rows_per_band]))
            buckets[key].append(index)

    parent = list(range(n))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        root_l, root_r = find(left), find(right)
        if root_l != root_r:
            parent[root_r] = root_l

    seen: set[tuple[int, int]] = set()
    for members in buckets.values():
        uniq = sorted(set(members))
        for i, left in enumerate(uniq):
            for right in uniq[i + 1 :]:
                pair = (left, right)
                if pair in seen:
                    continue
                seen.add(pair)
                a = shingle_sets[left]
                b = shingle_sets[right]
                if not a and not b:
                    score = 1.0
                elif not a or not b:
                    score = 0.0
                else:
                    score = len(a & b) / len(a | b)
                if score >= threshold:
                    union(left, right)
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(n):
        groups[find(index)].append(index)
    return [[str(ids[i]) for i in members] for members in groups.values() if len(members) > 1]


def sample_candidates(
    cvs: pd.DataFrame,
    jds: pd.DataFrame,
    config: PairingConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Seeded sample of CVs and JDs per shared keyword, after near-dup thinning."""
    rng = np.random.default_rng(config.seed)
    shared = sorted(set(cvs["primary_keyword"].astype(str)) & set(jds["primary_keyword"].astype(str)))
    if not shared:
        raise ValueError("No shared primary_keyword values between CVs and JDs.")

    cv_parts: list[pd.DataFrame] = []
    jd_parts: list[pd.DataFrame] = []
    for keyword in shared:
        cv_pool = cvs[cvs["primary_keyword"].astype(str) == keyword]
        jd_pool = jds[jds["primary_keyword"].astype(str) == keyword]
        # Oversample, then drop near-duplicate extras. Full-keyword MinHash is too slow.
        n_cv = min(config.candidate_cvs_per_keyword * 2, len(cv_pool))
        n_jd = min(config.candidate_jds_per_keyword * 2, len(jd_pool))
        if n_cv == 0 or n_jd == 0:
            continue
        cv_idx = rng.choice(len(cv_pool), size=n_cv, replace=False)
        jd_idx = rng.choice(len(jd_pool), size=n_jd, replace=False)
        cv_sampled = _drop_near_dup_extras(
            cv_pool.iloc[np.sort(cv_idx)],
            text_key="cv_text",
            threshold=config.near_dup_threshold,
            seed=config.seed,
        ).head(config.candidate_cvs_per_keyword)
        jd_sampled = _drop_near_dup_extras(
            jd_pool.iloc[np.sort(jd_idx)],
            text_key="jd_text",
            threshold=config.near_dup_threshold,
            seed=config.seed,
        ).head(config.candidate_jds_per_keyword)
        if cv_sampled.empty or jd_sampled.empty:
            continue
        cv_parts.append(cv_sampled)
        jd_parts.append(jd_sampled)

    # JD-only keywords can still serve as weak (cross-role) targets.
    jd_only = sorted(set(jds["primary_keyword"].astype(str)) - set(shared))
    for keyword in jd_only:
        jd_pool = jds[jds["primary_keyword"].astype(str) == keyword]
        n_jd = min(config.candidate_jds_per_keyword * 2, len(jd_pool))
        if n_jd == 0:
            continue
        jd_idx = rng.choice(len(jd_pool), size=n_jd, replace=False)
        jd_sampled = _drop_near_dup_extras(
            jd_pool.iloc[np.sort(jd_idx)],
            text_key="jd_text",
            threshold=config.near_dup_threshold,
            seed=config.seed,
        ).head(config.candidate_jds_per_keyword)
        if not jd_sampled.empty:
            jd_parts.append(jd_sampled)

    cv_sample = pd.concat(cv_parts, ignore_index=True) if cv_parts else cvs.iloc[0:0]
    jd_sample = pd.concat(jd_parts, ignore_index=True) if jd_parts else jds.iloc[0:0]
    return cv_sample, jd_sample, shared


def embed_frame(frame: pd.DataFrame, text_key: str, embedder: Embedder) -> np.ndarray:
    texts = frame[text_key].fillna("").astype(str).tolist()
    if not texts:
        return np.zeros((0, 1), dtype=np.float64)
    vectors = embedder.encode(texts)
    if vectors.shape[0] != len(texts):
        raise ValueError("Embedder returned the wrong number of vectors.")
    return vectors


def _cosine_matrix(cv_vectors: np.ndarray, jd_vectors: np.ndarray) -> np.ndarray:
    if cv_vectors.size == 0 or jd_vectors.size == 0:
        return np.zeros((cv_vectors.shape[0], jd_vectors.shape[0]), dtype=np.float64)
    return cv_vectors @ jd_vectors.T


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def _row_record(
    cv: Mapping[str, Any],
    jd: Mapping[str, Any],
    *,
    tier: str,
    similarity: float,
) -> dict[str, Any]:
    cv_id = str(cv["id"])
    jd_id = str(jd["id"])
    cv_keyword = str(cv["primary_keyword"])
    jd_keyword = str(jd["primary_keyword"])
    return {
        "pair_id": pair_id_for(cv_id, jd_id),
        "cv_id": cv_id,
        "jd_id": jd_id,
        "cv_keyword": cv_keyword,
        "jd_keyword": jd_keyword,
        "primary_keyword": cv_keyword,
        "tier": tier,
        "similarity": float(similarity),
        "cv_text": str(cv["cv_text"]),
        "jd_text": str(jd["jd_text"]),
    }


def select_pairs(
    cvs: pd.DataFrame,
    jds: pd.DataFrame,
    cv_vectors: np.ndarray,
    jd_vectors: np.ndarray,
    config: PairingConfig,
    shared_keywords: Sequence[str],
) -> pd.DataFrame:
    """Greedy unique-CV / unique-JD selection of strong, partial, then weak pairs."""
    cv_rows = cvs.to_dict(orient="records")
    jd_rows = jds.to_dict(orient="records")
    similarity = _cosine_matrix(cv_vectors, jd_vectors)
    quotas = allocate_keyword_quotas(list(shared_keywords), config.per_tier)
    rng = np.random.default_rng(config.seed)

    used_cv: set[str] = set()
    used_jd: set[str] = set()
    selected: list[dict[str, Any]] = []

    cv_by_keyword: dict[str, list[int]] = {keyword: [] for keyword in shared_keywords}
    jd_by_keyword: dict[str, list[int]] = {}
    for index, row in enumerate(cv_rows):
        keyword = str(row["primary_keyword"])
        cv_by_keyword.setdefault(keyword, []).append(index)
    for index, row in enumerate(jd_rows):
        jd_by_keyword.setdefault(str(row["primary_keyword"]), []).append(index)

    def unused_cv(keyword: str) -> list[int]:
        return [i for i in cv_by_keyword.get(keyword, []) if str(cv_rows[i]["id"]) not in used_cv]

    def unused_jd(keyword: str | None = None) -> list[int]:
        if keyword is None:
            indices = range(len(jd_rows))
        else:
            indices = jd_by_keyword.get(keyword, [])
        return [i for i in indices if str(jd_rows[i]["id"]) not in used_jd]

    def take(cv_index: int, jd_index: int, tier: str) -> None:
        used_cv.add(str(cv_rows[cv_index]["id"]))
        used_jd.add(str(jd_rows[jd_index]["id"]))
        selected.append(
            _row_record(
                cv_rows[cv_index],
                jd_rows[jd_index],
                tier=tier,
                similarity=float(similarity[cv_index, jd_index]),
            )
        )

    def fill_same_keyword(tier: str, score_ok: Callable[[float, float, float], bool]) -> None:
        counts = {keyword: 0 for keyword in shared_keywords}
        # Per-keyword thresholds from same-keyword candidate scores.
        thresholds: dict[str, tuple[float, float]] = {}
        for keyword in shared_keywords:
            scores = [
                float(similarity[i, j])
                for i in cv_by_keyword.get(keyword, [])
                for j in jd_by_keyword.get(keyword, [])
            ]
            thresholds[keyword] = (
                _quantile(scores, config.partial_low_quantile),
                _quantile(scores, config.strong_quantile),
            )
        order = list(shared_keywords)
        rng.shuffle(order)
        progressed = True
        while progressed:
            progressed = False
            for keyword in order:
                if counts[keyword] >= quotas[keyword]:
                    continue
                low, high = thresholds[keyword]
                best: tuple[float, int, int] | None = None
                for cv_index in unused_cv(keyword):
                    for jd_index in unused_jd(keyword):
                        score = float(similarity[cv_index, jd_index])
                        if not score_ok(score, low, high):
                            continue
                        rank = score if tier == "strong" else -abs(score - (low + high) / 2.0)
                        if best is None or rank > best[0]:
                            best = (rank, cv_index, jd_index)
                if best is None:
                    continue
                take(best[1], best[2], tier)
                counts[keyword] += 1
                progressed = True
        missing = config.per_tier - sum(counts.values())
        if missing:
            # Redistribute unused quota to keywords that still have eligible matches.
            progressed = True
            while missing and progressed:
                progressed = False
                for keyword in order:
                    if missing <= 0:
                        break
                    low, high = thresholds[keyword]
                    best = None
                    for cv_index in unused_cv(keyword):
                        for jd_index in unused_jd(keyword):
                            score = float(similarity[cv_index, jd_index])
                            if not score_ok(score, low, high):
                                continue
                            rank = score if tier == "strong" else -abs(score - (low + high) / 2.0)
                            if best is None or rank > best[0]:
                                best = (rank, cv_index, jd_index)
                    if best is None:
                        continue
                    take(best[1], best[2], tier)
                    counts[keyword] += 1
                    missing -= 1
                    progressed = True
        if sum(1 for row in selected if row["tier"] == tier) != config.per_tier:
            raise RuntimeError(
                f"Could not fill {config.per_tier} {tier} pairs; "
                f"selected {sum(1 for row in selected if row['tier'] == tier)}."
            )

    fill_same_keyword("strong", lambda score, _low, high: score >= high)
    fill_same_keyword("partial", lambda score, low, high: low <= score < high)

    weak_counts = {keyword: 0 for keyword in shared_keywords}
    order = list(shared_keywords)
    rng.shuffle(order)
    progressed = True
    while progressed:
        progressed = False
        for keyword in order:
            if weak_counts[keyword] >= quotas[keyword]:
                continue
            best: tuple[float, int, int] | None = None
            for cv_index in unused_cv(keyword):
                for jd_index in unused_jd():
                    if str(jd_rows[jd_index]["primary_keyword"]) == keyword:
                        continue
                    score = float(similarity[cv_index, jd_index])
                    # Prefer the lowest cross-keyword similarity.
                    rank = -score
                    if best is None or rank > best[0]:
                        best = (rank, cv_index, jd_index)
            if best is None:
                continue
            take(best[1], best[2], "weak")
            weak_counts[keyword] += 1
            progressed = True
    missing = config.per_tier - sum(weak_counts.values())
    progressed = True
    while missing and progressed:
        progressed = False
        for keyword in order:
            if missing <= 0:
                break
            best = None
            for cv_index in unused_cv(keyword):
                for jd_index in unused_jd():
                    if str(jd_rows[jd_index]["primary_keyword"]) == keyword:
                        continue
                    score = float(similarity[cv_index, jd_index])
                    rank = -score
                    if best is None or rank > best[0]:
                        best = (rank, cv_index, jd_index)
            if best is None:
                continue
            take(best[1], best[2], "weak")
            weak_counts[keyword] += 1
            missing -= 1
            progressed = True
    if sum(1 for row in selected if row["tier"] == "weak") != config.per_tier:
        raise RuntimeError(
            f"Could not fill {config.per_tier} weak pairs; "
            f"selected {sum(1 for row in selected if row['tier'] == 'weak')}."
        )

    frame = pd.DataFrame(selected)
    frame = frame.sort_values(["tier", "primary_keyword", "pair_id"], kind="mergesort").reset_index(
        drop=True
    )
    if frame["cv_id"].nunique() != len(frame) or frame["jd_id"].nunique() != len(frame):
        raise RuntimeError("Selected pairs reused a cv_id or jd_id.")
    return frame


def similarity_summary(pairs: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per-tier cosine-similarity quantiles for the report."""
    summary: dict[str, dict[str, float]] = {}
    for tier in TIERS:
        values = pairs.loc[pairs["tier"] == tier, "similarity"].astype(float).to_numpy()
        if values.size == 0:
            summary[tier] = {"n": 0}
            continue
        summary[tier] = {
            "n": int(values.size),
            "min": float(values.min()),
            "p25": float(np.quantile(values, 0.25)),
            "median": float(np.median(values)),
            "p75": float(np.quantile(values, 0.75)),
            "max": float(values.max()),
            "mean": float(values.mean()),
        }
    return summary


def build_pairs(
    cvs: pd.DataFrame,
    jds: pd.DataFrame,
    config: PairingConfig,
    embedder: Embedder,
) -> pd.DataFrame:
    """Sample, embed, and select the configured number of tiered pairs."""
    cv_sample, jd_sample, shared = sample_candidates(cvs, jds, config)
    cv_vectors = embed_frame(cv_sample, "cv_text", embedder)
    jd_vectors = embed_frame(jd_sample, "jd_text", embedder)
    return select_pairs(cv_sample, jd_sample, cv_vectors, jd_vectors, config, shared)

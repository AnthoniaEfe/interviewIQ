"""Exact and near-duplicate detection for preprocessed records.

Serves: RO3 | Phase 0 preprocessing.

An *exact duplicate* has the same SHA-256 hash after lexical normalisation.
A *near-duplicate* is a different string whose TF-IDF cosine similarity, or
MinHash Jaccard estimate, is at least a configurable threshold. Clusters are
returned so a human can inspect them. One representative is kept: the longest
text, then the lowest identifier.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from qgen.data.prep.text import lexical_form

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def text_hash(text: str) -> str:
    return hashlib.sha256(lexical_form(text).encode()).hexdigest()


def _record_id(record: Mapping[str, Any], index: int) -> str:
    value = record.get("id")
    return str(value) if value is not None else f"row-{index}"


def _record_text(record: Mapping[str, Any], text_key: str) -> str:
    return "" if record.get(text_key) is None else str(record.get(text_key))


def _choose_representative(members: Sequence[Mapping[str, Any]], text_key: str) -> str:
    ranked = sorted(
        members,
        key=lambda row: (-len(_record_text(row, text_key)), str(row.get("id", ""))),
    )
    return str(ranked[0].get("id"))


def exact_dedupe(
    records: Sequence[Mapping[str, Any]],
    *,
    text_key: str = "text",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop exact lexical duplicates. Return kept records and duplicate clusters."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        item = dict(record)
        item.setdefault("id", _record_id(record, index))
        groups[text_hash(_record_text(item, text_key))].append(item)

    kept: list[dict[str, Any]] = []
    clusters: list[dict[str, Any]] = []
    for digest, members in groups.items():
        representative = _choose_representative(members, text_key)
        kept.extend(member for member in members if str(member.get("id")) == representative)
        if len(members) > 1:
            clusters.append(
                {
                    "kind": "exact",
                    "hash": digest,
                    "representative_id": representative,
                    "member_ids": [str(member.get("id")) for member in members],
                    "size": len(members),
                }
            )
    kept.sort(key=lambda row: str(row.get("id")))
    return kept, clusters


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(lexical_form(text))


def _tfidf_matrix(texts: Sequence[str]) -> np.ndarray:
    docs = [_tokenize(text) for text in texts]
    vocab: dict[str, int] = {}
    for tokens in docs:
        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
    if not vocab:
        return np.zeros((len(texts), 1), dtype=float)
    tf = np.zeros((len(texts), len(vocab)), dtype=float)
    df = np.zeros(len(vocab), dtype=float)
    for row, tokens in enumerate(docs):
        if not tokens:
            continue
        for token in tokens:
            tf[row, vocab[token]] += 1.0
        tf[row] /= len(tokens)
        present = {vocab[token] for token in tokens}
        for col in present:
            df[col] += 1.0
    idf = np.log((1.0 + len(texts)) / (1.0 + df)) + 1.0
    matrix = tf * idf
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def _shingles(text: str, size: int) -> set[str]:
    tokens = _tokenize(text)
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def _minhash_signature(shingles: Iterable[str], permutations: int, seed: int) -> np.ndarray:
    signature = np.full(permutations, np.iinfo(np.uint64).max, dtype=np.uint64)
    for shingle in shingles:
        digest = hashlib.sha256(f"{seed}:{shingle}".encode()).digest()
        base = int.from_bytes(digest[:8], "little")
        for index in range(permutations):
            # Mix the shingle hash with the permutation index; deterministic and seedable.
            mixed = (base ^ (index + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            signature[index] = min(int(signature[index]), mixed)
    return signature


def _connected_clusters(pairs: Sequence[tuple[int, int]], n: int) -> list[list[int]]:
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

    for left, right in pairs:
        union(left, right)
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(n):
        groups[find(index)].append(index)
    return [members for members in groups.values() if len(members) > 1]


def near_duplicate_clusters(
    records: Sequence[Mapping[str, Any]],
    *,
    text_key: str = "text",
    threshold: float = 0.90,
    method: str = "tfidf",
    shingle_size: int = 3,
    minhash_permutations: int = 64,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Return near-duplicate clusters at or above ``threshold``."""
    items = []
    for index, record in enumerate(records):
        item = dict(record)
        item.setdefault("id", _record_id(record, index))
        items.append(item)
    n = len(items)
    if n < 2:
        return []
    texts = [_record_text(item, text_key) for item in items]
    pairs: list[tuple[int, int]] = []
    scores: dict[tuple[int, int], float] = {}

    if method == "tfidf":
        matrix = _tfidf_matrix(texts)
        similarity = matrix @ matrix.T
        for i in range(n):
            for j in range(i + 1, n):
                score = float(similarity[i, j])
                if score >= threshold:
                    pairs.append((i, j))
                    scores[(i, j)] = score
    elif method == "minhash":
        signatures = [
            _minhash_signature(_shingles(text, shingle_size), minhash_permutations, seed)
            for text in texts
        ]
        for i in range(n):
            for j in range(i + 1, n):
                score = float(np.mean(signatures[i] == signatures[j]))
                if score >= threshold:
                    pairs.append((i, j))
                    scores[(i, j)] = score
    else:
        raise ValueError("near-dup method must be 'tfidf' or 'minhash'")

    clusters: list[dict[str, Any]] = []
    for members in _connected_clusters(pairs, n):
        member_records = [items[index] for index in members]
        representative = _choose_representative(member_records, text_key)
        pair_scores = [
            {
                "left_id": str(items[i].get("id")),
                "right_id": str(items[j].get("id")),
                "score": scores[(i, j)] if (i, j) in scores else scores[(j, i)],
            }
            for i in members
            for j in members
            if i < j and ((i, j) in scores or (j, i) in scores)
        ]
        clusters.append(
            {
                "kind": "near",
                "method": method,
                "threshold": threshold,
                "representative_id": representative,
                "member_ids": [str(items[index].get("id")) for index in members],
                "size": len(members),
                "pair_scores": pair_scores,
            }
        )
    return clusters


def dedupe_records(
    records: Sequence[Mapping[str, Any]],
    *,
    text_key: str = "text",
    threshold: float = 0.90,
    method: str = "tfidf",
    shingle_size: int = 3,
    minhash_permutations: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact-dedupe, then drop near-duplicates, keeping one representative each."""
    exact_kept, exact_clusters = exact_dedupe(records, text_key=text_key)
    near_clusters = near_duplicate_clusters(
        exact_kept,
        text_key=text_key,
        threshold=threshold,
        method=method,
        shingle_size=shingle_size,
        minhash_permutations=minhash_permutations,
        seed=seed,
    )
    drop_ids = {
        member_id
        for cluster in near_clusters
        for member_id in cluster["member_ids"]
        if member_id != cluster["representative_id"]
    }
    kept = [row for row in exact_kept if str(row.get("id")) not in drop_ids]
    return {
        "kept": kept,
        "exact_clusters": exact_clusters,
        "near_clusters": near_clusters,
        "n_input": len(records),
        "n_kept": len(kept),
    }

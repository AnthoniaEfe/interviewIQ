"""Group splits, gold and human-eval flags, and the freeze manifest.

Serves: RO3 | Phase 0.4.

A *group split* puts whole groups into either dev or test. Here a group is
the set of pairs that share a ``cv_id``, a ``jd_id``, or a near-duplicate
document, so the two splits share no CV and no JD. Gold-annotation and
human-evaluation subsets are drawn after the split and stratified by tier.
The manifest hash is SHA-256 over the sorted pair identifiers.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qgen.config import ConfigError, require_set
from qgen.data.pairs import TIERS, _near_dup_member_lists

FLAG_COLUMNS = ("gold", "double_annotated", "human_eval")


class SplitError(RuntimeError):
    """Raised when a split or manifest check fails."""


def pair_ids_sha256(pair_ids: Sequence[str]) -> str:
    """SHA-256 over sorted pair ids, one id per line, trailing newline."""
    payload = "".join(f"{pair_id}\n" for pair_id in sorted(pair_ids))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _allocate_tier_counts(n: int) -> dict[str, int]:
    base, remainder = divmod(n, len(TIERS))
    counts = {tier: base for tier in TIERS}
    for tier in TIERS[:remainder]:
        counts[tier] += 1
    return counts


def _union_find(ids: Sequence[str]) -> tuple[dict[str, str], Any, Any]:
    parent = {item: item for item in ids}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        root_l, root_r = find(left), find(right)
        if root_l != root_r:
            parent[root_r] = root_l

    return parent, find, union


def build_groups(pairs: pd.DataFrame, *, near_dup_threshold: float, seed: int) -> dict[str, str]:
    """Map each pair_id to a group id that must stay inside one split."""
    pair_ids = pairs["pair_id"].astype(str).tolist()
    _, find, union = _union_find(pair_ids)

    by_cv: dict[str, list[str]] = defaultdict(list)
    by_jd: dict[str, list[str]] = defaultdict(list)
    for row in pairs.itertuples(index=False):
        by_cv[str(row.cv_id)].append(str(row.pair_id))
        by_jd[str(row.jd_id)].append(str(row.pair_id))
    for members in list(by_cv.values()) + list(by_jd.values()):
        for other in members[1:]:
            union(members[0], other)

    unique_cvs = pairs.drop_duplicates("cv_id")
    unique_jds = pairs.drop_duplicates("jd_id")
    cv_clusters = _near_dup_member_lists(
        unique_cvs["cv_id"].astype(str).tolist(),
        unique_cvs["cv_text"].fillna("").astype(str).tolist(),
        threshold=near_dup_threshold,
        seed=seed,
    )
    jd_clusters = _near_dup_member_lists(
        unique_jds["jd_id"].astype(str).tolist(),
        unique_jds["jd_text"].fillna("").astype(str).tolist(),
        threshold=near_dup_threshold,
        seed=seed,
    )
    cv_to_pairs = {str(row.cv_id): str(row.pair_id) for row in pairs.itertuples(index=False)}
    jd_to_pairs = {str(row.jd_id): str(row.pair_id) for row in pairs.itertuples(index=False)}
    for members in cv_clusters:
        pair_members = [cv_to_pairs[doc_id] for doc_id in members if doc_id in cv_to_pairs]
        for other in pair_members[1:]:
            union(pair_members[0], other)
    for members in jd_clusters:
        pair_members = [jd_to_pairs[doc_id] for doc_id in members if doc_id in jd_to_pairs]
        for other in pair_members[1:]:
            union(pair_members[0], other)
    return {pair_id: find(pair_id) for pair_id in pair_ids}


def assign_group_split(
    pairs: pd.DataFrame,
    *,
    n_dev: int,
    n_test: int,
    seed: int,
    near_dup_threshold: float,
) -> pd.DataFrame:
    """Assign dev/test so groups, and therefore cv_id/jd_id, do not cross splits."""
    if n_dev + n_test != len(pairs):
        raise SplitError(f"dev ({n_dev}) + test ({n_test}) must equal pair count {len(pairs)}")
    groups = build_groups(pairs, near_dup_threshold=near_dup_threshold, seed=seed)
    frame = pairs.copy()
    frame["group_id"] = frame["pair_id"].astype(str).map(groups)

    rng = np.random.default_rng(seed)
    target_dev = _allocate_tier_counts(n_dev)
    assigned: dict[str, str] = {}
    dev_counts = {tier: 0 for tier in TIERS}

    # Assign groups tier-by-tier. Mixed-tier groups are rare (unique ids) but kept intact.
    group_rows: dict[str, pd.DataFrame] = {
        group_id: block for group_id, block in frame.groupby("group_id", sort=True)
    }
    by_tier: dict[str, list[str]] = {tier: [] for tier in TIERS}
    mixed: list[str] = []
    for group_id, block in group_rows.items():
        tiers = set(block["tier"].astype(str))
        if len(tiers) == 1:
            by_tier[next(iter(tiers))].append(group_id)
        else:
            mixed.append(group_id)

    for tier in TIERS:
        group_ids = by_tier[tier]
        rng.shuffle(group_ids)
        for group_id in group_ids:
            size = int(len(group_rows[group_id]))
            if dev_counts[tier] + size <= target_dev[tier]:
                assigned[group_id] = "dev"
                dev_counts[tier] += size
            else:
                assigned[group_id] = "test"
    for group_id in mixed:
        assigned[group_id] = "test"

    # If a tier undershot because of group sizes, move the smallest test groups to dev.
    for tier in TIERS:
        if dev_counts[tier] >= target_dev[tier]:
            continue
        candidates = [
            group_id
            for group_id in by_tier[tier]
            if assigned[group_id] == "test"
        ]
        candidates.sort(key=lambda group_id: (len(group_rows[group_id]), group_id))
        for group_id in candidates:
            size = int(len(group_rows[group_id]))
            if dev_counts[tier] + size > target_dev[tier]:
                continue
            assigned[group_id] = "dev"
            dev_counts[tier] += size
            if dev_counts[tier] >= target_dev[tier]:
                break

    frame["split"] = frame["group_id"].map(assigned)
    if frame["split"].isna().any():
        raise SplitError("Some pairs were not assigned a split.")

    # Repair global sizes if tier rounding missed the requested totals.
    n_dev_now = int((frame["split"] == "dev").sum())
    if n_dev_now != n_dev:
        frame = _rebalance_split(frame, n_dev=n_dev, seed=seed)

    assert_group_split(frame)
    if int((frame["split"] == "dev").sum()) != n_dev:
        raise SplitError(
            f"Dev split has {(frame['split'] == 'dev').sum()} pairs, expected {n_dev}."
        )
    if int((frame["split"] == "test").sum()) != n_test:
        raise SplitError(
            f"Test split has {(frame['split'] == 'test').sum()} pairs, expected {n_test}."
        )
    return frame


def _rebalance_split(frame: pd.DataFrame, *, n_dev: int, seed: int) -> pd.DataFrame:
    """Move whole groups until the dev split has ``n_dev`` pairs."""
    rng = np.random.default_rng(seed + 1)
    result = frame.copy()
    while int((result["split"] == "dev").sum()) != n_dev:
        n_now = int((result["split"] == "dev").sum())
        source = "test" if n_now < n_dev else "dev"
        groups = (
            result[result["split"] == source]
            .groupby("group_id", sort=True)
            .size()
            .reset_index(name="size")
        )
        groups = groups.iloc[rng.permutation(len(groups))]
        moved = False
        need = abs(n_dev - n_now)
        for row in groups.itertuples(index=False):
            if int(row.size) <= need:
                result.loc[result["group_id"] == row.group_id, "split"] = (
                    "dev" if source == "test" else "test"
                )
                moved = True
                break
        if not moved:
            raise SplitError("Could not rebalance the group split to the requested sizes.")
    return result


def assert_group_split(pairs: pd.DataFrame) -> None:
    """Fail if any cv_id or jd_id appears in both dev and test."""
    if "split" not in pairs.columns:
        raise SplitError("Pairs table has no split column.")
    for column in ("cv_id", "jd_id"):
        dev_ids = set(pairs.loc[pairs["split"] == "dev", column].astype(str))
        test_ids = set(pairs.loc[pairs["split"] == "test", column].astype(str))
        leaked = sorted(dev_ids & test_ids)
        if leaked:
            raise SplitError(f"{column} appears in both dev and test: {leaked[:5]}")


def _sample_stratified(
    frame: pd.DataFrame,
    n: int,
    *,
    seed: int,
) -> pd.DataFrame:
    """Draw ``n`` rows stratified by tier."""
    if n > len(frame):
        raise SplitError(f"Cannot sample {n} rows from {len(frame)}.")
    targets = _allocate_tier_counts(n)
    rng = np.random.default_rng(seed)
    chosen: list[pd.DataFrame] = []
    leftover = 0
    for tier in TIERS:
        pool = frame[frame["tier"] == tier]
        take = min(targets[tier], len(pool))
        leftover += targets[tier] - take
        if take:
            idx = rng.choice(len(pool), size=take, replace=False)
            chosen.append(pool.iloc[np.sort(idx)])
    selected = pd.concat(chosen, ignore_index=True) if chosen else frame.iloc[0:0]
    if leftover:
        remaining = frame[~frame["pair_id"].isin(selected["pair_id"])]
        if leftover > len(remaining):
            raise SplitError("Not enough rows to finish stratified sampling.")
        idx = rng.choice(len(remaining), size=leftover, replace=False)
        selected = pd.concat([selected, remaining.iloc[np.sort(idx)]], ignore_index=True)
    if len(selected) != n:
        raise SplitError(f"Stratified sample has {len(selected)} rows, expected {n}.")
    return selected


def assign_annotation_flags(
    pairs: pd.DataFrame,
    *,
    gold_from_dev: int,
    gold_from_test: int,
    double_annotated: int,
    human_eval_n: int,
    seed: int,
) -> pd.DataFrame:
    """Flag gold, double-annotated, and human-eval pairs. Human-eval is test-only."""
    frame = pairs.copy()
    for column in FLAG_COLUMNS:
        frame[column] = False

    gold_dev = _sample_stratified(frame[frame["split"] == "dev"], gold_from_dev, seed=seed)
    gold_test = _sample_stratified(frame[frame["split"] == "test"], gold_from_test, seed=seed + 1)
    gold_ids = set(gold_dev["pair_id"].astype(str)) | set(gold_test["pair_id"].astype(str))
    frame.loc[frame["pair_id"].isin(gold_ids), "gold"] = True

    if double_annotated > gold_from_test:
        raise ConfigError("gold.double_annotated cannot exceed gold.from_test")
    double = _sample_stratified(gold_test, double_annotated, seed=seed + 2)
    frame.loc[frame["pair_id"].isin(set(double["pair_id"].astype(str))), "double_annotated"] = True

    test_pool = frame[(frame["split"] == "test") & (~frame["gold"])]
    if human_eval_n > len(test_pool):
        test_pool = frame[frame["split"] == "test"]
    human = _sample_stratified(test_pool, human_eval_n, seed=seed + 3)
    frame.loc[frame["pair_id"].isin(set(human["pair_id"].astype(str))), "human_eval"] = True

    if int(frame["gold"].sum()) != gold_from_dev + gold_from_test:
        raise SplitError("Gold flag count does not match config.")
    if int(frame["double_annotated"].sum()) != double_annotated:
        raise SplitError("double_annotated count does not match config.")
    if int((frame["double_annotated"] & ~frame["gold"]).sum()):
        raise SplitError("double_annotated pairs must be a subset of gold.")
    if int((frame["double_annotated"] & (frame["split"] != "test")).sum()):
        raise SplitError("double_annotated pairs must come from the test gold subset.")
    if int(frame["human_eval"].sum()) != human_eval_n:
        raise SplitError("human_eval count does not match config.")
    if int((frame["human_eval"] & (frame["split"] != "test")).sum()):
        raise SplitError("human_eval pairs must come from the test split.")
    return frame


def load_split_sizes(data_cfg: Mapping[str, Any]) -> dict[str, int]:
    pairs = data_cfg.get("pairs") or {}
    gold = data_cfg.get("gold") or {}
    human = data_cfg.get("human_eval") or {}
    sizes = {
        "seed": int(require_set(data_cfg.get("seed"), "data.seed")),
        "dev": int(require_set(pairs.get("dev"), "data.pairs.dev")),
        "test": int(require_set(pairs.get("test"), "data.pairs.test")),
        "gold_from_dev": int(require_set(gold.get("from_dev"), "data.gold.from_dev")),
        "gold_from_test": int(require_set(gold.get("from_test"), "data.gold.from_test")),
        "double_annotated": int(
            require_set(gold.get("double_annotated"), "data.gold.double_annotated")
        ),
        "human_eval": int(require_set(human.get("n_pairs"), "data.human_eval.n_pairs")),
    }
    if sizes["dev"] + sizes["test"] != int(require_set(pairs.get("total"), "data.pairs.total")):
        raise ConfigError("data.pairs.dev + data.pairs.test must equal data.pairs.total")
    return sizes


def build_manifest(
    pairs: pd.DataFrame,
    *,
    seed: int,
    embedding_model: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the freeze manifest. Does not hash the manifest itself."""
    records = []
    ordered = pairs.sort_values("pair_id", kind="mergesort")
    for row in ordered.itertuples(index=False):
        records.append(
            {
                "pair_id": str(row.pair_id),
                "cv_id": str(row.cv_id),
                "jd_id": str(row.jd_id),
                "primary_keyword": str(row.primary_keyword),
                "cv_keyword": str(row.cv_keyword),
                "jd_keyword": str(row.jd_keyword),
                "tier": str(row.tier),
                "split": str(row.split),
                "similarity": float(row.similarity),
                "gold": bool(row.gold),
                "double_annotated": bool(row.double_annotated),
                "human_eval": bool(row.human_eval),
            }
        )
    pair_ids = [item["pair_id"] for item in records]
    manifest: dict[str, Any] = {
        "seed": seed,
        "embedding_model": embedding_model,
        "n_pairs": len(records),
        "pair_ids_sha256": pair_ids_sha256(pair_ids),
        "pairs": records,
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_split_artifacts(
    pairs: pd.DataFrame,
    output_dir: Path,
    manifest: Mapping[str, Any],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / "pairs.parquet"
    manifest_path = output_dir / "manifest.json"
    pairs.to_parquet(parquet_path, index=False)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return parquet_path, manifest_path


def verify_splits(output_dir: Path) -> dict[str, Any]:
    """Recompute the pair-id hash and check parquet/manifest agreement."""
    manifest_path = output_dir / "manifest.json"
    parquet_path = output_dir / "pairs.parquet"
    if not manifest_path.is_file():
        raise SplitError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("pairs")
    if not isinstance(records, list) or not records:
        raise SplitError("Manifest has no pair records.")
    pair_ids = [str(item["pair_id"]) for item in records]
    expected = str(manifest.get("pair_ids_sha256") or "")
    actual = pair_ids_sha256(pair_ids)
    if actual != expected:
        raise SplitError(
            f"Manifest pair_ids_sha256 mismatch: stored {expected}, recomputed {actual}."
        )
    if parquet_path.is_file():
        table = pd.read_parquet(parquet_path)
        table_ids = table["pair_id"].astype(str).tolist()
        if pair_ids_sha256(table_ids) != expected:
            raise SplitError("pairs.parquet pair ids do not match the manifest hash.")
        if set(table_ids) != set(pair_ids):
            raise SplitError("pairs.parquet pair ids differ from the manifest.")
        assert_group_split(table)
    else:
        frame = pd.DataFrame(records)
        assert_group_split(frame)
    return {
        "ok": True,
        "n_pairs": len(pair_ids),
        "pair_ids_sha256": actual,
        "parquet_present": parquet_path.is_file(),
    }

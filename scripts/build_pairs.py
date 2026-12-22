#!/usr/bin/env python3
"""Build and freeze the 300 stratified Djinni CV–JD pairs. No LLM calls.

Serves: RO3 | Phase 0.4.

Usage:
    python scripts/build_pairs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.config import ConfigError, load_yaml
from qgen.data.freeze import FreezeMismatchError, verify_preprocessing_freeze
from qgen.data.pairs import build_pairs, load_pairing_config, make_embedder, similarity_summary
from qgen.data.splits import (
    SplitError,
    assign_annotation_flags,
    assign_group_split,
    build_manifest,
    load_split_sizes,
    verify_splits,
    write_split_artifacts,
)


def _count_table(pairs: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    grouped = (
        pairs.groupby(["tier", "split", "primary_keyword"], sort=True)
        .size()
        .reset_index(name="n")
    )
    for row in grouped.itertuples(index=False):
        rows.append(
            {
                "tier": str(row.tier),
                "split": str(row.split),
                "primary_keyword": str(row.primary_keyword),
                "n": int(row.n),
            }
        )
    return rows


def main() -> int:
    try:
        verify_preprocessing_freeze(ROOT)
        data_cfg = load_yaml(ROOT / "configs" / "data.yaml")
        models_cfg = load_yaml(ROOT / "configs" / "models.yaml")
        prep_cfg = load_yaml(ROOT / "configs" / "prep.yaml")
        pairing = load_pairing_config(data_cfg, models_cfg, prep_cfg)
        sizes = load_split_sizes(data_cfg)
        cvs = pd.read_parquet(ROOT / "data" / "processed" / "djinni_cvs.parquet")
        jds = pd.read_parquet(ROOT / "data" / "processed" / "djinni_jds.parquet")
        print(
            f"Embedding candidates with {pairing.filter_model} "
            f"(local, seed {pairing.seed}). No LLM calls.",
            flush=True,
        )
        embedder = make_embedder(pairing.filter_model, project_root=ROOT)
        pairs = build_pairs(cvs, jds, pairing, embedder)
        pairs = assign_group_split(
            pairs,
            n_dev=sizes["dev"],
            n_test=sizes["test"],
            seed=sizes["seed"],
            near_dup_threshold=pairing.near_dup_threshold,
        )
        pairs = assign_annotation_flags(
            pairs,
            gold_from_dev=sizes["gold_from_dev"],
            gold_from_test=sizes["gold_from_test"],
            double_annotated=sizes["double_annotated"],
            human_eval_n=sizes["human_eval"],
            seed=sizes["seed"],
        )
        counts = _count_table(pairs)
        similarities = similarity_summary(pairs)
        manifest = build_manifest(
            pairs,
            seed=pairing.seed,
            embedding_model=pairing.filter_model,
            extra={
                "tier_split_keyword_counts": counts,
                "similarity_by_tier": similarities,
                "n_dev": int((pairs["split"] == "dev").sum()),
                "n_test": int((pairs["split"] == "test").sum()),
                "n_gold": int(pairs["gold"].sum()),
                "n_double_annotated": int(pairs["double_annotated"].sum()),
                "n_human_eval": int(pairs["human_eval"].sum()),
            },
        )
        parquet_path, manifest_path = write_split_artifacts(
            pairs, ROOT / "data" / "splits", manifest
        )
        verified = verify_splits(ROOT / "data" / "splits")
    except (ConfigError, FreezeMismatchError, SplitError, FileNotFoundError, RuntimeError) as exc:
        print(f"Pair construction failed: {exc}", file=sys.stderr)
        return 2

    summary = {
        "parquet": str(parquet_path.relative_to(ROOT)),
        "manifest": str(manifest_path.relative_to(ROOT)),
        "pair_ids_sha256": verified["pair_ids_sha256"],
        "n_pairs": verified["n_pairs"],
        "n_dev": manifest["n_dev"],
        "n_test": manifest["n_test"],
        "n_gold": manifest["n_gold"],
        "n_double_annotated": manifest["n_double_annotated"],
        "n_human_eval": manifest["n_human_eval"],
        "similarity_by_tier": similarities,
        "tier_split_keyword_counts": counts,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

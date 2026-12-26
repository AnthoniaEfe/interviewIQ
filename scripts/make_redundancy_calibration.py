#!/usr/bin/env python3
"""Build the redundancy calibration sample from development pools.

Serves: RO2, RO4-ii | Phase 2.6.

Dry-run is the default when pools are missing. Live pool generation needs
``--live --approved`` after the estimate is reviewed. Calibration refuses the
test split. Human export is capped by configs/annotation.yaml.

Usage:
    python scripts/make_redundancy_calibration.py
    python scripts/make_redundancy_calibration.py --live --approved
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.pairs import make_embedder
from qgen.diversity.calibration import (
    CalibrationError,
    human_packet_rows,
    load_pool_questions,
    planned_human_rows,
    require_dev_split,
    same_dimension_pairs,
    stratified_sample,
    write_csv,
)
from qgen.diversity.redundancy import EmbeddingCache, filter_model_name, load_redundancy_config
from qgen.generation.dev_pools import (
    estimate_dev_pools,
    generate_dev_pools,
    load_dev_pairs,
    pool_dir,
    pools_exist,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a blinded redundancy calibration task.")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--approved", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    try:
        require_dev_split(args.split)
        config = load_redundancy_config(ROOT)
        variant = str(config.get("pool_variant") or "nogap")
        pairs = load_dev_pairs(ROOT, limit=args.limit)
        pair_ids = pairs["pair_id"].astype(str).tolist()
        directory = pool_dir(ROOT, variant)
        if not pools_exist(ROOT, variant, pair_ids):
            if args.live:
                report = generate_dev_pools(
                    ROOT,
                    variant=variant,
                    split=args.split,
                    live=True,
                    approved=args.approved,
                    limit=args.limit,
                )
                print(json.dumps(report, indent=2))
            else:
                estimate = estimate_dev_pools(
                    ROOT, variant=variant, split=args.split, limit=args.limit
                )
                print(json.dumps(estimate, indent=2))
                print(
                    "Live pool generation was not started. "
                    "Re-run with --live --approved after reviewing the estimate.",
                    file=sys.stderr,
                )
                return 0
            if not pools_exist(ROOT, variant, pair_ids):
                raise CalibrationError("Live pool generation did not write every development pool.")
        questions = load_pool_questions(directory)
        model_name = filter_model_name(ROOT)
        embedder = make_embedder(model_name, project_root=ROOT)

        def encode(texts: list[str]) -> np.ndarray:
            return embedder.encode(texts)

        cache = EmbeddingCache(
            ROOT / "data" / "interim" / "redundancy_embeddings",
            encode,
            model_name=model_name,
        )
        candidates = same_dimension_pairs(
            questions, cache, bands=list(config.get("cosine_bands") or [])
        )
        sample = stratified_sample(
            candidates,
            n=int(config.get("calibration_pairs") or 300),
            seed=int(config.get("seed") or 42),
        )
        out_dir = ROOT / "data" / "annotations" / "redundancy"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sample.json").write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")
        human_n = planned_human_rows(ROOT, config)
        human_sample = stratified_sample(sample, n=human_n, seed=int(config.get("seed") or 42))
        packet = human_packet_rows(human_sample, cap=human_n)
        write_csv(out_dir / "A.csv", packet, ["item_id", "question_a", "question_b", "label"])
        write_csv(out_dir / "B.csv", packet, ["item_id", "question_a", "question_b", "label"])
        manifest = {
            "n_candidate_pairs": len(candidates),
            "n_calibration_pairs": len(sample),
            "n_human_rows": len(packet),
            "double_labelled": True,
            "variant": variant,
            "split": "dev",
            "hidden_fields": ["cosine", "dimension", "band", "arm", "variant", "pair_id"],
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        return 0
    except (CalibrationError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""F4. Pairwise similarity of questions within baseline sets.

Caption: Distribution of within-set mean pairwise cosine similarity.
Redundancy rates at the configured cosine thresholds are also available.

Interpretive sentence: Higher pairwise similarity indicates more overlap
among questions in the same set.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_pairwise(run_dirs: list[Path]) -> dict[str, list[float]]:
    values: dict[str, list[float]] = defaultdict(list)
    for run_dir in run_dirs:
        path = Path(run_dir) / "analysis" / "metrics_per_set.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                raw = row.get("mean_pairwise_similarity")
                if raw in (None, "", "TBD"):
                    continue
                values[str(row["arm"])].append(float(raw))
    return dict(values)


def main() -> int:
    parser = argparse.ArgumentParser(description="F4 pairwise similarity.")
    parser.add_argument("--run-id", nargs="+", required=True)
    parser.add_argument("--out", default=str(ROOT / "analysis" / "outputs" / "fig_04_pairwise_similarity.png"))
    args = parser.parse_args()
    import matplotlib.pyplot as plt

    from analysis.style import VARIANT_COLOURS, apply_style

    values = load_pairwise([ROOT / "experiments" / run_id for run_id in args.run_id])
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm, series in values.items():
        ax.hist(series, bins=20, alpha=0.45, label=arm, color=VARIANT_COLOURS.get(arm))
    ax.set_xlabel("Mean pairwise cosine similarity")
    ax.set_ylabel("Question sets")
    ax.legend()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

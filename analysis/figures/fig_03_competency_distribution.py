#!/usr/bin/env python3
"""F3. Competency distribution for baseline arms and the target budget.

Caption: Share of questions assigned to each competency. The target budget is
the reference mix from configs/metrics.yaml.

Interpretive sentence: The distribution shows whether one arm concentrates
questions in a single competency.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DIMENSIONS = ("technical", "behavioural", "situational", "cultural_motivational", "role_specific")


def load_distribution(run_dirs: list[Path]) -> dict[str, dict[str, float]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for run_dir in run_dirs:
        path = Path(run_dir) / "analysis" / "classifier_labels.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            label = row.get("competency")
            if label in DIMENSIONS:
                counts[str(row.get("arm"))][label] += 1
    distribution = {}
    for arm, counter in counts.items():
        total = sum(counter.values()) or 1
        distribution[arm] = {dimension: counter[dimension] / total for dimension in DIMENSIONS}
    return distribution


def target_budget(root: Path) -> dict[str, float]:
    config = yaml.safe_load((root / "configs" / "metrics.yaml").read_text(encoding="utf-8"))
    budget = {key: float(value) for key, value in dict(config.get("target_budget") or {}).items()}
    total = sum(budget.values()) or 1.0
    return {dimension: budget.get(dimension, 0.0) / total for dimension in DIMENSIONS}


def main() -> int:
    parser = argparse.ArgumentParser(description="F3 competency distribution.")
    parser.add_argument("--run-id", nargs="+", required=True)
    parser.add_argument("--out", default=str(ROOT / "analysis" / "outputs" / "fig_03_competency_distribution.png"))
    args = parser.parse_args()
    import matplotlib.pyplot as plt

    from analysis.style import VARIANT_COLOURS, apply_style

    run_dirs = [ROOT / "experiments" / run_id for run_id in args.run_id]
    distribution = load_distribution(run_dirs)
    distribution["budget"] = target_budget(ROOT)
    apply_style()
    arms = list(distribution)
    width = 0.8 / max(1, len(arms))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, arm in enumerate(arms):
        positions = [index + offset * width for index in range(len(DIMENSIONS))]
        ax.bar(positions, [distribution[arm][dimension] for dimension in DIMENSIONS], width=width, label=arm, color=VARIANT_COLOURS.get(arm))
    ax.set_xticks([index + width * (len(arms) - 1) / 2 for index in range(len(DIMENSIONS))])
    ax.set_xticklabels(DIMENSIONS, rotation=20)
    ax.set_ylabel("Share of questions")
    ax.legend()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

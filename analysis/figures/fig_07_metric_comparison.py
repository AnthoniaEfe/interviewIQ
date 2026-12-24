#!/usr/bin/env python3
"""F7. Metric comparison with bootstrap confidence intervals.

Caption: Mean metric values for each arm, with 95% bootstrap confidence
intervals that resample CV–JD pairs.

Interpretive sentence: Overlapping intervals are consistent with similar
mean scores; these intervals are descriptive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS = (
    "relevance_auto_jd",
    "relevance_auto_cv",
    "judge_relevance",
    "coverage_fraction",
    "redundancy_tau_0.8",
    "mean_pairwise_similarity",
)


def load_metric_comparison(summary_path: Path) -> list[dict]:
    payload = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    return [
        row
        for row in payload.get("metrics") or []
        if row.get("scope") == "overall" and row.get("comparison") in {"baseline_naive", "baseline_instructed", "treatment"}
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="F7 metric comparison with CIs.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", default=str(ROOT / "analysis" / "outputs" / "fig_07_metric_comparison.png"))
    args = parser.parse_args()
    import matplotlib.pyplot as plt

    from analysis.style import VARIANT_COLOURS, apply_style

    rows = load_metric_comparison(ROOT / "experiments" / args.run_id / "analysis" / "summary.json")
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    arms = sorted({row["comparison"] for row in rows})
    width = 0.8 / max(1, len(arms))
    for offset, arm in enumerate(arms):
        xs, ys, lows, highs = [], [], [], []
        for index, metric in enumerate(METRICS):
            match = next((row for row in rows if row["comparison"] == arm and row["metric"] == metric), None)
            if match is None or match.get("mean") is None:
                continue
            xs.append(index + offset * width)
            ys.append(float(match["mean"]))
            lows.append(float(match["mean"]) - float(match["ci_low"]))
            highs.append(float(match["ci_high"]) - float(match["mean"]))
        ax.bar(xs, ys, width=width, yerr=[lows, highs], label=arm, color=VARIANT_COLOURS.get(arm), capsize=3)
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels(METRICS, rotation=20)
    ax.set_ylabel("Mean score")
    ax.legend()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

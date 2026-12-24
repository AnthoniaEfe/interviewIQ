#!/usr/bin/env python3
"""T4. Main results table.

Caption: Mean and standard deviation of each metric for each arm, with
bootstrap 95% confidence intervals. Hypothesis tests are reserved for Phase 3.

Interpretive sentence: The table reports descriptive baseline summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ("metric", "comparison", "n_pairs", "mean", "sd", "ci_low", "ci_high")


def load_main_results(summary_path: Path) -> list[dict]:
    payload = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    return [row for row in payload.get("metrics") or [] if row.get("scope") == "overall"]


def main() -> int:
    parser = argparse.ArgumentParser(description="T4 main results.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", default=str(ROOT / "analysis" / "outputs" / "tbl_04_main_results.csv"))
    args = parser.parse_args()
    rows = load_main_results(ROOT / "experiments" / args.run_id / "analysis" / "summary.json")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in COLUMNS})
    latex = ["\\begin{tabular}{llrrrr}", "metric & comparison & n & mean & sd & 95\\% CI \\\\", "\\hline"]
    for row in rows:
        latex.append(
            f"{row['metric']} & {row['comparison']} & {row.get('n_pairs')} & {row.get('mean')} & {row.get('sd')} & "
            f"[{row.get('ci_low')}, {row.get('ci_high')}] \\\\"
        )
    latex.append("\\end{tabular}")
    out.with_suffix(".tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

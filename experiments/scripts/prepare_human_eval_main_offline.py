"""Build the capped main human-eval study and offline HTML rater packs.

Pilot used 5 pairs. Main workload is capped at 15 items per rater.
Holdout-30 has no T′/B1 questions yet, so this pack samples 15 primary-30
pairs that were not in the rubric pilot, labels the study exploratory, and
writes self-contained HTML files that run with file:// (no network).

Writes (one Vercel-ready root per rater):
  experiments/human_eval/inputs/main15_Tprime_vs_B1.json
  experiments/human_eval/data/main/study.json  (gitignored)
  experiments/human_eval/keys/condition_key_main.json  (gitignored)
  experiments/human_eval/manifest_main.json  (hash only; safe to commit)
  experiments/human_eval/offline/main_R{N}/rater_R{N}.html
  experiments/human_eval/offline/main_R{N}/README.md
  experiments/human_eval/offline/main_R{N}/vercel.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.human_eval.study import build_blinded_study  # noqa: E402

FULL = ROOT / "experiments/human_eval/inputs/primary30_Tprime_vs_B1.json"
PILOT_MANIFEST = ROOT / "experiments/human_eval/manifest_pilot.json"
MAIN_INPUTS = ROOT / "experiments/human_eval/inputs/main15_Tprime_vs_B1.json"
TEMPLATE = ROOT / "experiments/human_eval/offline_rater_template.html"
OFFLINE_ROOT = ROOT / "experiments/human_eval/offline"

MAIN_SEED = 20261207
DEFAULT_RATERS = ["R1", "R2", "R3"]
MAX_PER_RATER = 15


def _pilot_pair_ids() -> set[str]:
    if not PILOT_MANIFEST.is_file():
        return set()
    manifest = json.loads(PILOT_MANIFEST.read_text(encoding="utf-8"))
    return set(manifest.get("sample_pair_ids") or [])


def _ordered_items_for_rater(blinded: dict, rater_id: str) -> list[dict]:
    by_id = {item["item_id"]: item for item in blinded["items"]}
    assignment = next(a for a in blinded["assignments"] if a["rater_id"] == rater_id)
    order = list(assignment["item_order"])
    if len(order) > MAX_PER_RATER:
        raise SystemExit(
            f"rater {rater_id} would receive {len(order)} items; cap is {MAX_PER_RATER}"
        )
    return [by_id[item_id] for item_id in order]


def _rater_dir(rater_id: str) -> Path:
    return OFFLINE_ROOT / f"main_{rater_id}"


def _write_offline_pack(rater_id: str, pack: dict, n_items: int, seed: int) -> Path:
    out_dir = _rater_dir(rater_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    template = TEMPLATE.read_text(encoding="utf-8")
    # Embed JSON safely inside a script tag (break out of </script>).
    payload = json.dumps(pack, ensure_ascii=False).replace("<", "\\u003c")
    html = (
        template.replace("__RATER_ID__", rater_id)
        .replace("__N_ITEMS__", str(len(pack["items"])))
        .replace("__STUDY_JSON__", payload)
    )
    out = out_dir / f"rater_{rater_id}.html"
    out.write_text(html, encoding="utf-8")

    vercel = {
        "cleanUrls": False,
        "rewrites": [
            {
                "source": "/",
                "destination": f"/rater_{rater_id}.html",
            }
        ],
    }
    (out_dir / "vercel.json").write_text(
        json.dumps(vercel, indent=2) + "\n", encoding="utf-8"
    )

    readme = f"""# Offline main pack — {rater_id}

**Mode:** main (exploratory primary-{n_items}; holdout-30 T′ not generated yet)  
**Cap:** {MAX_PER_RATER} items  
**Seed:** {seed}  
**Rater:** {rater_id} only

This directory is a **standalone Vercel project root**. Deploy it separately from
`main_R1` / `main_R2` / `main_R3` so each rater gets an independent URL.

## Files

| File | Role |
| --- | --- |
| `rater_{rater_id}.html` | Blinded rating UI (self-contained; works offline too) |
| `vercel.json` | Rewrites `/` → `/rater_{rater_id}.html` |

## Deploy on Vercel (this folder only)

1. Create a **new** Vercel project (do not reuse another rater’s project).
2. Set the project **Root Directory** to `experiments/human_eval/offline/main_{rater_id}`.
3. Framework: Other / static. No build command; output is this directory.
4. Deploy. The site root serves `rater_{rater_id}.html`.

Do not point one Vercel project at more than one `main_R*` folder.

## How to rate

1. Open the deployed URL (or open `rater_{rater_id}.html` via File → Open).
2. Score Set X and Set Y with the rubric. Ratings save in this browser’s localStorage.
3. When all {n_items} items are complete, download CSV and send it to the study owner.

Do not open another rater’s HTML or URL. Do not use AI assistance. Do not guess methods.

## Owner files

- Inputs: `experiments/human_eval/inputs/main15_Tprime_vs_B1.json`
- Manifest: `experiments/human_eval/manifest_main.json`
- Condition key (gitignored): `experiments/human_eval/keys/condition_key_main.json`
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raters", nargs="+", default=DEFAULT_RATERS)
    parser.add_argument("--seed", type=int, default=MAIN_SEED)
    parser.add_argument("--n-items", type=int, default=MAX_PER_RATER)
    args = parser.parse_args()
    if args.n_items > MAX_PER_RATER:
        raise SystemExit(f"--n-items must be ≤ {MAX_PER_RATER} (per-rater cap)")
    if args.n_items < 1:
        raise SystemExit("--n-items must be ≥ 1")

    pairs = json.loads(FULL.read_text(encoding="utf-8"))
    pilot_ids = _pilot_pair_ids()
    eligible = [row for row in pairs if row.get("pair_id") not in pilot_ids]
    if len(eligible) < args.n_items:
        raise SystemExit(
            f"need {args.n_items} non-pilot pairs, found {len(eligible)} "
            f"(pilot excluded {len(pilot_ids)})"
        )

    rng = random.Random(args.seed)
    chosen_idx = sorted(rng.sample(list(range(len(eligible))), args.n_items))
    sample = []
    for index in chosen_idx:
        row = dict(eligible[index])
        row["main_sample_index"] = index
        row["main_seed"] = args.seed
        row["excluded_pilot_pair_ids"] = sorted(pilot_ids)
        sample.append(row)

    MAIN_INPUTS.parent.mkdir(parents=True, exist_ok=True)
    MAIN_INPUTS.write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")

    built = build_blinded_study(sample, args.raters, seed=args.seed)
    if built["manifest"]["n_items"] > MAX_PER_RATER:
        raise SystemExit("built study exceeds per-rater cap")

    out_dir = ROOT / "experiments" / "human_eval" / "data" / "main"
    key_dir = ROOT / "experiments" / "human_eval" / "keys"
    out_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "study.json").write_text(
        json.dumps(built["blinded"], indent=2) + "\n", encoding="utf-8"
    )
    (key_dir / "condition_key_main.json").write_text(
        json.dumps(built["condition_key"], indent=2) + "\n", encoding="utf-8"
    )

    study_id = built["manifest"]["condition_key_sha256"][:16]
    OFFLINE_ROOT.mkdir(parents=True, exist_ok=True)
    written = []
    for rater_id in args.raters:
        items = _ordered_items_for_rater(built["blinded"], rater_id)
        pack = {
            "study_id": study_id,
            "mode": "main",
            "rater_id": rater_id,
            "n_items_cap": MAX_PER_RATER,
            "treatment_label_note": "T means Tprime; not shown to raters",
            "items": items,
        }
        written.append(
            str(
                _write_offline_pack(rater_id, pack, args.n_items, args.seed).relative_to(
                    ROOT
                )
            )
        )

    manifest = {
        **built["manifest"],
        "mode": "main",
        "delivery": "offline_html",
        "treatment": "Tprime",
        "baseline": "B1",
        "label": "exploratory_primary15_offline",
        "n_pairs_sampled": args.n_items,
        "max_items_per_rater": MAX_PER_RATER,
        "sample_seed": args.seed,
        "sample_pair_ids": [row["pair_id"] for row in sample],
        "excluded_pilot_pair_ids": sorted(pilot_ids),
        "raters": list(args.raters),
        "inputs": str(MAIN_INPUTS.relative_to(ROOT)),
        "offline_packs": written,
        "rubric": "docs/human_eval_rubric.md",
        "protocol": "docs/human_eval_protocol.md",
        "addendum": "docs/human_eval_tprime_addendum.md",
        "note": (
            "Exploratory main pack: 15 primary-30 pairs × ≥3 raters, offline HTML only. "
            "Pilot pairs excluded. Confirmatory holdout-30 still requires holdout T′ generation. "
            "Re-running rebuilds blinding and invalidates prior offline ratings."
        ),
    }
    (ROOT / "experiments/human_eval/manifest_main.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

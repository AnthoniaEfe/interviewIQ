# Human evaluation launch status (T′ vs B1)

**Date:** 2026-12-11  
**Treatment arm:** T′ (forward treatment). Baseline: B1.  
**Stage:** Rubric pilot **complete enough** (≥5 raters × 5 pairs). Exploratory **main** pack **regenerated and on disk** as **offline HTML** (R1–R3), capped at **15 items per rater**. Do not invent scores. Do not re-run the builder after distribution (rebuilds blinding).

## Ready artifacts

| Artifact | Path |
| --- | --- |
| Full primary-30 inputs | `experiments/human_eval/inputs/primary30_Tprime_vs_B1.json` |
| Pilot 5-pair sample | `experiments/human_eval/inputs/pilot5_Tprime_vs_B1.json` (seed `20261126`) |
| Main 15-pair sample | `experiments/human_eval/inputs/main15_Tprime_vs_B1.json` (seed `20261207`; pilot pairs excluded) |
| Blinded main study | `experiments/human_eval/data/main/study.json` (gitignored) |
| Main condition key | `experiments/human_eval/keys/condition_key_main.json` (gitignored) |
| Main manifest (hash only) | `experiments/human_eval/manifest_main.json` |
| Offline main packs | `experiments/human_eval/offline/main_R{1,2,3}/` — each folder is its own Vercel root (`rater_R*.html` + `vercel.json`) |
| Offline template | `experiments/human_eval/offline_rater_template.html` |
| Online rater UI (pilot/API) | `experiments/human_eval/rater_app.html` |
| Rubric (still draft until freeze from pilot export) | `docs/human_eval_rubric.md` |
| Protocol | `docs/human_eval_protocol.md` |
| T′ addendum | `docs/human_eval_tprime_addendum.md` |

## Pilot (closed for recruitment)

| Slot | Status |
| --- | --- |
| R1–R5 | **5/5 complete** (exports under `experiments/human_eval/inputs/`) |
| R6 | Optional / unfinished — **not required** (five complete raters suffice for the rubric pilot) |

Pilot pairs: `rjf_03202_f43978101918`, `rjf_04668_066625dfe7d9`, `rjf_04729_4b4032772de3`, `rjf_05281_56dd66bfd7af`, `rjf_05855_1d0e27a3eacb`.

## Exploratory main (offline, 15-item cap)

Holdout-30 still has **no** T′/B1 question generations, so confirmatory holdout main is blocked. This pack is the labelled **exploratory** primary contrast:

- **15 pairs** sampled from primary-30 with seed `20261207`, **excluding** the five pilot pairs.
- **R1–R3** each get the same 15 blinded items (different item order). Cap enforced in the builder (`max_items_per_rater = 15`).
- Delivery is **per-rater HTML** under `offline/main_R{N}/` — open the file offline, or deploy each folder as a **separate** Vercel project (root rewrite → `rater_R{N}.html`). Ratings stay in `localStorage`; raters download CSV/JSON when finished.

Rebuild / regenerate packs:

```bash
PYTHONPATH=backend python experiments/scripts/prepare_human_eval_main_offline.py
# optional: --raters R1 R2 R3 R4 --n-items 15
```

### How to distribute

1. Deploy **three** Vercel projects, each with Root Directory
   `experiments/human_eval/offline/main_R1` / `main_R2` / `main_R3` (or zip/send
   only that rater’s folder for offline File → Open).
2. Send `docs/human_eval_rubric.md` + `experiments/human_eval/kit/RATER_BRIEFING.md`.
3. Instruct: open **only** their URL (or HTML). No API URL, no token required.
4. Collect returned `human_eval_main_R*_results.csv` files.

### Analysis (after all three return ≥90% complete)

```bash
PYTHONPATH=backend python experiments/human_eval/analyze.py \
  --ratings experiments/human_eval/exports/ratings_main.json \
  --condition-key experiments/human_eval/keys/condition_key_main.json \
  --mode main \
  --n-items 15
```

Merge the three CSVs into one ratings JSON (list of row objects, or `{ "ratings": [...] }`) before analysis. Do not commit the condition key.

## What you do next (humans required)

1. Freeze rubric wording at most once from the completed pilot (`docs/human_eval_rubric.md` → status frozen). Record median `elapsed_ms`.
2. Send offline packs to **R1–R3** for the 15-item exploratory main.
3. Confirmatory **holdout-30** main remains gated on holdout T′/B1 generation under the spend gate.

## Integrity

- Pilot ratings are excluded from main analysis by protocol.
- Offline packs must not embed the condition key (builder checks blinded payloads only).
- Do not commit `experiments/human_eval/keys/` or `experiments/human_eval/data/`.
- Do not run the Luna judge on holdout until `docs/judge_validation_prereg.md` says `approval: approved`.

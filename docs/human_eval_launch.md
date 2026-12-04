# Human evaluation launch status (T′ vs B1)

**Date:** 2026-12-04  
**Treatment arm:** T′ (forward treatment). Baseline: B1.  
**Stage:** Rubric pilot **live** — **5 pairs × 6 raters** (same pilot set). R1, R2, R4 complete; R3, R5, R6 open. Do not invent scores.

## Ready artifacts

| Artifact | Path |
| --- | --- |
| Full primary-30 inputs | `experiments/human_eval/inputs/primary30_Tprime_vs_B1.json` |
| Pilot 5-pair sample | `experiments/human_eval/inputs/pilot5_Tprime_vs_B1.json` (seed `20261126`) |
| Blinded pilot study | `experiments/human_eval/data/pilot/study.json` (gitignored) |
| Condition key | `experiments/human_eval/keys/condition_key_pilot.json` (gitignored) |
| Manifest (hash only) | `experiments/human_eval/manifest_pilot.json` |
| Rater UI (local HTML) | `experiments/human_eval/rater_app.html` |
| Rubric (still draft) | `docs/human_eval_rubric.md` |
| Protocol | `docs/human_eval_protocol.md` |
| T′ addendum | `docs/human_eval_tprime_addendum.md` |

Pilot pairs: `rjf_03202_f43978101918`, `rjf_04668_066625dfe7d9`, `rjf_04729_4b4032772de3`, `rjf_05281_56dd66bfd7af`, `rjf_05855_1d0e27a3eacb`.

## Design

| Slot | Role | Status (2026-12-04) |
| --- | --- | --- |
| R1–R3 | Original pilot raters; same 5 blinded items | R1 & R2 **5/5 complete**; R3 open. Ratings kept (re-imported from CSV after pod restart). |
| R4–R6 | Added later; same 5 items, new item orders | R4 **5/5 complete** (re-imported); R5 & R6 **0/5**. |

Condition key / item payloads were **not** rebuilt (so R1–R2 scores still match `item-001`…`item-005`).

## Pre-launch smoke (done locally)

1. API health 200 with `HUMAN_EVAL_DATA_DIR` + `HUMAN_EVAL_ADMIN_TOKEN` set.
2. Pilot study loaded; tokens for R1–R6 (plaintext only under gitignored `experiments/human_eval/keys/`).
3. Session payload has Set X / Set Y only (no condition fields).
4. Demo mode accepts a smoke rating; demo export refused (422).

## Live access (2026-12-04)

FastAPI is bound on `0.0.0.0:8000` with `HUMAN_EVAL_DATA_DIR` + `HUMAN_EVAL_ADMIN_TOKEN`.

Public UI for independent raters (Cloudflare quick tunnel; keep uvicorn + tunnel processes alive):

- **URL:** `https://drums-democratic-guitar-indicators.trycloudflare.com/rater`
- Mode: `pilot`. API base: leave blank. Token: personal rater token (not an OpenAI key).
- Tokens: gitignored `experiments/human_eval/keys/rater_access_pilot.md` (re-issued 2026-12-04 after pod restart).

Fallback on the GPU host / SSH remote:

```bash
# on your LOCAL machine (keep this session open)
ssh -L 8000:127.0.0.1:8000 <user>@<gpu-host>
```

Then open **http://127.0.0.1:8000/rater**.

## What you do next (humans required)

1. Recruit **6** raters for the pilot (kit: `experiments/human_eval/kit/`). Separate from gold-set annotators; ≥1 with HR/interviewing experience if possible.
2. Send each rater: the live UI URL above, mode `pilot`, **their** personal token from `keys/rater_access_pilot.md`, and `docs/human_eval_rubric.md`.
3. After all six finish the 5 pairs, export:

```bash
curl -sS "$API/api/v1/human-eval/admin/export?mode=pilot" \
  -H "X-Human-Eval-Admin: $HUMAN_EVAL_ADMIN_TOKEN" \
  -o experiments/human_eval/exports/ratings_pilot.json
```

4. Freeze rubric wording at most once from that pilot (`docs/human_eval_rubric.md` → status frozen). Record median `elapsed_ms`.
5. Any later exploratory pass over primary-30 must keep **≤5 pairs per rater** (do not give one rater all 30); label it exploratory in the report.
6. Confirmatory **main** study remains holdout-30 × {T′, B1} and still needs holdout T′ generation under the spend gate.

## Integrity

- Pilot ratings are excluded from main analysis by protocol.
- Do not commit `experiments/human_eval/keys/` or raw tokens.
- Do not run the Luna judge on holdout until `docs/judge_validation_prereg.md` says `approval: approved`.

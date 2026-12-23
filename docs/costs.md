# API cost ledger

Paid calls began on 2026-12-23. Dry-run rows are estimates and do not change cumulative spend. Failed live rows keep the logged cost.

| date | run_id | phase | stage | arm | calls | in tok | out tok | USD | cumulative USD | phase budget | remaining |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-22 | 20261222-p0-validation-dry | p0 | validation_questions | draft | 17 (estimate) | 12526 (estimate) | 17408 upper bound | 0.010 estimate / 0 actual | 0 | TBD | TBD |
| 2026-12-22 | 20261222-231253-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 14791 (estimate) | 30720 upper bound | 0.017 estimate / 0 actual | 0 | TBD | TBD |
| 2026-12-23 | 20261223-000840-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 14791 (estimate) | 51200 upper bound | 0.027 estimate / 0 actual | 0 | TBD | TBD |
| 2026-12-23 | 20261223-001344-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 14791 (estimate) | 51200 upper bound | 0.027 estimate / 0 actual | 0 | 5 | 5 |
| 2026-12-23 | 20261223-001351-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 14791 (estimate) | 51200 upper bound | 0.027 estimate / 0 actual | 0 | 5 | 5 |
| 2026-12-23 | 20261223-001351-p0-pilot-live | p0 | pilot | draft-baseline | 1 | 447 | 0 | 0.00 | 0.00 | 5 | 5.00 |
| 2026-12-23 | 20261223-001516-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 14791 (estimate) | 51200 upper bound | 0.027 estimate / 0 actual | 0.00 | 5 | 5.00 |
| 2026-12-23 | 20261223-001528-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 14791 (estimate) | 51200 upper bound | 0.027 estimate / 0 actual | 0.00 | 5 | 5.00 |
| 2026-12-23 | 20261223-001528-p0-pilot-live | p0 | pilot | draft-baseline | 2 | 1189 | 170 | 0.0001332 | 0.0001332 | 5 | 4.9998668 |
| 2026-12-23 | 20261223-002314-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 14791 (estimate) | 51200 upper bound | 0.027 estimate / 0 actual | 0.0001332 | 5 | 4.9998668 |
| 2026-12-23 | 20261223-002314-p0-pilot-live | p0 | pilot | draft-baseline | 30 | 29128 | 7101 | 0.0074161 | 0.0075493 | 5 | 4.9924507 |
| 2026-12-23 | 20261223-002852-p0-pilot-cache | p0 | pilot | draft-baseline | 20 | 20456 | 4075 | 0.00 | 0.0075493 | 5 | 4.9924507 |
| 2026-12-23 | 20261223-003449-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 14791 (estimate) | 61440 upper bound | 0.03258585 estimate / 0 actual | 0.0075493 | 5 | 4.9924507 |
| 2026-12-23 | 20261223-191928-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 14791 (estimate) | 61440 upper bound | 0.03258585 estimate / 0 actual | 0.0075493 | 5 | 4.9924507 |
| 2026-12-23 | 20261223-232103-p0-validation-questions | p0 | validation_questions | draft | 7 | 4676 | 1288 | 0.0011116 | 0.0086609 | 5 | 4.9913391 |
| 2026-12-23 | 20261223-232206-p0-classify-questions | p0 | classify_questions | classifier | 10 | 9092 | 2872 | 0.0027998 | 0.0114607 | 5 | 4.9885393 |
| 2026-12-23 | 20261223-232515-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 13937 (estimate) | 61440 upper bound | 0.03249025 estimate / 0 actual | 0.0114607 | 5 | 4.9885393 |
| 2026-12-23 | 20261223-232900-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 13937 (estimate) | 61440 upper bound | 0.03249025 estimate / 0 actual | 0.0114607 | 5 | 4.9885393 |

Notes:
- `20261223-001351-p0-pilot-live` logged one failed Luna call (`max_tokens` rejected) at $0.00. Cache re-run did not start.
- `20261223-001528-p0-pilot-live` logged one successful Luna generation call ($0.0001332) and one failed GLM classifier call ($0.00; Z.AI error 1113).
- `20261223-002314-p0-pilot-live` completed 10 pairs. It logged 30 calls because every GLM classification needed one schema retry. One generation call was a cache hit from the earlier partial run. Logged cost $0.0074161. Generation $0.0014861; classifier $0.00593.
- `20261223-002852-p0-pilot-cache` re-ran the same 10 pairs. All 20 calls were cache hits, outputs were identical, and cost was $0.00.
- `20261223-003449-p0-pilot-dry` is the refreshed upper bound after `classifier.max_tokens` was raised to 2048. No live call was made for that dry-run.
- `20261223-191928-p0-pilot-dry` repeated that dry-run during the Phase 1.0 readiness check. No live call was made.
- `20261223-232103-p0-validation-questions` generated 42 additional dev questions. Logged cost $0.0011116.
- `20261223-232206-p0-classify-questions` classified the 60 human-labelled questions with `classify_competency_v2`. All 10 classifier calls finished with `finish_reason=stop` on the first attempt. Logged cost $0.0027998.
- Cumulative project cost is $0.0114607. Phase 0 remaining budget is $4.9885393 of $5.
- Cost per completed pilot question set, counting the earlier cached generation, is $0.0075493 / 10 = $0.00075493. This is a Phase 0 draft-pilot figure, not the Phase 1 baseline cost.

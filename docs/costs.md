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
| 2026-12-23 | 20261223-235911-p0-classify-questions | p0 | classify_questions | classifier | 7 | 6512 | 2045 | 0.0019993 | 0.01346 | 5 | 4.98654 |
| 2026-12-24 | 20261224-000025-p0-pilot-dry | p0 | pilot | draft-baseline | 20 (estimate) | 13937 (estimate) | 61440 upper bound | 0.03249025 estimate / 0 actual | 0.01346 | 5 | 4.98654 |
| 2026-12-24 | 20261224-000920-p1-pilot-dry | p1 | calibrate_pilot | both | 130 (estimate) | 126968 (estimate) | 348160 upper bound | 0.19188770 estimate / 0 actual | 0.01346 | 10 | 10.0000000 |
| 2026-12-24 | 20261224-000920-p1-baseline-dry | p1 | baseline | both | 20 (estimate) | 13390 (estimate) | 81920 upper bound | 0.04229900 estimate / 0 actual | 0.01346 | 10 | 10.0000000 |
| 2026-12-24 | 20261224-001750-p1-naive-main-dry | p1 | baseline | baseline_naive | 200 (estimate) | 113837 (estimate) | 819200 upper bound | 0.42098370 estimate / 0 actual | 0.0134600 | 10 | 10.0000000 |
| 2026-12-24 | 20261224-001751-p1-instructed-main-dry | p1 | baseline | baseline_instructed | 200 (estimate) | 125437 (estimate) | 819200 upper bound | 0.42214370 estimate / 0 actual | 0.0134600 | 10 | 10.0000000 |
| 2026-12-24 | 20261224-001929-p1-pilot-dry | p1 | calibrate_pilot | both | 130 (estimate) | 126968 (estimate) | 348160 upper bound | 0.19188770 estimate / 0 actual | 0.0134600 | 10 | 10.0000000 |
| 2026-12-24 | 20261224-001932-p1-pilot-compare-none-live | p1 | baseline | both | 10 | 5966 | 2891 | 0.00204210 | 0.0155021 | 10 | 9.9979579 |
| 2026-12-24 | 20261224-001945-p1-pilot-compare-low-live | p1 | baseline | both | 10 | 5680 | 0 | 0.00000000 | 0.0155021 | 10 | 9.9979579 |
| 2026-12-24 | 20261224-002110-p1-pilot-t1-dry | p1 | calibrate_pilot | both | 130 (estimate) | 126968 (estimate) | 348160 upper bound | 0.19188770 estimate / 0 actual | 0.0155021 | 10 | 9.9979579 |
| 2026-12-24 | 20261224-002113-p1-pilot-t1-compare-none-live | p1 | baseline | both | 10 | 5966 | 2952 | 0.00207260 | 0.0175747 | 10 | 9.9958853 |
| 2026-12-24 | 20261224-002127-p1-pilot-t1-compare-low-live | p1 | baseline | both | 10 | 5966 | 3552 | 0.00237260 | 0.0199473 | 10 | 9.9935127 |
| 2026-12-24 | 20261224-002140-p1-pilot-t1-confirm-none-live | p1 | baseline | both | 20 | 13936 | 5927 | 0.00228450 | 0.0222318 | 10 | 9.9912282 |
| 2026-12-24 | 20261224-002152-p1-pilot-t1-eval-live | p1 | calibrate_eval | both | 142 | 149297 | 47841 | 0.02962300 | 0.0518548 | 10 | 9.9616052 |
| 2026-12-24 | 20261224-003637-p1-naive-r2-dry | p1 | baseline | baseline_naive | 20 (estimate) | 10498 (estimate) | 11180 upper bound | 0.00663980 estimate / 0 actual | 0.0518548 | 10 | 9.9616052 |
| 2026-12-24 | 20261224-003638-p1-naive-r3-dry | p1 | baseline | baseline_naive | 20 (estimate) | 10498 (estimate) | 11180 upper bound | 0.00663980 estimate / 0 actual | 0.0518548 | 10 | 9.9616052 |
| 2026-12-24 | 20261224-003638-p1-instructed-r2-dry | p1 | baseline | baseline_instructed | 20 (estimate) | 11658 (estimate) | 11180 upper bound | 0.00675580 estimate / 0 actual | 0.0518548 | 10 | 9.9616052 |
| 2026-12-24 | 20261224-003639-p1-instructed-r3-dry | p1 | baseline | baseline_instructed | 20 (estimate) | 11658 (estimate) | 11180 upper bound | 0.00675580 estimate / 0 actual | 0.0518548 | 10 | 9.9616052 |
| 2026-12-24 | 20261224-005038-p1-naive-r2-live | p1 | baseline | baseline_naive | 20 | 11077 | 5083 | 0.00364920 | 0.0555040 | 10 | 9.9579560 |
| 2026-12-24 | 20261224-005102-p1-naive-r3-live | p1 | baseline | baseline_naive | 20 | 11077 | 5165 | 0.00369020 | 0.0591942 | 10 | 9.9542658 |
| 2026-12-24 | 20261224-005125-p1-instructed-r2-live | p1 | baseline | baseline_instructed | 20 | 12237 | 6288 | 0.00436770 | 0.0635619 | 10 | 9.9498981 |
| 2026-12-24 | 20261224-005148-p1-instructed-r3-live | p1 | baseline | baseline_instructed | 20 | 12237 | 6302 | 0.00428209 | 0.0678440 | 10 | 9.9456160 |
| 2026-12-24 | 20261224-p1-score-classifier-dry | p1 | classifier | classifier | 100 (estimate) | 93277 (estimate) | 81000 upper bound | 0.05449155 estimate / 0 actual | 0.0678440 | 10 | 9.9456160 |
| 2026-12-24 | 20261224-p1-score-classifier-live | p1 | classifier | classifier | 100 | 94456 | 26257 | 0.02729690 | 0.0951409 | 10 | 9.9183191 |
| 2026-12-24 | 20261224-011541-p1-naive-main-r1-dry | p1 | baseline | baseline_naive | 200 (estimate) | 113837 (estimate) | 111800 upper bound | 0.06728370 estimate / 0 actual | 0.0951409 | 10 | 9.9183191 |
| 2026-12-24 | 20261224-011542-p1-instructed-main-r1-dry | p1 | baseline | baseline_instructed | 200 (estimate) | 125437 (estimate) | 111800 upper bound | 0.06844370 estimate / 0 actual | 0.0951409 | 10 | 9.9183191 |
| 2026-12-24 | 20261224-011546-p1-naive-main-live | p1 | baseline | baseline_naive | 200 | 119413 | 51577 | 0.03772980 | 0.1328707 | 10 | 9.8805893 |
| 2026-12-24 | 20261224-011827-p1-instructed-main-live | p1 | baseline | baseline_instructed | 200 | 131013 | 64563 | 0.04529019 | 0.1781609 | 10 | 9.8352991 |
| 2026-12-24 | 20261224-p1-judge-r1-dry | p1 | judge | judge | 400 (estimate) | 475206 (estimate) | 312800 upper bound | 0.22768090 estimate / 0 actual | 0.1781609 | 10 | 9.8352991 |
| 2026-12-24 | 20261224-p1-judge-stability-r2-dry | p1 | judge | judge | 40 (estimate) | 45537 (estimate) | 31280 upper bound | 0.02247055 estimate / 0 actual | 0.1781609 | 10 | 9.8352991 |
| 2026-12-24 | 20261224-p1-judge-r1-live | p1 | judge | judge | 402 | 482079 | 93546 | 0.11903877 | 0.2971996 | 10 | 9.7162604 |
| 2026-12-24 | 20261224-p1-judge-stability-r2-live | p1 | judge | judge | 40 | 45988 | 9435 | 0.01159266 | 0.3087923 | 10 | 9.7046677 |
| 2026-12-24 | 20261224-p1-score-main-classifier-dry | p1 | classifier | classifier | 600 (estimate) | 516530 (estimate) | 486000 upper bound | 0.32047950 estimate / 0 actual | 0.3087923 | 10 | 9.7046677 |
| 2026-12-24 | 20261224-p1-score-main-classifier-live | p1 | classifier | classifier | 1200 | 1045014 | 264989 | 0.14482923 | 0.4536215 | 10 | 9.5598385 |
| 2026-12-24 | 20261224-104821-p2-profile-dry | p2 | profile | treatment | 600 (estimate) | 633928 (estimate) | TBD (`extraction.max_tokens` unset) | input-only $0.0633928 / 0 actual | 0.4536215 | 10 | 10 |
| 2026-12-24 | 20261224-114619-p2-gapdev | p2 | gapdev | llm+hybrid | 40 LLM + 240 hybrid worst-case (estimate) | 77674 LLM / 466044 hybrid (estimate) | TBD (`extraction.max_tokens` unset) | input-only $0.0077674 + $0.0466044 / 0 actual | 0.4536215 | 10 | 10 |
| 2026-12-24 | 20261224-114619-p2-jobfit-dev | p2 | jobfit-dev | llm+hybrid | 500 LLM + 500 hybrid worst-case (estimate) | 2172002 each (estimate) | TBD (`extraction.max_tokens` unset) | input-only $0.2172002 + $0.2172002 / 0 actual | 0.4536215 | 10 | 10 |
| 2026-12-24 | 20261224-121017-p2-profile-dry | p2 | profile | treatment | 10 (estimate) | 8885 (estimate) | 81920 upper bound | 0.04184850 estimate / 0 actual | 0.4536215 | 10 | 10 |
| 2026-12-24 | 20261224-121039-p2-profile-live | p2 | profile | treatment | 10 | 11275 | 9875 | 0.00606500 | 0.4596865 | 10 | 9.99393500 |
| 2026-12-24 | 20261224-121412-p2-profile-live | p2 | profile | treatment | 306 | 221636 | 164231 | 0.10295376 | 0.56264026 | 10 | 9.89098124 |
| 2026-12-24 | 20261224-123434-p2-profile-live | p2 | profile | treatment | 195 | 421450 | 356338 | 0.21448173 | 0.77712199 | 10 | 9.67649951 |
| 2026-12-24 | 20261224-131735-p2-profile-live | p2 | profile | treatment | 113 | 229009 | 198046 | 0.12017403 | 0.89729602 | 10 | 9.55632548 |
| 2026-12-26 | 20261226-090709-p2-gapdev | p2 | gapdev | llm+hybrid | 40 LLM + 240 hybrid worst-case (estimate) | 71848 LLM / 431088 hybrid (estimate) | 327680 LLM / 1966080 hybrid upper bound | $0.1710248 + $1.0261488 estimate / 0 actual | 0.89729602 | 10 | 9.55632548 |
| 2026-12-26 | 20261226-090709-p2-jobfit-dev | p2 | jobfit-dev | llm+hybrid | 500 LLM + 500 hybrid worst-case (estimate) | 2172002 each (estimate) | 4096000 each upper bound | $2.2652002 + $2.2652002 estimate / 0 actual | 0.89729602 | 10 | 9.55632548 |
| 2026-12-26 | 20261226-100612-p2-pool-nogap-dry | p2 | pool | nogap | 100 first-pass / 300 upper bound (estimate) | 275385 (estimate) | 111800 first-pass upper bound | $0.0834385 first pass / $0.2503155 upper bound / 0 actual | 0.89729602 | 10 | 9.55632548 |
| 2026-12-26 | 20261226-154417-p2-pilot-dry | p2 | treatment | treatment_full+instructed_plus_filter | 30 (estimate) | 75484 (estimate) | 22360 upper bound | 0.05968840 estimate / 0 actual | 0.89729602 | 10 | 9.55632548 |

Notes:
- `20261223-001351-p0-pilot-live` logged one failed Luna call (`max_tokens` rejected) at $0.00. Cache re-run did not start.
- `20261223-001528-p0-pilot-live` logged one successful Luna generation call ($0.0001332) and one failed GLM classifier call ($0.00; Z.AI error 1113).
- `20261223-002314-p0-pilot-live` completed 10 pairs. It logged 30 calls because every GLM classification needed one schema retry. One generation call was a cache hit from the earlier partial run. Logged cost $0.0074161. Generation $0.0014861; classifier $0.00593.
- `20261223-002852-p0-pilot-cache` re-ran the same 10 pairs. All 20 calls were cache hits, outputs were identical, and cost was $0.00.
- `20261223-003449-p0-pilot-dry` is the refreshed upper bound after `classifier.max_tokens` was raised to 2048. No live call was made for that dry-run.
- `20261223-191928-p0-pilot-dry` repeated that dry-run during the Phase 1.0 readiness check. No live call was made.
- `20261223-232103-p0-validation-questions` generated 42 additional dev questions. Logged cost $0.0011116.
- `20261223-232206-p0-classify-questions` classified the 60 human-labelled questions with `classify_competency_v2`. All 10 classifier calls finished with `finish_reason=stop` on the first attempt. Logged cost $0.0027998.
- `20261223-235911-p0-classify-questions` classified the remaining 42 human-labelled questions with `classify_competency_v2`. All 7 classifier calls finished with `finish_reason=stop` on the first attempt. Logged cost $0.0019993. Dry-run upper bound was $0.0081274.
- `20261224-001932-p1-pilot-compare-none-live` completed 10 generation calls at `reasoning_effort=none`. Logged cost $0.0020421.
- `20261224-001945-p1-pilot-compare-low-live` failed because gpt-6-luna rejected `temperature=0.7` when `reasoning_effort=low`. Logged cost $0.00.
- The live Phase 1.2 pilot at `temperature=1.0` is `20261224-002113-p1-pilot-t1-compare-none-live`, `20261224-002127-p1-pilot-t1-compare-low-live`, `20261224-002140-p1-pilot-t1-confirm-none-live`, and `20261224-002152-p1-pilot-t1-eval-live`.
- `20261224-003637-p1-naive-r2-dry`, `20261224-003638-p1-naive-r3-dry`, `20261224-003638-p1-instructed-r2-dry`, and `20261224-003639-p1-instructed-r3-dry` estimate Phase 1.4 repeats 2 and 3 on the 20 pairs in `data/splits/repeat20.json`. Combined estimate: 80 calls, 44,312 input tokens, 44,720 upper-bound output tokens, upper-bound $0.026791. Expected cost from the Phase 1.2 pilot is $0.017428. Actual cost $0. Live repeats were not started.
- The live Phase 1.4 repeats 2 and 3 are `20261224-005038-p1-naive-r2-live`, `20261224-005102-p1-naive-r3-live`, `20261224-005125-p1-instructed-r2-live`, and `20261224-005148-p1-instructed-r3-live`. All 80 sets succeeded. Combined logged cost $0.0159892.
- `20261224-p1-score-classifier-dry` estimated 100 batched classifier calls for the 80 live Phase 1.4 repeat sets. Upper-bound $0.054492. Actual cost $0. Live classifier scoring was not started.
- `20261224-p1-score-classifier-live` classified the 80 live Phase 1.4 repeat sets in 100 batched calls. All calls finished with `finish_reason=stop`. Logged cost $0.0272969.
- The live Phase 1.3 main test runs are `20261224-011546-p1-naive-main-live` ($0.0377298) and `20261224-011827-p1-instructed-main-live` ($0.0452902). All 400 sets succeeded. Combined logged cost $0.0830200.
- `20261224-p1-judge-r1-dry` estimated 400 judge calls for the two main test runs. Upper-bound $0.227681. `20261224-p1-judge-stability-r2-dry` estimated 40 stability calls. Upper-bound $0.022471. Actual cost $0. Live judging was not started.
- `20261224-p1-judge-r1-live` judged 400 main test sets. One set was retried after the judge omitted a question. Logged cost $0.1190388. `20261224-p1-judge-stability-r2-live` re-judged 40 sets. Logged cost $0.0115927.
- `20261224-p1-score-main-classifier-dry` estimated 600 batched classifier calls for the 400 main test sets. Upper-bound $0.3204795. Actual cost $0.
- `20261224-p1-score-main-classifier-live` classified the 400 main test sets. One batch omitted a question id and was retried after cache invalidation. The live log contains 600 paid calls and 599 later cache hits. Logged cost $0.14482923.
- Cumulative project cost is $0.4536215. Phase 0 remaining budget is $4.98654 of $5. Phase 1 spend is $0.4401615 of $10.
- Phase 1.9 freeze check on 2026-12-24 made no API calls. Phase 1 total remains $0.4401615 against the $10 Phase 1 budget, leaving $9.5598385.
- Phase 1.5 gate close on 2026-12-24 made no API calls. Phase 1 total remains $0.4401615. Cumulative project cost remains $0.4536215.
- `20261224-104821-p2-profile-dry` counted 600 profile calls for 300 CVs and 300 JDs. Input tokens 633,928. Input-only cost $0.0633928. Output upper bound was TBD at that time because `extraction.max_tokens` was unset. Actual cost $0. Live profiling was not started in that step.
- `20261224-114619-p2-gapdev` and `20261224-114619-p2-jobfit-dev` counted Phase 2.3 gap-LLM tokens on 40 dev-gold pairs (1,252 requirements) and 500 JobFit validation pairs. LLM-only input-only estimate is $0.0077674 + $0.2172002 = $0.2249676 for 540 calls. Hybrid worst-case adds $0.0466044 on gold (6 grid bands × 40 pairs, full requirement list) and $0.2172002 on JobFit validation. Combined input-only worst case $0.4887722. Output tokens and full USD were TBD at that time because `extraction.max_tokens` was unset. Actual cost $0. Live gap evaluation was not started.
- `20261224-121017-p2-profile-dry` estimated a 5 CV + 5 JD live pilot at cap 8192: 10 calls, 8,885 input tokens, 81,920 upper-bound output tokens, upper-bound $0.0418485. Actual cost $0.
- `20261224-121039-p2-profile-live` completed that 10-document pilot. All 10 calls finished with `finish_reason=stop`. Logged cost $0.006065. Observed p95 output 1,609 tokens.
- `20261224-121412-p2-profile-live` started the full live extraction at cap 2414. It wrote 300 CV profiles and 10 JD profiles, then two JDs hit `finish_reason=length`. The process stopped before a `cost_summary.json` was written. Logged calls: 306; cost $0.10295376.
- `20261224-123434-p2-profile-live` resumed at cap 4096 and wrote 177 further JD profiles. Six JDs still hit `finish_reason=length`. The process stopped before a `cost_summary.json` was written. Logged calls: 195; cost $0.21448173.
- `20261224-131735-p2-profile-live` finished the remaining 113 JDs at cap 8192. All 113 calls finished with `finish_reason=stop`. Cache hits reused 300 CV and 187 JD profiles. Logged cost $0.12017403. Combined live profile cost is $0.44367452. Phase 2 spend is $0.44367452 of $10. Cumulative project cost is $0.89729602.
- Cost per completed pilot question set, counting the earlier cached generation, is $0.0075493 / 10 = $0.00075493. This is a Phase 0 draft-pilot figure, not the Phase 1 baseline cost.
- `20261226-090709-p2-gapdev` and `20261226-090709-p2-jobfit-dev` refreshed the Phase 2.3 dry-run at `extraction.max_tokens=8192`. Gold LLM upper bound is $0.1710248. Gold hybrid worst case is $1.0261488. JobFit LLM and hybrid worst-case upper bounds are $2.2652002 each. A live all-methods run that adds those four figures is $5.727574, above the $5 per-run cap. Actual cost $0. Live scoring was refused because adjudicated gold labels are absent.
- `20261226-100612-p2-pool-nogap-dry` estimated `nogap` candidate pools for 100 development pairs. First pass: 100 calls, 275,385 input tokens, 111,800 upper-bound output tokens, $0.0834385. With up to two regenerations: 300 calls and $0.2503155. Both figures are below the $5 per-run cap. Actual cost $0. Live pool generation was not started.
- Phase 2.7 selector implementation and unit tests on 2026-12-26 made no API calls. `scripts/tune_selection.py --split dev` stopped because cached `nogap` development pools are absent, so the 5-config × 40-pair judge dry-run was not started and no judge token estimate exists yet. Actual cost $0. Cumulative project cost remains $0.89729602. Phase 2 spend remains $0.44367452 of $10.
- `20261226-154417-p2-pilot-dry` estimated the Phase 2.8 pilot on 10 development pairs for `treatment_full` and `instructed_plus_filter`. First-pass generation: 20 calls, 58,887 input tokens, 22,360 upper-bound output tokens, $0.0170687. Gap LLM upper bound for the 10 `treatment_full` pairs: 10 calls, 16,597 input tokens, $0.0426197, because `chosen_method` is still TBD. Combined first-pass upper bound $0.0596884. Extraction used cached profiles: 0 calls, $0. Instructed-plus-filter also needs up to 30 classifier calls; that classifier USD was not added to the generation/gap total. Parse rate, pool sizes, shortfalls, regeneration, p95 output, and filter rejection rates remain TBD until a live pilot. The automatic ledger helper wrote a lower cumulative because `20261224-121412-p2-profile-live` and `20261224-123434-p2-profile-live` still lack `cost_summary.json`; those two runs remain in the documented cumulative from their `llm_calls.jsonl` totals. Actual cost $0. Cumulative project cost remains $0.89729602. Phase 2 spend remains $0.44367452 of $10.

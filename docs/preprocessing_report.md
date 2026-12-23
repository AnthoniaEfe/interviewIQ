# Preprocessing QA report

Serves: RO3 | Phase 0. First measured on 2026-12-22 by `scripts/qa_preprocessing.py`. Retried on 2026-12-23 with the same script. No LLM calls. Pair construction (step 0.4) was not started at the time of the first audit. A later Phase 0.4 run froze pairs in `data/splits/`. The 2026-12-23 retry reproduced the same PII counts and kept the processed freeze hashes unchanged.

Machine-readable dump: `data/interim/preprocessing_qa.json`. Freeze file: `data/processed/PREPROCESSING_FREEZE.json`. Manual PII sample: `data/interim/pii_audit.csv`.

**Preprocessing gate: passed on 2026-12-23.** After Step B and the PII fixes, `scripts/qa_preprocessing.py` recorded `preprocessing_gate_passed: true`. All six required checks passed. Later scripts that read processed files must call `verify_preprocessing_freeze()` and stop on a hash mismatch. The sections below retain the earlier audit history.

## 1. Funnel

Counts come from `data/processed/cleaning_report.json`, `skillspan.manifest.json`, and `jobfit.manifest.json`.

| dataset | step | rows | dropped at this step | share of raw dropped |
|---|---|---|---|---|
| Djinni CV | raw | 210,250 | — | — |
| Djinni CV | Phase 0.3 IT filter + anonymise | 141,724 | 68,526 | 32.6% |
| Djinni CV | not IT keyword | — | 51,685 | 24.6% |
| Djinni CV | below 300 characters | — | 16,798 | 8.0% |
| Djinni CV | missing Primary Keyword | — | 43 | 0.02% |
| Djinni CV | Step B approved preprocess | not run | — | — |
| Djinni JD | raw | 141,897 | — | — |
| Djinni JD | Phase 0.3 IT filter + anonymise | 110,091 | 31,806 | 22.4% |
| Djinni JD | not IT keyword | — | 31,806 | 22.4% |
| Djinni JD | Step B approved preprocess | not run | — | — |
| SkillSpan | official JSON train / dev / test | 4,800 / 3,174 / 3,569 | 0 | 0% |
| SkillSpan | convert, official splits kept | 4,800 / 3,174 / 3,569 | 0 | 0% |
| JobFit | labelled pairs | 5,000 | 0 | 0% |
| JobFit | join official splits | 5,000 | 0 | 0% |

## 2. Distributions before vs after filtering

Seniority is a QA bin only. It is not a new processed column.

- CV: junior if years < 2; middle if 2 ≤ years < 5; senior if years ≥ 5.
- JD: `no_exp`/`1y` → junior; `2y`/`3y` → middle; `5y` → senior.

Processed Djinni JDs do not store English level. After-filter JD English was joined back from the raw table on `source_id`.

### Length and tokens

Tokenizer: `cl100k_base` fallback for `gpt-6-luna`.

| table | n_chars median / p95 / max | n_tokens median / p95 / max |
|---|---|---|
| CV raw all | 751 / 2,340 / 7,372 | — |
| CV processed | 810 / 2,368 / 7,372 | 168 / 479 / 1,792 |
| JD raw combined | 1,658 / 3,667 / 12,608 | — |
| JD processed | 1,633 / 3,635 / 12,611 | 317 / 697 / 4,021 |

CV median length rose after the 300-character floor. JD length stayed close to the raw combined median because every IT JD was kept.

### Keyword, seniority, English

Raw-all keyword mix changed by design: non-IT categories were removed. The distortion check therefore compares the IT-eligible raw subset with the processed table.

CV seniority shares, IT-eligible raw → processed: junior 33.8% → 33.5%; middle 31.4% → 31.3%; senior 34.8% → 35.2%.  
CV English shares, IT-eligible raw → processed: upper 37.5% → 38.2%; intermediate 32.3% → 31.7%; fluent 18.7% → 19.2%; pre 8.8% → 8.5%; basic 2.4% → 2.2%.

JD seniority and English shares are identical before and after filtering, because the only JD drop rule was the IT keyword list and every IT JD was kept: middle 63.4%, senior 22.1%, junior 14.5%; English upper 45.8%, intermediate 42.8%, missing 5.6%.

Processed CV keywords are led by JavaScript (21.1%), QA (16.3%), Project Manager (8.4%), Java (7.0%), and .NET (5.7%). Processed JD keywords are led by JavaScript (16.3%), Java (7.9%), DevOps (7.2%), .NET (7.1%), and QA Automation (6.4%).

### Truncation

`configs/prep.yaml` still has `cv_max_tokens: TBD` and `jd_max_tokens: TBD`. Truncation was not applied. Truncation rate is 0. Step B caps remain unapproved.

## 3. PII

The required check is a regex scan of every processed text column. The gate requires 0 hits. spaCy is not installed.

| column | documents | documents with hits | hit total | counts |
|---|---|---|---|---|
| `djinni_cvs.cv_text` | 141,724 | 21 | 21 | MESSENGER 21 |
| `djinni_jds.jd_text` | 110,091 | 10 | 12 | MESSENGER 12 |
| `skillspan.text` | 11,543 | 8 | 8 | PHONE 6, URL 1, NAME 1 |
| `jobfit.cv_text` (unique CVs) | 250 | 250 | 640 | EMAIL 249, URL 301, PHONE 89, MESSENGER 1 |
| `jobfit.job_text` (unique jobs in pairs) | 403 | 403 | 1,596 | URL 1,308, PHONE 135, EMAIL 109, HANDLE 37, MESSENGER 7 |

**Result: failed.** The 2026-12-23 retry found the same counts as the 2026-12-22 scan. JobFit text was intentionally left unredacted in the previous conversion. SkillSpan still contains at least one real telephone number (`+45 8716 7629`) and several salary-range strings that the phone regex also matches. Djinni EMAIL and URL counts are 0. The remaining Djinni MESSENGER hits are regex matches such as `signal-slot`, `signal-master`, and `discord` followed by a bullet; they still count as hits under the current scanner.

A header-name heuristic found 0 Djinni or JobFit hits and 106 SkillSpan first lines such as `Financial Services`. That heuristic is reported separately and is not the official regex scan.

`data/interim/pii_audit.csv` contains 50 seeded rows (15 Djinni CVs, 15 Djinni JDs, 8 JobFit CVs, 7 JobFit jobs, 5 SkillSpan sentences) with empty review columns for names, employers, and unusual identifiers.

## 4. Leakage

Near-duplicates were measured and not dropped. Step 0.4 must keep members of a cluster on the same side of a group split. Method: MinHash LSH, then exact 3-shingle Jaccard at threshold 0.90 from `configs/prep.yaml`. Full pairwise TF-IDF was not used on 141,724 CVs because a dense similarity matrix is not practical.

| corpus | documents | exact extra rows | near-dup clusters | near-dup extra rows |
|---|---|---|---|---|
| Djinni CVs | 141,724 | 0 | 1 | 1 |
| Djinni JDs | 110,091 | 1 | 213 | 215 |

SkillSpan lexicon: 3,709 entries, all present as train span keys. No dev-only or test-only key is in the lexicon. Passed.

JobFit and Djinni ids do not overlap. No mixed processed pair file exists. The two corpora remain separate. Passed.

## 5. Reproducibility

Each prep script was run twice. Output hashes matched for `clean_djinni.py`, `prep_djinni_cv.py`, `prep_djinni_jd.py`, and `prep_skillspan.py`. The first JobFit pair of runs changed `jobfit.manifest.json` because that manifest hashed itself. After removing the self-hash, two further JobFit runs produced identical parquet, agreement, and manifest hashes. Reproducibility now passes.

## 6. Token budget preview

These figures feed `configs/budget.yaml`. Caps in that file remain TBD. Prices were read from `configs/pricing.yaml` (`gpt-6-luna` input $0.10 / 1M, retrieved 2026-12-22). `max_tokens` is TBD, so output cost is TBD.

Pair construction has not started. Per-pair numbers add CV and JD quantiles; they are not measurements on constructed pairs.

| item | median tokens | p95 tokens |
|---|---|---|
| processed CV | 168 | 479 |
| processed JD | 317 | 697 |
| baseline prompt preview (23 instruction tokens + CV + JD) | 508 | 1,199 |

For the planned 300 pairs, median baseline **input** cost is about $0.015. Output cost stays TBD.

Treatment preview can count only fields that already exist (`primary_keyword`, `experience_years`, `english_level`): median 52 tokens including the instruction stub. Extracted skills and the gap matrix are TBD, so the treatment total and cost are TBD.

## 7. Freeze

`data/processed/PREPROCESSING_FREEZE.json` stores SHA-256 hashes of the 13 processed artefacts listed in the QA module. `scripts/build_alias_candidates.py` now verifies those hashes before running. Pair construction and later experiment scripts must do the same.

## Gate blockers

1. Regex PII scan is not 0, especially on JobFit and SkillSpan.
2. Manual review of `data/interim/pii_audit.csv` is open.
3. Djinni CV and JD Step B have not been approved or run.
4. Pair construction and split freeze later completed, but that does not clear the PII, manual-audit, or Step B blockers.

## 8. Step B rerun on 2026-12-23

After Step B, the full QA rerun in `data/interim/preprocessing_qa.json` recorded `preprocessing_gate_passed: true`.

| check | result |
|---|---|
| `pii_zero_hits` | true |
| `skillspan_lexicon_train_only` | true |
| `jobfit_djinni_separate` | true |
| `reproducibility` | true |
| `cv_jd_step_b_complete` | true |
| `manual_pii_audit_complete` | true |

From `data/processed/step_b_report.json`, Djinni CV Step B kept 141,718 of 141,724 rows (6 near-duplicates dropped, 42 truncated). Djinni JD Step B kept 95,272 of 110,091 rows (14,639 reposts dropped, 180 near-duplicates dropped, 53 truncated). All 300 frozen CVs and 300 frozen JDs remain. Forty-two frozen JDs that would have been collapsed as reposts were retained and listed.

The QA near-duplicate report at threshold 0.90 found 0 CV clusters and 57 JD clusters. The JD Step B threshold is 0.92, so residual JD pairs between 0.90 and 0.92 can remain.

The 50 audit rows are filled. The reviews are marked `agent_review_2026-12-23`. They are an agent review of the sampled excerpts, not an independent human audit. Remaining observations include training-provider names, a vacancy reference code, and third-party customer or investor names on some JobFit jobs.

`data/processed/PREPROCESSING_FREEZE.json` was refreshed after the gate passed and now includes `data/processed/step_b_report.json` and the pair llm-text sidecar. The frozen pair-id hash remains `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311`.

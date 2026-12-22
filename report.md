# Hybrid Profile-Gap Analysis Framework for Personalized and Competency-Balanced LLM Interview Question Generation

## 1. Abstract
TBD

## 2. Introduction & motivation
TBD

## 3. Background / related work
TBD

## 4. Methodology

### 4.1 Source data (Phase 0.2)

A *data card* is a short record of a dataset’s schema, license, size, and known defects. Four sources were downloaded into read-only storage and inspected without transformation. The Djinni English tables provide candidate profiles and job descriptions. Both tables contain a `Primary Keyword` category, so coarse role matching is possible. The release does not contain a CV–JD link or overlapping identifiers, so later pairs must be constructed. SkillSpan provides expert skill and knowledge span labels on job-post sentences, with train/dev/test splits and HOUSE/TECH subsets. JobFit-JevBench provides synthetic CVs, public job posts, and LLM-judge fit scores for a later aggregate check. Measured counts and quirks are recorded in `docs/data_cards/`. No pairs or frozen splits exist yet.

### 4.2 Djinni cleaning and anonymisation (Phase 0.3)

*Anonymisation* replaces personal identifiers with fixed placeholders so later steps can use the text without exposing emails, telephone numbers, URLs, social handles, or person names. After inspecting the observed `Primary Keyword` values, 35 categories were approved as IT roles. CVs shorter than 300 characters and rows outside that keyword list were dropped. Deterministic regular-expression redaction was then applied. From `data/processed/cleaning_report.json`, 141,724 of 210,250 CVs and 110,091 of 141,897 JDs were kept. Drop counts were 51,685 non-IT CVs, 16,798 short CVs, 43 CVs with a missing keyword, and 31,806 non-IT JDs. Name redaction is pattern-based because a statistical named-entity model is not installed; a seeded 50-record audit sample was written for manual review. Pair construction remains outstanding.

### 4.3 Reusable preprocessing utilities (Phase 0)

A set of deterministic helpers was added for later cleaning runs. *NFKC* normalisation folds compatibility characters onto a canonical form, and mojibake repair corrects text decoded with the wrong character set. Lexical form lowercases text and applies skill aliases for matching. Language detection returns a language code and confidence with a fixed seed. Exact duplicates are grouped by a hash of the lexical form; near-duplicates are grouped by TF-IDF cosine similarity or MinHash and returned as inspectable clusters. PII scrubbing records a count per entity type. Processed Djinni length distributions were measured (CV characters: median 810, p95 2,368, max 7,372; JD characters: median 1,633, p95 3,635, max 12,611). Truncation token caps remain TBD.

A later inspect-only pass on the raw CV table (`data/interim/djinni_cv_inspect.json`) recorded 210,250 rows, zero exact duplicate CV texts, raw character median 751 / p95 2,340 / max 7,372, and `cl100k_base` token median 155 / p95 472 / p99 644 / max 1,792. Filter values were proposed and not applied.

An inspect-only pass on the raw JD table (`data/interim/djinni_jd_inspect.json`) recorded 141,897 rows, zero exact duplicate descriptions, 14,035 extra rows that share company and title, description character median 1,629 / p95 3,636, and combined token median 321 / p95 701 / p99 956 / max 4,016. Section-splitting and truncation rules were proposed and not applied.

Skill-alias candidates were mined from SkillSpan train spans and frequent technical tokens in the processed Djinni tables. The review file is `data/interim/alias_candidates.csv` (104 rows, 15 clusters). No alias has been approved yet, so `configs/skill_aliases.yaml` remains empty. Aliases will apply only to lexical matching, not to LLM prompt text.

Official SkillSpan JSON sentences were converted without dropping or resplitting. *Detokenisation* here means joining tokens with a single space so that character offsets recover each labelled span. From `data/processed/skillspan.manifest.json`, 9,618 spans passed that offset check. The train-only lexicon contains 3,709 normalised spans. Duplicate sentence extras were recorded (train 848, dev 563, test 899) and left in place.

Official JobFit-JevBench pairs were joined without changing the released splits and without copying dataset-repository code. The processed table keeps 5,000 pairs, including 25 test CVs. Pair text received encoding and whitespace fixes only. A PII scan found contact details in every CV and job file; those strings were left in place. *Spearman correlation* compares rank order, and *quadratic weighted kappa* measures ordinal agreement while penalising large disagreements more than near-misses. On the 300 double-rated pairs in `data/processed/jobfit_agreement.json`, overall-fit Spearman agreement is 0.858 and quadratic weighted kappa is 0.816. Soft-skills agreement is lower (Spearman 0.548, kappa 0.358). These figures are an evaluation ceiling, not a method result. The labels remain LLM-judge scores.

### 4.4 Data and preprocessing QA (Phase 0)

A preprocessing audit was run over the four sources. From `data/processed/cleaning_report.json`, Djinni kept 141,724 of 210,250 CVs and 110,091 of 141,897 JDs. SkillSpan and JobFit dropped no rows. Within the IT-eligible subset, CV seniority and English shares moved by less than one percentage point after the 300-character floor; JD shares were unchanged because every IT JD was kept. Truncation was not applied. The regex PII scan did not return 0 hits: JobFit texts still contain contact details, and SkillSpan still contains a telephone number. Near-duplicate clusters were recorded (1 CV cluster, 213 JD clusters) and left in place for a later group split. The SkillSpan lexicon used train spans only. JobFit and Djinni remained separate. Processed hashes were written to `data/processed/PREPROCESSING_FREEZE.json`. Pair construction was not started. Full figures are in `docs/preprocessing_report.md`.


## 5. Implementation

### 5.1 Shared LLM wrapper (Phase 0.1)

A single client, `LLMClient.complete`, is the only path to a language-model API. A *language-model API* is a paid remote service that returns text given a prompt. Centralising calls is required for RO3 so that baseline and treatment arms share the same model, logging, caching, and budget rules.

The client reads provider and model names from `configs/models.yaml`, prices from `configs/pricing.yaml`, and USD caps from `configs/budget.yaml`. A value marked `TBD` is rejected rather than replaced with a guessed default. Responses are stored in a disk cache keyed by model, decoding parameters, and a hash of the prompt. A cache hit is logged with `cache_hit=true` and `cost_usd=0`. Every call is appended to `experiments/<run_id>/llm_calls.jsonl`; each run writes `cost_summary.json`. Dry-run mode counts tokens and estimates cost without contacting a provider. Structured JSON answers are checked against a schema, with at most two retries.

As of 2026-12-22, OpenAI roles use `gpt-6-luna` with `reasoning_effort: none` on Chat Completions. Judge and classifier roles use Z.AI `glm-5.3-flash` with `temperature: 0.0`, `top_p: 0.95`, `reasoning_effort: low`, thinking enabled, and JSON mode `json_object`. Official Standard prices copied that day are $0.10 / $0.01 / $0.50 per 1M input / cached / output tokens for Luna, and $0.15 / $0.03 / $0.50 for GLM-5.3-Flash. Thinking tokens on GLM are billed as output. No experimental metrics are reported in this subsection. Live smoke-test cost remains TBD until `max_tokens` and budget caps are filled.

### 5.2 Raw data access (Phase 0.2)

`scripts/download_data.py` fetches the four source collections into `data/raw/` and marks the copies read-only. `src/qgen/data/loaders.py` reads those files without filtering or rewriting them. This separation keeps later anonymisation and pairing steps from editing the original dumps.


## 6. Results
TBD

## 7. Discussion
TBD

## 8. Threats to validity

OpenAI positions `gpt-6-luna` for focused, high-volume tasks such as field extraction. Baseline and treatment share this generator, so the comparison remains fair, but absolute question quality may be lower than with a flagship generator. GLM-5.3-Flash keeps always-on thinking. Judge and classifier temperature is pinned to 0.0. Z.AI’s OpenAI-compatible documentation lists temperature as an open interval `(0, 1)` and states that `temperature = 0` is not applicable, so live calls may reject or remap this pin. The same GLM pins are used for every judged item. Human ratings remain the primary evidence; GLM scores stay secondary and must be checked against humans. Other threats remain TBD until the experimental phases run.

## 9. Conclusion & future work
TBD

## 10. References
TBD

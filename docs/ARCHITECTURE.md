# Architecture

(see .cursor/rules/01-architecture-tracking.mdc for required sections)

## Overview

This repository implements a controlled experiment on interview-question generation. A *pipeline* is the sequence of steps that turns a CV and a job description into a scored question set. Phase 0 currently implements shared infrastructure (config loading and a single LLM wrapper) plus read-only download and loading of the source datasets. Later steps will anonymise and pair records, then add profile extraction, gap analysis, question generation, diversity filtering, and evaluation. Every paid model call must go through `LLMClient.complete` so cost and cache behaviour stay identical across arms.

A *dry run* counts tokens and estimates USD without calling a provider. A *cache* stores a previous answer keyed by model, decoding parameters, and a hash of the prompt, so an identical request is not paid for twice.

```mermaid
flowchart LR
  CFG[configs/*.yaml] --> WRAP[LLMClient.complete]
  WRAP --> CACHE[(disk cache)]
  WRAP --> PROV[OpenAI / Kimi adapters]
  WRAP --> LOG[experiments/run_id/llm_calls.jsonl]
  WRAP --> SUM[cost_summary.json]
  RAW[data/raw loaders] -.-> PROF[profiling - later]
  CV[CV] -.-> PROF
  JD[JD] -.-> PROF
  PROF -.-> GAP[gap matrix - later]
  GAP -.-> GEN[question generation - later]
  GEN -.-> WRAP
```

## Module map

| module | responsibility | RO | inputs | outputs | novel |
|---|---|---|---|---|---|
| `src/qgen/config.py` | Load YAML configs; reject TBD values | RO3 | `configs/*.yaml`, `.env` | `AppConfig`, resolved role/provider/price/budget | N |
| `src/qgen/llm/client.py` | Single LLM entry point, provider adapters, structured-output retries, `RunContext` | RO3 | role, messages, optional JSON schema | `CompletionResult`; run artifacts | N |
| `src/qgen/llm/cache.py` | Disk cache keyed by `(model, params, prompt_hash)` | RO3 | cache key, response record | cached response or miss | N |
| `src/qgen/llm/cost.py` | Price a call from `pricing.yaml`; append JSONL; write `cost_summary.json` | RO3 | token counts, prices, call metadata | `llm_calls.jsonl`, `cost_summary.json` | N |
| `src/qgen/llm/budget.py` | Abort before a call would exceed per-run or phase USD caps | RO3 | estimate, spend so far, `budget.yaml` | allow / `BudgetExceededError` | N |
| `src/qgen/llm/tokens.py` | Local token counts for dry-run and pre-call estimates | RO3 | model name, messages or text | integer token count | N |
| `scripts/smoke_llm.py` | Dry-run (default) or live smoke, max 3 calls per provider | RO3 | configs, `.env` | printed estimate or live logs | N |
| `src/qgen/data/loaders.py` | Read-only loaders for Djinni, SkillSpan, and JobFit raw files | RO1, RO3 | `data/raw/**` | dataframes, JSON rows, file lists | N |
| `scripts/download_data.py` | Fetch source datasets into `data/raw/` and mark them read-only | RO1, RO3 | Hugging Face / GitHub | immutable raw copies + `SOURCE.json` | N |

## Data contracts

Profile, gap, question, and evaluation schemas are still TBD (later Phase 0–2 tasks). Phase 0.1 defines the cost-logging contracts:

**LLMCallRecord** (`experiments/<run_id>/llm_calls.jsonl`, one JSON object per line):
`timestamp, phase, stage, role, arm, provider, model, prompt_hash, input_tokens, cached_tokens, output_tokens, cost_usd, latency_s, cache_hit, pair_id`. Optional extras: `error`, `attempt`.

**CostSummary** (`experiments/<run_id>/cost_summary.json`):
`run_id, phase, totals, by_role, by_arm, by_stage`. Each bucket contains `calls, cache_hits, input_tokens, cached_tokens, output_tokens, cost_usd`.

**CompletionResult** (in-memory): `text, parsed, role, provider, model, prompt_hash, input_tokens, cached_tokens, output_tokens, cost_usd, cache_hit, dry_run`.

**RunContext**: `run_id, phase, stage, arm, dry_run`. Writes the run directory and closes by writing `cost_summary.json`.

Raw dataset contracts (Phase 0.2; details and measured counts live in `docs/data_cards/`):

**DjinniCV** (`data/raw/djinni_cv`, parquet): `Position, Moreinfo, Looking For, Highlights, Primary Keyword, English Level, Experience Years, CV, CV_lang, id, __index_level_0__`.

**DjinniJD** (`data/raw/djinni_jd`, parquet): `Position, Long Description, Company Name, Exp Years, Primary Keyword, English Level, Published, Long Description_lang, id, __index_level_0__`. There is no CV–JD foreign key; both tables share the `Primary Keyword` category field.

**SkillSpanSentence** (`data/raw/skillspan/json/*.json`, JSON Lines): `idx, tokens, tags_skill, tags_knowledge, source`. CoNLL files use typed BIO tags (`B-Skill`, `B-Knowledge`). Splits: `train` / `dev` / `test`, plus HOUSE and TECH CoNLL files.

**JobFitPair** (`data/raw/jobfit_jevbench/labels/pairs.jsonl`): `cv, job, labeling_method`, plus `_score` and `_confidence` for each pairwise question. Splits are `{cv, job}` keys in `splits/*.jsonl`.

Processed contracts (`CandidateProfile`, `JobProfile`, `GapMatrix`, `CompetencyBudget`, `GeneratedQuestion`, `QuestionSet`, `EvaluationRecord`) remain TBD.

## Config reference

### `configs/models.yaml`

| key | default | controls |
|---|---|---|
| `generation.provider` | `openai` | Provider used for question generation |
| `generation.model` | `TBD` | Pinned generation model name; TBD blocks calls |
| `generation.temperature` | `0.7` | Sampling temperature for generation |
| `generation.max_tokens` | `TBD` | Max output tokens per generation call |
| `generation.seed` | `42` | Seed passed to the provider when supported |
| `extraction.provider` | `openai` | Provider for profile extraction |
| `extraction.model` | `TBD` | Pinned extraction model |
| `extraction.temperature` | `0.0` | Extraction temperature |
| `extraction.max_tokens` | `TBD` | Max output tokens for extraction |
| `judge.provider` | `kimi` | Provider for LLM judging |
| `judge.model` | `TBD` | Pinned judge model (must differ from the generator) |
| `judge.temperature` | `0.0` | Judge temperature |
| `judge.max_tokens` | `TBD` | Max output tokens for judging |
| `classifier.provider` | `kimi` | Provider for competency classification |
| `classifier.model` | `TBD` | Pinned classifier model |
| `classifier.temperature` | `0.0` | Classifier temperature |
| `classifier.max_tokens` | `TBD` | Max output tokens for classification |
| `providers.openai.base_url` | `null` | `null` means the official OpenAI SDK endpoint |
| `providers.openai.api_key_env` | `OPENAI_API_KEY` | Environment variable holding the OpenAI key |
| `providers.kimi.base_url` | `TBD` | OpenAI-compatible Kimi base URL |
| `providers.kimi.api_key_env` | `KIMI_API_KEY` | Environment variable holding the Kimi key |
| `embeddings.filter_model` | `TBD` | Local embedding model for the treatment redundancy filter |
| `embeddings.eval_model` | `TBD` | Different embedding model used only for evaluation |

Role `gap` is accepted by the wrapper and reuses the `extraction` settings, because rule 08 lists gap as an OpenAI LLM step and `models.yaml` has no separate gap block.

### `configs/pricing.yaml`

Currently comment-only. Each pinned model must later have:

| key | default | controls |
|---|---|---|
| `<model>.input_per_1m` | `TBD` | USD per 1M uncached input tokens |
| `<model>.cached_input_per_1m` | `TBD` | USD per 1M provider-cached input tokens |
| `<model>.output_per_1m` | `TBD` | USD per 1M output tokens |
| `<model>.currency` | `USD` | Currency label |
| `<model>.source_url` | `TBD` | Official pricing page used |
| `<model>.retrieved_on` | `TBD` | Date the prices were copied |

### `configs/budget.yaml`

| key | default | controls |
|---|---|---|
| `currency` | `USD` | Currency of all caps |
| `per_run_cap` | `TBD` | Hard USD ceiling for one run |
| `phase_caps.p0` … `p3` | `TBD` | Hard USD ceiling per phase |
| `retry_cap` | `2` | Max structured-output retries after the first attempt |

### `configs/data.yaml`

| key | default | controls |
|---|---|---|
| `seed` | `42` | Global split/sampling seed |
| `djinni.min_cv_chars` | `300` | Drop CVs shorter than this |
| `djinni.it_keywords` | `TBD` | Primary Keyword values treated as IT roles |
| `djinni.anonymise` | `true` | Strip personal identifiers before processed data |
| `pairs.total` | `300` | Total CV–JD pairs |
| `pairs.per_tier` | `100` | Pairs per strong/partial/weak tier |
| `pairs.dev` | `100` | Dev split size |
| `pairs.test` | `200` | Test split size |
| `gold.n_pairs` | `100` | Gap gold-set size |
| `gold.from_dev` | `40` | Gold pairs drawn from dev |
| `gold.from_test` | `60` | Gold pairs drawn from test |
| `gold.double_annotated` | `30` | Gold pairs labelled twice for agreement |
| `human_eval.n_pairs` | `50` | Blind human-evaluation subset size |

## Variants

TBD. Baseline, treatment, and ablation arms will be defined when the generation pipelines are implemented in Phases 1–2.

## Decision log

- Layout: modules live under `src/qgen/<module>`; `progress.md` and `report.md` live at repo root.
- 2026-12-21: LLM wrapper lives in `src/qgen/llm/`, matching the Phase 0 scaffold. Alternative: `src/qgen/generation/` as in the architecture rule's generic layout. Reason: the existing package path is `src/qgen/llm`. RO impact: none; all later stages still call one wrapper.
- 2026-12-21: Disk cache is stored at `.cache/llm`, not inside a single run directory. Alternative: `experiments/<run_id>/llm_cache/`. Reason: identical extraction prompts must be reusable across arms and ablations. RO impact: lower cost, same outputs.
- 2026-12-21: Dry-run output tokens are estimated as `max_tokens` (upper bound). Alternative: guess a typical completion length. Reason: budget checks must be conservative. RO impact: estimates may overstate cost; they will not understate a cap breach.
- 2026-12-21: Role `gap` aliases `extraction` settings. Alternative: add a `gap:` block to `models.yaml`. Reason: the current YAML has no gap role, and gap LLM steps use OpenAI. RO impact: gap calls will share extraction model/params unless a later change splits them.
- 2026-12-21: SkillSpan was downloaded from `https://github.com/kris927b/SkillSpan`. Alternative: wait for a user-supplied URL, or use the Hugging Face mirror `jjzha/skillspan`. Reason: the task asked for a GitHub URL that was not included; this is the official NAACL 2022 release and contains both JSON and CoNLL. RO impact: Phase 0.3 can validate extraction on the canonical files.
- 2026-12-21: Raw downloads are stored under `data/raw/{djinni_cv,djinni_jd,skillspan,jobfit_jevbench}` and chmodded read-only. Alternative: keep Hugging Face cache layouts only. Reason: loaders need a stable local tree, and the protocol requires `data/raw/` to stay immutable. RO impact: later pairing cannot silently edit sources.

## Change log

- 2026-12-21: Added config loader and LLM wrapper (`config.py`, `llm/*`), cost artifacts, budget guard, tests, and `scripts/smoke_llm.py`.
- 2026-12-21: Added raw download/load path and data cards for Djinni CVs, Djinni JDs, SkillSpan, and JobFit-JevBench.

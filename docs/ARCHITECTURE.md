# Architecture

(see .cursor/rules/01-architecture-tracking.mdc for required sections)

## Overview

This repository implements a controlled experiment on interview-question generation. A *pipeline* is the sequence of steps that turns a CV and a job description into a scored question set. Phase 0 implements shared infrastructure (config loading and a single LLM wrapper), read-only download and loading of the source datasets, deterministic Djinni filtering plus anonymisation, reusable preprocessing utilities, SkillSpan conversion, JobFit-JevBench pair joining, frozen Djinni CV–JD pairs, SkillSpan extractors, blinded gap-annotation packet tooling with a 50-row human-task cap, and the metric, statistic, and competency-classifier code used later for RO2/RO3. Phase 1 froze the two baseline arms. Phase 2 currently extracts CV/JD profiles, implements gap methods plus a dry-run evaluator, builds gap-aware candidate pools, fills a competency budget from those pools, implements a redundancy filter, implements greedy, plain-MMR, and competency-weighted MMR selectors, and wires those stages into a treatment pipeline with arm configs. Threshold fitting, selector tuning, the live development pilot, and human evaluation remain later steps. Every paid model call must go through `LLMClient.complete` so cost and cache behaviour stay identical across arms.

A *dry run* counts tokens and estimates USD without calling a provider. A *cache* stores a previous answer keyed by model, decoding parameters (including `top_p`, `reasoning_effort`, JSON mode, and thinking), and a hash of the prompt, so an identical request is not paid for twice.

```mermaid
flowchart LR
  CFG[configs/*.yaml] --> WRAP[LLMClient.complete]
  WRAP --> CACHE[(disk cache)]
  WRAP --> PROV[OpenAI / GLM adapters]
  WRAP --> LOG[experiments/run_id/llm_calls.jsonl]
  WRAP --> SUM[cost_summary.json]
  RAW[data/raw loaders] --> CLEAN[Djinni filter + anonymise]
  CLEAN --> PROC[data/processed parquet]
  PREP[prep utilities] -.-> CLEAN
  RAW --> SKILL[SkillSpan convert]
  RAW --> JOBFIT[JobFit pair join]
  SKILL --> PROC
  JOBFIT --> PROC
  PROC --> PAIRS[pair + group split]
  PAIRS --> SPLITS[data/splits]
  SPLITS --> GAPANN[gap annotation packets]
  GAPANN --> LABELS[data/annotations/gap_labels.parquet]
  PAIRS --> PROF[CV/JD profiles]
  CV[CV] --> PROF
  JD[JD] --> PROF
  PROF -.-> GAP[gap matrix]
  GAP -.-> POOL[candidate pools]
  POOL -.-> BUDGET[competency budget]
  BUDGET -.-> RED[redundancy filter]
  RED -.-> GEN[greedy / MMR / CW-MMR]
  GEN -.-> WRAP
```

## Module map

| module | responsibility | RO | inputs | outputs | novel |
|---|---|---|---|---|---|
| `src/qgen/config.py` | Load YAML configs; reject TBD values | RO3 | `configs/*.yaml`, `.env` | `AppConfig`, resolved role/provider/price/budget | N |
| `src/qgen/llm/client.py` | Single LLM entry point, provider adapters, structured-output retries, `RunContext`. OpenAI requests send `max_completion_tokens`; GLM requests send `max_tokens`. | RO3 | role, messages, optional JSON schema | `CompletionResult`; run artifacts | N |
| `src/qgen/llm/cache.py` | Disk cache keyed by `(model, params, prompt_hash)`; baseline calls also put `repeat_id` and `arm` in `params` | RO3 | cache key, response record | cached response or miss | N |
| `src/qgen/llm/cost.py` | Price a call from `pricing.yaml`; append JSONL; write `cost_summary.json` | RO3 | token counts, prices, call metadata | `llm_calls.jsonl`, `cost_summary.json` | N |
| `src/qgen/llm/budget.py` | Abort before a call would exceed per-run or phase USD caps | RO3 | estimate, spend so far, `budget.yaml` | allow / `BudgetExceededError` | N |
| `src/qgen/llm/tokens.py` | Local token counts for dry-run and pre-call estimates | RO3 | model name, messages or text | integer token count | N |
| `scripts/smoke_llm.py` | Dry-run (default) or live smoke, max 3 calls per provider | RO3 | configs, `.env` | printed estimate or live logs | N |
| `src/qgen/data/loaders.py` | Read-only loaders for Djinni, SkillSpan, and JobFit raw files | RO1, RO3 | `data/raw/**` | dataframes, JSON rows, file lists | N |
| `src/qgen/data/anonymise.py` | Deterministic PII redaction for emails, phones, URLs, handles, names, company literals | RO1, RO3 | raw text, optional company string | anonymised text | N |
| `src/qgen/data/djinni.py` | Filter Djinni rows by IT keyword and CV length; apply approved Step B; write processed tables and audit sample | RO1, RO3 | raw Djinni tables, `configs/data.yaml`, `configs/prep.yaml` | processed parquet, `cleaning_report.json`, audit JSONL | N |
| `src/qgen/data/step_b.py` | Build `cv_text_llm` and `jd_text_llm`; drop near-duplicates and JD reposts without dropping frozen documents | RO1, RO3 | cleaned Djinni tables, `configs/prep.yaml`, frozen pairs | Step B columns, `step_b_report.json` | N |
| `src/qgen/data/pair_llm.py` | Attach Step B llm texts to frozen pairs by `pair_id` without rewriting `pairs.parquet` | RO3 | frozen pairs, processed Djinni tables | `data/splits/pair_llm_texts.parquet` | N |
| `scripts/build_pair_llm_texts.py` | Write the llm-text sidecar and its manifest | RO3 | frozen pairs, Step B tables | sidecar parquet and manifest | N |
| `scripts/download_data.py` | Fetch source datasets into `data/raw/` and mark them read-only | RO1, RO3 | Hugging Face / GitHub | immutable raw copies + `SOURCE.json` | N |
| `scripts/clean_djinni.py` | Run Djinni cleaning with no LLM calls | RO1, RO3 | raw Djinni + `configs/data.yaml` | `data/processed/djinni_{cvs,jds}.parquet` | N |
| `src/qgen/data/prep/text.py` | Unicode/mojibake repair, whitespace, HTML/Markdown strip, light and lexical forms | RO3 | raw text, optional aliases | cleaned or lexical string | N |
| `src/qgen/data/prep/aliases.py` | Mine alias candidates, load approved aliases, apply them only for matching | RO1, RO4 | SkillSpan train, processed Djinni, review CSV | `alias_candidates.csv`, approved alias map | N |
| `scripts/build_alias_candidates.py` | Write the alias review CSV; promote approved rows on request | RO1, RO4 | processed data + CSV approvals | candidate CSV, `configs/skill_aliases.yaml` | N |
| `src/qgen/data/prep/lang.py` | Seeded language detection | RO3 | text, seed | `(lang, confidence)` | N |
| `src/qgen/data/prep/dedupe.py` | Exact hash dedupe and TF-IDF/MinHash near-duplicate clusters | RO3 | records, threshold, method | kept rows and inspectable clusters | N |
| `src/qgen/data/prep/pii.py` | Regex PII scrubbers plus spaCy PERSON when the model is installed | RO3 | text | scrubbed text, entity counts; audit scan | N |
| `src/qgen/data/prep/tokens.py` | Token counts for budget estimates | RO3 | text, model name | integer token count | N |
| `src/qgen/data/prep/manifest.py` | Preprocessing manifest with file hashes, config hash, git commit, step counts | RO3 | paths, config, step counts | manifest JSON | N |
| `src/qgen/data/djinni_cv.py` | Inspect raw Djinni CVs (Step A) | RO1, RO3 | raw CV table, `configs/prep.yaml` | `data/interim/djinni_cv_inspect.json` | N |
| `scripts/prep_djinni_cv.py` | Run CV inspect; `--apply` runs approved Djinni Step B | RO1, RO3 | raw Djinni CVs | inspect JSON or Step B tables | N |
| `src/qgen/data/djinni_jd.py` | Inspect raw Djinni JDs (Step A) and classify JD headings | RO1, RO3 | raw JD table, `configs/prep.yaml` | `data/interim/djinni_jd_inspect.json` | N |
| `scripts/prep_djinni_jd.py` | Run JD inspect; `--apply` runs approved Djinni Step B | RO1, RO3 | raw Djinni JDs | inspect JSON or Step B tables | N |
| `src/qgen/data/skillspan.py` | Inspect and convert official SkillSpan BIO sentences to character-offset spans | RO1 | `data/raw/skillspan/json/*.json` | processed JSONL, train lexicon, manifest | N |
| `scripts/prep_skillspan.py` | Run SkillSpan inspect then conversion with no LLM calls | RO1 | official SkillSpan JSON | processed SkillSpan artefacts | N |
| `src/qgen/data/jobfit.py` | Inspect JobFit-JevBench and join official pairs, labels, and splits | RO1, RO3 | `data/raw/jobfit_jevbench/` | `jobfit_pairs.parquet`, agreement JSON, manifest | N |
| `scripts/prep_jobfit.py` | Run JobFit inspect then conversion with no LLM calls and no dataset-repo code | RO1, RO3 | official JobFit files | processed JobFit artefacts | N |
| `src/qgen/data/qa_preprocessing.py` | Funnel, distribution, PII, leakage, token-preview, and reproducibility checks | RO3 | processed artefacts and manifests | `preprocessing_qa.json`, audit CSV, freeze file | N |
| `src/qgen/data/freeze.py` | Write and verify processed-file hashes | RO3 | processed paths | `PREPROCESSING_FREEZE.json` | N |
| `scripts/qa_preprocessing.py` | Run preprocessing QA with no LLM calls and no pair construction | RO3 | processed artefacts | QA report inputs and freeze file | N |
| `src/qgen/data/pairs.py` | Sample, embed, and select stratified strong/partial/weak CV–JD pairs | RO3 | processed Djinni tables, pairing config, local embeddings | pair table with tier and cosine similarity | N |
| `src/qgen/data/splits.py` | Group split, gold/human-eval flags, manifest hash, and hash verification | RO3 | pair table, split sizes | `data/splits/pairs.parquet`, `manifest.json` | N |
| `scripts/build_pairs.py` | Verify the preprocessing freeze, then write frozen pairs and splits | RO3 | processed Djinni + configs | split artefacts and printed counts | N |
| `scripts/verify_splits.py` | Recompute the pair-id SHA-256 and fail on mismatch | RO3 | `data/splits/` | verification JSON | N |
| `scripts/embed_texts.py` | Encode texts with the local filter embedding model | RO3 | text list, model name | `.npy` vectors | N |
| `src/qgen/extraction/schema.py` | Shared `Extractor` interface, `Span` contract, and LLM JSON schema | RO1 | sentence mappings | typed spans | N |
| `src/qgen/extraction/normalise.py` | Recover offsets, snap to tokens, drop invalid or duplicate spans | RO1 | raw spans + sentence text | cleaned spans | N |
| `src/qgen/extraction/lexical.py` | Longest-match dictionary extractor from SkillSpan train only | RO1 | train lexicon, sentences | spans | N |
| `src/qgen/extraction/ner.py` | Official SkillSpan JobBERT SKILL and/or KNOWLEDGE taggers; inference only | RO1 | sentences, public checkpoints, `tasks` | spans | N |
| `src/qgen/extraction/llm_extractor.py` | Batched `gpt-6-luna` extractor with hashed prompt and schema validation | RO1 | sentences, `prompts/extract_skills_v1.md` | spans | N |
| `src/qgen/extraction/hybrid.py` | Union of component extractors with same-type overlap resolution. Phase 0.5 records the JobBERT hybrid of `skill_ner` and `knowledge_ner`. | RO1 | component extractors | merged spans | N |
| `src/qgen/evaluation/skillspan_eval.py` | Strict/relaxed span F1, token F1, bootstrap 95% CIs | RO1 | gold sentences, predictions | metrics CSV | N |
| `scripts/eval_skillspan.py` | Run one SkillSpan variant. The recorded JobBERT hybrid needs no LLM. LLM paths dry-run unless `--live`. | RO1 | processed SkillSpan + configs | `experiments/<run_id>/` | N |
| `scripts/ner_skillspan.py` | Helper interpreter entry point for one or both public NER checkpoints | RO1 | sentence texts, `--tasks` | span JSON | N |
| `src/qgen/data/annotations.py` | Gap-annotation packets, import checks, Cohen's kappa, and adjudication | RO1 | gold pairs, extractor spans, completed packets | packets, `gap_labels.parquet`, agreement files | N |
| `scripts/export_annotation_packets.py` | Dry-run gold JD extraction cost, then write a 50-row blinded annotator sample | RO1 | frozen gold pairs, `configs/extraction.yaml`, `configs/annotation.yaml` | packets, sample manifest, requirement cache | N |
| `scripts/import_annotations.py` | Validate completed packets and write long-format labels | RO1 | completed JSONL/CSV packets | `data/annotations/gap_labels.parquet` | N |
| `scripts/compute_agreement.py` | Kappa, percent agreement, confusion matrix, and disagreement file | RO1 | `gap_labels.parquet`, sampled double-annotated rows | agreement JSON/CSV | N |
| `src/qgen/data/gap_labeler.html` | Standalone browser page for human STRENGTH/PARTIAL/GAP labelling | RO1 | embedded blinded packets | downloaded completed packet CSVs | N |
| `scripts/export_gap_labeler.py` | Embed one annotator's blank packets into a labelling page | RO1 | `data/annotations/packets/` | `data/annotations/gap_labeler_{A,B}.html` | N |
| `src/qgen/evaluation/metrics.py` | Pure relevance, coverage, redundancy, and preference functions | RO2, RO3 | labels, embeddings, similarity matrices, choices | metric scalars and reports | N |
| `src/qgen/evaluation/score_sets.py` | Arm-agnostic scoring of question sets and batched classifier labels. A reply that omits a requested question id is rejected so the LLM wrapper can retry. | RO2, RO3 | question sets, CV/JD texts, classifier | `metrics_per_set.csv`, `classifier_labels.jsonl` | N |
| `src/qgen/evaluation/judge_sets.py` | Blind per-set judge of relevance and set redundancy; Spearman and weighted kappa between judging passes | RO3 | question sets, CV/JD texts, judge | `judge_scores.csv` | N |
| `scripts/judge_sets.py` | CLI for Phase 1.6 judging | RO3 | `--run-dir`, `--role judge`, `--repeat-id` | `experiments/<run_id>/analysis/judge_scores.csv` | N |
| `scripts/score_sets.py` | CLI for Phase 1.5 scoring | RO2, RO3 | `--run-dir`, `--classifier-run`, `--out` | `experiments/<run_id>/analysis/metrics_per_set.csv` | N |
| `src/qgen/evaluation/baseline_summary.py` | Descriptive baseline means, SD, median, IQR, and bootstrap intervals, including the instructed-minus-naive paired difference | RO3 | per-set metrics, judge scores, pair strata | summary rows | N |
| `scripts/summarize_baseline.py` | CLI for the Phase 1.7 baseline summary | RO3 | main baseline run directories | `experiments/<run_id>/analysis/summary.json`, `analysis/tables/baseline_summary.csv` | N |
| `analysis/figures/fig_03_competency_distribution.py` | F3 competency distribution reader | RO3 | classifier labels | figure, only on request | N |
| `analysis/figures/fig_04_pairwise_similarity.py` | F4 pairwise-similarity reader | RO3 | `metrics_per_set.csv` | figure, only on request | N |
| `analysis/figures/fig_07_metric_comparison.py` | F7 metric comparison reader | RO3 | `summary.json` | figure, only on request | N |
| `analysis/tables/tbl_04_main_results.py` | T4 main-results reader | RO3 | `summary.json` | CSV and LaTeX, only on request | N |
| `src/qgen/evaluation/nondeterminism.py` | Repeat-to-repeat mean, SD, ICC, set-overlap, coefficient of variation, and byte-identity check | RO3, RO4 | repeated question sets, metric files | `nondeterminism.csv`, five-line summary | N |
| `src/qgen/evaluation/stats.py` | Paired t / Wilcoxon, effect sizes, bootstrap CIs, Holm, kappa | RO3, RO4 | paired scores or categorical labels | test results and intervals | N |
| `src/qgen/evaluation/competency.py` | Five-dimension budget checks and batched GLM classifier | RO2, RO3 | `configs/competencies.yaml`, questions, `LLMClient` | competency labels and classifier scores | N |
| `scripts/make_validation_questions.py` | Dry-run then, after approval, draft validation questions on dev pairs using sidecar llm texts | RO2, RO3 | joined dev pairs, `prompts/draft_generation.md` | human-labelling CSV with no model labels | N |
| `scripts/classify_questions.py` | Order-randomised, hashed, batched classifier calls | RO2, RO3 | question table, `prompts/classify_competency_v2.md` | classifier labels | N |
| `scripts/eval_classifier.py` | Accuracy, macro-F1, kappa, and confusion matrix vs human labels | RO2, RO3 | human labels + classifier labels | `classifier_eval.json`, confusion CSV | N |
| `src/qgen/humaneval/competency_labeler.html` | Standalone browser page for human competency labelling | RO2, RO3 | embedded questions | downloaded human-label CSV | N |
| `scripts/export_competency_labeler.py` | Embed blinded questions into the labelling page | RO2, RO3 | pilot outputs or question CSV, frozen pairs | `data/annotations/competency_labeler.html` | N |
| `src/qgen/prompts/baseline.py` | Load and render the recorded baseline prompts; check question count and word limit | RO3 | prompt file, cleaned CV/JD, N | chat messages | N |
| `src/qgen/pipeline/baseline.py` | `BaselineGenerator.generate(pair, arm, repeat_id)` for both baseline arms | RO3 | cleaned pair texts, baseline configs, `LLMClient` | `QuestionSet` | N |
| `src/qgen/prompting/gap_prompt.py` | Build compact treatment, nogap, nobudget, and instructed pool prompts | RO1, RO2 | profiles, gap matrix, pool variant, requested counts | chat messages and prompt hash | N |
| `src/qgen/generation/pool.py` | Generate a candidate pool, validate JSON and quotas, regenerate only short dimensions | RO1, RO2 | profiles or cleaned texts, `generation_common.yaml`, `treatment.yaml`, `LLMClient` | `CandidatePool`, token estimate, `pool_shortfalls.jsonl` | N |
| `src/qgen/diversity/budget.py` | Validate competency quotas, group pool candidates, fill N slots, and log shortfalls | RO2 | labelled pool, `configs/treatment.yaml`, optional regenerator | per-dimension lists, selected questions, compliance report, `budget_shortfall` logs | N |
| `src/qgen/diversity/redundancy.py` | Cache filter-model embeddings, compute pairwise cosine, and reject candidates above a fixed or adaptive threshold | RO2, RO4 | questions, `configs/thresholds.yaml`, `embeddings.filter_model` | kept/rejected questions and similarity decisions | Y |
| `src/qgen/diversity/calibration.py` | Sample same-dimension calibration pairs, import labels, and fit thresholds | RO2, RO4 | development pools, human labels, `configs/redundancy.yaml` | blinded packets, fitted thresholds, kappa, precision/recall table | N |
| `src/qgen/diversity/mmr.py` | Maximal Marginal Relevance score and candidate priority weights | RO2, RO4 | relevance, max similarity, lambda, weights | MMR score | Y |
| `src/qgen/diversity/select.py` | `Selector` interface: greedy budget fill, plain MMR, and competency-weighted MMR | RO2, RO4 | labelled pool, embeddings, budget, `configs/treatment.yaml` | N selected questions and a per-question selection log | Y |
| `src/qgen/diversity/tune.py` | Offline selector grid, automatic composite, shortlist, and judge composite | RO2, RO4 | cached dev pools, `embeddings.filter_model`, judge scores | shortlist and winner | N |
| `scripts/tune_selection.py` | Tune selectors on cached development pools; judge shortlist after approval | RO2, RO4 | `--split dev`, optional `--live --approved` | `experiments/<run_id>/tune_selection.json`, winners in `treatment.yaml` after judging | N |
| `src/qgen/generation/dev_pools.py` | Dry-run or approved live generation of development pools | RO2 | frozen dev pairs, cached profiles, pool generator | `data/processed/pools/<variant>/`, dry-run estimate | N |
| `scripts/make_redundancy_calibration.py` | Estimate or generate dev pools, then export a blinded calibration task | RO2, RO4 | `--split dev`, optional `--live --approved` | calibration sample and 50-row A/B CSVs | N |
| `scripts/import_redundancy_labels.py` | Validate completed redundancy packets | RO2, RO4 | annotator CSVs | `labels.parquet`, agreed labels | N |
| `scripts/fit_thresholds.py` | Fit global and adaptive tau from labelled calibration pairs | RO2, RO4 | adjudicated labels + sample scores | `configs/thresholds.yaml` | N |
| `src/qgen/pipeline/pilot_baseline.py` | Phase 1.2 baseline runner, dry-run estimates, and calibration report | RO3 | frozen pairs, pilot config, draft classifier and judge prompts | baseline question sets, calibration report | N |
| `scripts/run_baseline.py` | CLI for baseline generation on a split | RO3 | `--split`, `--limit`, `--pairs-file`, `--arm`, `--repeat-id`, `--seed`, `--run-name`, `--dry-run` | `experiments/<run_id>/question_sets.jsonl` | N |
| `src/qgen/pipeline/treatment.py` | Profiles, gap matrix, pool, budget, filter, and selection for one arm | RO1-RO4 | pair, arm config, cached profiles, `LLMClient` | `TreatmentQuestionSet` with provenance | N |
| `scripts/run_treatment.py` | CLI for treatment generation; dry-run by default | RO1-RO4 | `--arm`, `--split`, `--limit`, `--repeat-id`, `--dry-run`, `--run-name` | `experiments/<run_id>/question_sets.jsonl` | N |
| `src/qgen/pipeline/treatment_freeze.py` | Hash treatment_v1 configs, arm files, and prompts | RO3 | `configs/treatment_v1.yaml`, arms, prompts | `configs/treatment_v1.freeze.json` | N |
| `scripts/freeze_treatment_v1.py` | Write the Phase 2.8 spec freeze | RO3 | optional live pilot run id | `configs/treatment_v1.freeze.json` | N |
| `scripts/analyze_nondeterminism.py` | Per-metric mean, SD and ICC across repeats; exact and cosine set-overlap; coefficient of variation of question count and length | RO3, RO4 | repeat question sets, optional metric files, `embeddings.eval_model` | `experiments/<run_id>/analysis/nondeterminism.csv`, five-line summary | N |
| `scripts/calibrate_pilot.py` | Phase 1.2 pilot calibration on dev pairs | RO3 | `configs/pilot_baseline.yaml` | `docs/pilot_baseline.md` | N |
| `scripts/pilot_p0.py` | Phase 0 cost-logger pilot on ≤10 dev pairs; dry-run by default | RO3 | frozen dev pairs, draft and classifier prompts | `experiments/<run_id>/` snapshot, logs, metrics | N |
| `src/qgen/evaluation/baseline_freeze.py` | Hash and verify the Phase 1 baseline prompts, configs, split manifest, live run outputs, and metric/scorer git blobs. Uses the standard library only. | RO3 | freeze inputs listed in `experiments/BASELINE_FREEZE.json` | freeze file or mismatch error | N |
| `scripts/freeze_baseline.py` | Write `experiments/BASELINE_FREEZE.json` | RO3 | prompts, configs, live p1 runs | `experiments/BASELINE_FREEZE.json` | N |
| `scripts/verify_baseline_freeze.py` | Recompute freeze hashes and fail on any mismatch. Standard library only, so CI can run it without installing NumPy. | RO3 | `experiments/BASELINE_FREEZE.json` | exit 0 or 2 | N |
| `src/qgen/profiling/schema.py` | Pydantic models and strict JSON schemas for CV and JD profiles | RO1 | LLM JSON or cached profile files | `CandidateProfile`, `JobProfile` | N |
| `src/qgen/profiling/cv_profile.py` | One extraction-role LLM call per CV; cache by document hash | RO1 | anonymised CV text, `prompts/profile_cv_v1.md` | `data/processed/profiles/cv/<cv_id>.json` | N |
| `src/qgen/profiling/jd_profile.py` | Chosen extractor proposes JD requirements; one LLM call structures them and may add only verbatim misses | RO1 | JD text, extractor spans, `prompts/profile_jd_v1.md` | `data/processed/profiles/jd/<jd_id>.json` | N |
| `scripts/build_profiles.py` | Dry-run or live profile extraction for unique dev+test documents; 30-CV spot-check export | RO1 | frozen pairs, sidecar texts, profiling config | profiles, `profile_report.json`, spot-check files | N |
| `src/qgen/profiling/spotcheck.py` | Attach cached CV profiles to the seeded 30-CV sample and render the review page | RO1 | spot-check JSONL, cached CV profiles | `data/annotations/cv_profile_spotcheck.html` | N |
| `src/qgen/profiling/cv_spotcheck.html` | Manual side-by-side CV versus profile review page with OK/Not OK fields and CSV download | RO1 | embedded sample JSON | downloaded checklist CSV | N |
| `scripts/export_cv_spotcheck.py` | Rebuild the 30-CV review page from a sample JSONL and the profile cache | RO1 | sample JSONL, cached profiles | `data/annotations/cv_profile_spotcheck.html` | N |
| `src/qgen/gap/base.py` | Shared `GapComputer` interface, gap input, sentence evidence helper, TBD checks | RO1, RO4 | pair texts and requirements | typed gap inputs | N |
| `src/qgen/gap/matrix.py` | `GapMatrix` pydantic model, score-to-label helper, parquet export | RO1 | labelled rows | `GapMatrix` or parquet | N |
| `src/qgen/gap/lexical.py` | TF-IDF or BM25 gap labels and CV-sentence evidence | RO1, RO4 | CV text, requirements, `configs/gap.yaml` | lexical `GapMatrix` | N |
| `src/qgen/gap/embedding.py` | Sentence-embedding gap labels using the filter encoder | RO1, RO4 | CV text, requirements, encoder | embedding `GapMatrix` | N |
| `src/qgen/gap/llm_gap.py` | One structured LLM call per pair; cache key includes pair id and prompt hash | RO1, RO4 | requirements, compact CV, `prompts/gap_llm_v1.md` | LLM `GapMatrix` | N |
| `src/qgen/gap/hybrid.py` | Lexical labels outside the uncertainty band; LLM only inside the band; records per-row decider and LLM-call share | RO1, RO4 | lexical scores, band, LLM | hybrid `GapMatrix` | Y |
| `src/qgen/gap/eval_gold.py` | Dev-gold metrics, pair bootstrap, ≤30-cell grid, and preregistered method selection | RO1, RO4 | gold labels, predicted matrices, `configs/gap.yaml` | per-class P/R/F1, macro-F1, GAP recall, kappa, confusion, CIs | N |
| `src/qgen/gap/eval_jobfit.py` | JobFit validation fit-score check; refuses the test split | RO1, RO4 | gap matrices, JobFit val labels, PP-5 ceiling | Spearman, MAE, CV bootstrap, optional fitted weights | N |
| `src/qgen/gap/eval_run.py` | Dry-run or live Phase 2.3 evaluation; caches JD spans | RO1, RO4 | gold-dev pairs, JobFit val, extractor, gap methods | `experiments/<ts>-p2-gapdev`, `experiments/<ts>-p2-jobfit-dev` | N |
| `scripts/eval_gap.py` | CLI for Phase 2.3; dry-run by default; refuses `--split test` | RO1, RO4 | `--split`, `--methods`, `--live`, `--max-tokens` | estimate tables or live metric tables | N |

## Data contracts

Question and evaluation schemas remain TBD. Phase 2.1 defines the profile contracts. Phase 2.2 defines the gap contract. Phase 0.1 defines the cost-logging contracts:

**GapMatrix** (in memory or parquet): `pair_id, method, llm_call_share, prompt_hash, rows[]`. Each row is `pair_id, requirement_id, requirement_text, label, score, evidence, method, decided_by`. `label` is `STRENGTH|PARTIAL|GAP`. `score` is in `[0, 1]`. `evidence` is a CV snippet. `decided_by` is `lexical|embedding|llm`. Hybrid `llm_call_share` is the fraction of requirements sent to the LLM.

**CandidateProfile** (`data/processed/profiles/cv/<cv_id>.json`): `cv_id, doc_hash, prompt_hash, skills[], experience[], education[], responsibilities[], domain, seniority, soft_skills[]`. Each skill is `name, category, level, years`. Each experience row is `title, organisation, start, end, years, responsibilities[]`. `seniority` is `intern|junior|mid|senior|lead|unknown`. The LLM returns the content fields; the writer adds the identifiers.

**JobProfile** (`data/processed/profiles/jd/<jd_id>.json`): `jd_id, doc_hash, prompt_hash, extractor, role, domain, seniority, requirements[]`. Each requirement is `requirement_id, text, type, priority, min_years, level, llm_added, jd_start, jd_end`. `type` is `SKILL|KNOWLEDGE|RESPONSIBILITY|OTHER`. `priority` is `must|nice`. `llm_added` is true only when the LLM supplied a requirement the extractor missed and the text appears verbatim in the JD.

**ProfileReport** (`experiments/<run_id>/profile_report.json`): `run_id, live, max_tokens, n_pairs, n_cv, n_jd, extractor, prompt hashes, schema-valid counts and rates, retries, cache_hits, mean requirements per JD, must/nice share, llm_added share, tokens, cost_usd, failures, spotcheck`. Dry-run rates and shares stay null.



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

Processed Djinni contracts (Phase 0.3):

**ProcessedCV** (`data/processed/djinni_cvs.parquet`): `id, cv_text, primary_keyword, experience_years, english_level, n_chars, source_id, cv_id, cv_text_full, cv_text_llm, text_lexical, keyword_consistency_flag, seniority, n_tokens, truncated`. `cv_text_llm` is the scrubbed CV truncated to `truncation.cv_max_tokens`.

**ProcessedJD** (`data/processed/djinni_jds.parquet`): `id, jd_text, primary_keyword, experience_years, n_chars, source_id, jd_id, jd_text_llm, text_lexical, responsibilities, requirements, nice_to_have, benefits, company_blurb, other, n_tokens, truncated`. `jd_text_llm` excludes benefits and company boilerplate and is truncated to `truncation.jd_max_tokens`. Company name is redacted in the text and is not stored as a column.

**StepBReport** (`data/processed/step_b_report.json`): approved Step B config, kept and dropped counts, and frozen-document exceptions.

**CleaningReport** (`data/processed/cleaning_report.json`): seed, filter parameters, raw/kept/dropped counts per table.

**PiiAuditSample** (`data/processed/pii_audit_sample.jsonl`): 50 seeded records (`kind, id, source_id, primary_keyword, text`) for manual review.

**DjinniCVInspectReport** (`data/interim/djinni_cv_inspect.json`): raw row counts, nulls, length and token quantiles, keyword/experience/English/`CV_lang` distributions, duplicate counts, a seeded language-detect sample, and anonymised short/long examples. Step A writes this report only.

Step B writes the processed CV llm-text columns after `step_b.approved` is true.

**DjinniJDInspectReport** (`data/interim/djinni_jd_inspect.json`): raw schema, nulls, length and token quantiles, keyword/experience/English distributions, duplicate and repost counts, markup counts, heading-pattern frequencies, leftover non-IT/non-English counts, and 15 anonymised examples. Step A writes this report only.

Step B writes the processed JD section and llm-text columns after `step_b.approved` is true.

**AliasCandidateRow** (`data/interim/alias_candidates.csv`): `canonical, variant, count, source, approved`. `approved` stays blank until manual review.

**SkillAliases** (`configs/skill_aliases.yaml`): `aliases` maps an approved variant to its canonical form. Unapproved candidates are excluded.

**ProcessedSkillSpanSentence** (`data/processed/skillspan_{train,dev,test}.jsonl`): `id, split, source, idx, tokens, text, spans`. Each span is `{start, end, text, type}` with `type` in `{SKILL, KNOWLEDGE}`. `start`/`end` are character offsets in `text`. Detokenisation joins tokens with a single ASCII space.

**SkillSpanLexicon** (`data/processed/skillspan_lexicon.json`): normalised train span → `{type, count, skill_count, knowledge_count}`. Built from train only.

**SkillSpanManifest** (`data/processed/skillspan.manifest.json`): input hashes, config hash, git commit, step counts, output hashes.

**ProcessedJobFitPair** (`data/processed/jobfit_pairs.parquet`): `pair_id, cv_id, job_id, split, cv_text, job_text`, plus original and 0–1 copies of `skills_match`, `experience_level_match`, `responsibilities_overlap`, `soft_skills_match`, and `overall_fit`. Second-rater copies use the `_r2` suffix and are null when `is_double_rated` is false. `is_tfidf_nearest_pair` is null because the release does not store a per-pair sampling flag. `cv_id` is the bootstrap grouping key and is a SHA-256 prefix of the official relative path. Official split membership is unchanged. Processed text is regex-scrubbed, and CV heading names and job front-matter companies are redacted.

**JobFitAgreement** (`data/processed/jobfit_agreement.json`): Spearman correlation, quadratic weighted kappa, exact agreement, and mean absolute error on the 300 double-rated pairs, per stored dimension. These figures are the ceiling for later methods scored against the primary JobFit labels.

**JobFitManifest** (`data/processed/jobfit.manifest.json`): input hashes, config hash, git commit, step counts, output hashes, and the PII-scan summary. The manifest does not hash itself.

**PreprocessingFreeze** (`data/processed/PREPROCESSING_FREEZE.json`): SHA-256 of each processed artefact. Later scripts must verify these hashes and fail on mismatch.

**PreprocessingQA** (`data/interim/preprocessing_qa.json`): funnel, distributions, PII scan, leakage, token preview, reproducibility, and gate checks.

**PairRecord** (`data/splits/pairs.parquet`): `pair_id, cv_id, jd_id, cv_keyword, jd_keyword, primary_keyword, tier, similarity, cv_text, jd_text, group_id, split, gold, double_annotated, human_eval`. `pair_id` is `{cv_id}__{jd_id}`. `tier` is `strong`, `partial`, or `weak`. `split` is `dev` or `test`. This frozen table is not rewritten by Step B.

**PairLlmTexts** (`data/splits/pair_llm_texts.parquet`): `pair_id, cv_text_llm, jd_text_llm` for the same 300 frozen pairs. `data/splits/pair_llm_texts.manifest.json` stores `n_pairs, pair_ids_sha256, sidecar_sha256, frozen_pairs_sha256`. `load_pairs_with_llm_texts` joins the sidecar onto the frozen pairs.

**SplitManifest** (`data/splits/manifest.json`): `seed, embedding_model, n_pairs, pair_ids_sha256, pairs`. Each pair record stores ids, keywords, tier, split, similarity, and the gold/human-eval flags. `pair_ids_sha256` is SHA-256 over the sorted pair ids, one id per line.

**Repeat20** (`data/splits/repeat20.json`): `name, split, seed, n_pairs, stratified_by, repeat_ids, base_seed, seed_rule, pair_ids, pair_ids_sha256, pairs`. Each pair record stores `pair_id, tier, primary_keyword, split`. The SHA-256 of this file is recorded in `data/splits/manifest_notes.json`. The frozen `manifest.json` is not rewritten.

**Nondeterminism** (`experiments/<run_id>/analysis/nondeterminism.csv`): `section, arm, metric, pair_id, repeat_a, repeat_b, tau, statistic, value, n, status`. Metric rows stay `TBD` until Phase 1.5 metrics exist. Cosine overlap uses `embeddings.eval_model`.

**Span** (in memory and `predictions.jsonl`): `text, start, end, type` with `type` in `{SKILL, KNOWLEDGE}` and `text == sentence[start:end]`.

**SkillSpanPrediction** (`experiments/<run_id>/predictions.jsonl`): `id, text, gold, pred`.

**SkillSpanMetrics** (`experiments/<run_id>/metrics.csv`): `match, label, precision, recall, f1, ci_low, ci_high`. `match` is `strict`, `relaxed`, or `token`. `label` is `overall`, `SKILL`, or `KNOWLEDGE`.

**GapAnnotationPacket** (`data/annotations/packets/{annotator}_batchNN.{jsonl,csv}`): `pair_id, requirement_id, requirement_text, cv_text, label, evidence_span, added_by_annotator`. `label` is blank on export and later `STRENGTH`, `PARTIAL`, or `GAP`. Packets omit tier, split, extractor name, and any model prediction.

**GapRequirement** (`data/annotations/gap_requirements.jsonl`, internal): `pair_id, requirement_id, requirement_text, jd_start, jd_end, jd_text_check`. This file is not given to annotators.

**GapLabel** (`data/annotations/gap_labels.parquet`): long format `annotator_id, pair_id, requirement_id, label, evidence`.

**GapAgreement** (`data/annotations/gap_agreement.json`): `annotator_a, annotator_b, n_double, percent_agreement, cohens_kappa, confusion_matrix, n_disagreements`. Disagreements are listed in `gap_adjudication.csv`.

**CompetencyValidationQuestion** (`data/annotations/competency_validation_questions.csv`): `question_id, pair_id, question_text, jd_text, human_competency`. Model labels are not written to this file. The browser labelling page downloads the same fields plus `annotator_id`.

**ClassifierScore** (`data/annotations/classifier_eval.json`): `n, accuracy, macro_f1, cohens_kappa, confusion_matrix`. The full-set record also stores `per_class`, `bootstrap_ci_pairs`, `subsets`, `human_labels`, `predicted`, `prediction_sources`, `prompt_file_hash`, and `annotator_id`.

### Metric definitions (Phase 0.7)

These definitions live only in `src/qgen/evaluation/metrics.py`.

- **Relevance (human, primary).** Mean of per-question Likert scores on a 1–5 scale for how well the question fits the candidate and job.
- **Relevance (automatic, supporting).** Mean cosine similarity between each question embedding and a profile or requirement embedding. *Cosine similarity* is the cosine of the angle between two vectors; 1 means the same direction.
- **Competency coverage.** Three scores over the five dimensions `technical`, `behavioural`, `situational`, `cultural_motivational`, `role_specific`: (a) the fraction of dimensions with at least one question; (b) L1 deviation from the target budget, `sum_i |count_i - target_i|`; (c) normalised Shannon entropy of the competency mix, `H / log(5)`. *Shannon entropy* is high when questions are spread across dimensions.
- **Redundancy rate.** Share of unordered question pairs in a set whose cosine similarity is at least a stated threshold. Reported at several thresholds in `configs/competencies.yaml`, including `independent_threshold`, plus mean pairwise similarity. Evaluation embeddings must use `embeddings.eval_model` (`BAAI/bge-large-en-v1.5`), which differs from the treatment filter model.
- **Overall preference.** Blind pairwise choice among baseline, treatment, and tie. Win rate is reported excluding ties and including ties, where a tie counts as 0.5.

Statistics in `src/qgen/evaluation/stats.py`: paired t-test or Wilcoxon signed-rank; Cohen's d or rank-biserial r; seeded bootstrap 95% CIs with at least 10,000 draws; Holm-Bonferroni across the primary metrics.

`CandidateProfile`, `JobProfile`, and `GapMatrix` are defined above. `EvaluationRecord` remains TBD. `QuestionSet` is defined under Variants.

**CompetencyBudget** (`src/qgen/diversity/budget.py`): `quotas, n_questions, dimensions, shortfall_order`. `quotas` maps each of `technical`, `behavioural`, `situational`, `cultural_motivational`, and `role_specific` to a non-negative integer. Those integers must sum to `generation_common.n_questions`. `shortfall_order` is `[regenerate, borrow]`.

**BudgetQuestion**: `question_id, text, dimension, score, pool_index, assigned_dimension, borrowed, regenerated`. `dimension` is the original competency label. `assigned_dimension` is the budget slot the question fills, which can differ after a borrow.

**BudgetFill**: `selected, leftovers, shortfalls, report, allocated`. The compliance `report` stores `n_questions, n_selected, quotas, assigned_counts, original_dimension_counts, shortfalls, l1_deviation, borrowed, regenerated, compliant, budget_shortfall_events`.

**PoolQuestion**: `text, dimension`. `dimension` is one of the five competency names, or null for the instructed pool variant.

**CandidatePool** (`experiments/<run_id>/` in later runs): `pair_id, variant, repeat_id, questions[], requested, counts, shortfalls, prompt_hash, max_tokens, status, error, attempts, usage`. `variant` is `full|nogap|nobudget|instructed`. A *candidate pool* is a larger set of questions than the final N-question interview set.

**SelectionLogRow**: `question_id, text, dimension, pool_index, relevance, weight, max_similarity, score, selected, reason`. `reason` is `quota_fill`, `quota_full`, `mmr_select`, `lower_mmr`, or `not_reached`.

**SelectionResult**: `selected, log, selector, lambda_, weight_set, enforce_budget`.

**TreatmentQuestionSet**: `pair_id, arm, repeat_id, questions, dimensions, provenance, usage, status, error, latency_s, seed`. `provenance` stores cached-profile use, the gap matrix, the candidate pool, accepted and rejected questions with reasons, filter rejection rates, budget allocation, and the selection log.

**RedundancyThresholds** (`configs/thresholds.yaml`): `status, global_tau, adaptive, shrinkage_k, source_hash, n_labels, n_double, kappa`. `adaptive` maps each competency dimension to a shrunk threshold. Values stay TBD until `scripts/fit_thresholds.py` writes them.

**RedundancyCalibrationItem**: human packets expose only `item_id, question_a, question_b, label`. The internal sample also stores `cosine, dimension, band`. Allowed labels are `redundant` and `not_redundant`.

**BaselineSummary** (`experiments/<run_id>/analysis/summary.json`): `run_id, source_runs, bootstrap_draws, bootstrap_seed, hypothesis_tests, metrics, failure_counts, cost_totals, nondeterminism, nondeterminism_source, notes`. Each `metrics` row is `scope, group, metric, comparison, n_pairs, mean, sd, median, iqr, ci_low, ci_high, n_bootstrap`. Missing metric values are stored as `null` in JSON and `TBD` in `analysis/tables/baseline_summary.csv`.

## Config reference

### `configs/models.yaml`

| key | default | controls |
|---|---|---|
| `generation.provider` | `openai` | Provider used for question generation |
| `generation.model` | `gpt-6-luna` | Pinned generation model name |
| `generation.temperature` | `1.0` | Sampling temperature for generation |
| `generation.max_tokens` | `559` | Max output tokens per generation call |
| `generation.seed` | `42` | Seed passed to the provider when supported |
| `generation.reasoning_effort` | `none` | Luna Chat Completions pin; default `medium` would add hidden reasoning tokens |
| `extraction.provider` | `openai` | Provider for profile extraction |
| `extraction.model` | `gpt-6-luna` | Pinned extraction model |
| `extraction.temperature` | `0.0` | Extraction temperature |
| `extraction.max_tokens` | `TBD` | Left unset so the Phase 1 freeze hash of `models.yaml` stays unchanged. Phase 2 reads `configs/extraction.yaml` `llm_max_tokens`. |
| `extraction.reasoning_effort` | `none` | Required if extraction later uses Chat Completions function calling |
| `judge.provider` | `glm` | Provider for LLM judging |
| `judge.model` | `glm-5.3-flash` | Pinned judge model (must differ from the generator) |
| `judge.temperature` | `0.0` | Judge sampling temperature |
| `judge.top_p` | `0.95` | GLM recommended nucleus-sampling cutoff |
| `judge.max_tokens` | `782` | Max output tokens for judging, including billed thinking tokens |
| `judge.reasoning_effort` | `low` | Cost-control pin; vendor default is `max` |
| `classifier.provider` | `glm` | Provider for competency classification |
| `classifier.model` | `glm-5.3-flash` | Pinned classifier model |
| `classifier.temperature` | `0.0` | Classifier sampling temperature |
| `classifier.top_p` | `0.95` | GLM recommended nucleus-sampling cutoff |
| `classifier.max_tokens` | `810` | Max output tokens for classification, including billed thinking tokens |
| `classifier.reasoning_effort` | `low` | Same pin as the judge |
| `providers.openai.base_url` | `null` | `null` means the official OpenAI SDK endpoint |
| `providers.openai.api_key_env` | `OPENAI_API_KEY` | Environment variable holding the OpenAI key |
| `providers.openai.structured_output` | `json_schema` | OpenAI Chat Completions JSON schema mode |
| `providers.glm.base_url` | `https://api.z.ai/api/paas/v4` | OpenAI-compatible Z.AI base URL |
| `providers.glm.api_key_env` | `ZAI_API_KEY` | Environment variable holding the Z.AI key |
| `providers.glm.structured_output` | `json_object` | Z.AI JSON mode; local schema validation still runs |
| `providers.glm.thinking` | `enabled` | GLM-5.3-Flash thinking cannot be disabled |
| `embeddings.filter_model` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model for pairing and the later treatment redundancy filter |
| `embeddings.eval_model` | `BAAI/bge-large-en-v1.5` | Different embedding model used only for evaluation |

Role `gap` is accepted by the wrapper and reuses the `extraction` settings, because rule 08 lists gap as an OpenAI LLM step and `models.yaml` has no separate gap block.

### `configs/pricing.yaml`

Prices retrieved 2026-12-22 from the official model/pricing pages.

| model | input_per_1m | cached_input_per_1m | output_per_1m | source_url |
|---|---|---|---|---|
| `gpt-6-luna` | `0.10` | `0.01` | `0.50` | `https://developers.openai.com/api/docs/models/gpt-6-luna` |
| `glm-5.3-flash` | `0.15` | `0.03` | `0.50` | `https://docs.z.ai/guides/overview/pricing` |

| key | default | controls |
|---|---|---|
| `<model>.input_per_1m` | see table | USD per 1M uncached input tokens |
| `<model>.cached_input_per_1m` | see table | USD per 1M provider-cached input tokens |
| `<model>.output_per_1m` | see table | USD per 1M output tokens, including GLM thinking tokens |
| `<model>.currency` | `USD` | Currency label |
| `<model>.source_url` | see table | Official pricing page used |
| `<model>.retrieved_on` | `2026-12-22` | Date the prices were copied |

### `configs/budget.yaml`

| key | default | controls |
|---|---|---|
| `currency` | `USD` | Currency of all caps |
| `per_run_cap` | `5` | Hard USD ceiling for one run |
| `phase_caps.p0` | `5` | Hard USD ceiling for Phase 0 |
| `phase_caps.p1` … `p3` | `10` | Hard USD ceiling for Phases 1–3 |
| `retry_cap` | `2` | Max structured-output retries after the first attempt |

### `configs/data.yaml`

| key | default | controls |
|---|---|---|
| `seed` | `42` | Global split/sampling seed |
| `djinni.min_cv_chars` | `300` | Drop CVs shorter than this |
| `djinni.it_keywords` | 35 approved values | Primary Keyword values treated as IT roles |
| `djinni.anonymise` | `true` | Strip personal identifiers before processed data |
| `pairs.total` | `300` | Total CV–JD pairs |
| `pairs.per_tier` | `100` | Pairs per strong/partial/weak tier |
| `pairs.dev` | `100` | Dev split size |
| `pairs.test` | `200` | Test split size |
| `pairs.candidate_cvs_per_keyword` | `24` | CV candidates embedded per shared keyword |
| `pairs.candidate_jds_per_keyword` | `40` | JD candidates embedded per keyword |
| `pairs.strong_quantile` | `0.67` | Same-keyword similarity quantile for the strong tier |
| `pairs.partial_low_quantile` | `0.33` | Same-keyword similarity quantile for the partial-tier floor |
| `gold.n_pairs` | `100` | Gap gold-set size |
| `gold.from_dev` | `40` | Gold pairs drawn from dev |
| `gold.from_test` | `60` | Gold pairs drawn from test |
| `gold.double_annotated` | `30` | Gold pairs labelled twice for agreement |
| `human_eval.n_pairs` | `50` | Blind human-evaluation subset size |

### `configs/prep.yaml`

Step B caps were approved and applied on 2026-12-23.

| key | default | controls |
|---|---|---|
| `seed` | `42` | Seed for language detection and MinHash |
| `language.expected` | `en` | Language kept by a later filter |
| `language.min_confidence` | `0.70` | Minimum detector confidence |
| `text.min_cv_chars` | `300` | Minimum CV length, aligned with `data.yaml` |
| `text.max_cv_chars` | `TBD` | Optional CV length cap |
| `text.min_jd_chars` | `TBD` | Optional JD minimum length |
| `text.max_jd_chars` | `TBD` | Optional JD length cap |
| `near_dup.method` | `tfidf` | `tfidf` cosine or `minhash` |
| `near_dup.threshold` | `0.90` | Starting near-duplicate threshold; not tuned on results |
| `near_dup.shingle_size` | `3` | Token shingle width for MinHash |
| `near_dup.minhash_permutations` | `64` | MinHash signature length |
| `truncation.cv_max_tokens` | `1024` | CV llm-text truncation cap |
| `truncation.jd_max_tokens` | `1536` | JD llm-text truncation cap |
| `step_b.approved` | `true` | Allows Djinni Step B to rewrite processed CV and JD tables |
| `step_b.cv_near_dup_threshold` | `0.85` | CV near-duplicate Jaccard threshold |
| `step_b.jd_near_dup_threshold` | `0.92` | JD near-duplicate Jaccard threshold |
| `step_b.jd_boilerplate_sections` | `[benefits, company_blurb]` | JD sections excluded from `jd_text_llm` |
| `step_b.jd_repost_rule` | `company_and_title` | Collapse JD reposts with the same company and title |
| `step_b.preserve_frozen_pairs` | `true` | Keep frozen CV and JD ids even if a Step B filter would drop them |
| `aliases` | skill alias map | Legacy starter map; approved aliases now live in `configs/skill_aliases.yaml` |
| `pii.spacy_model` | `en_core_web_sm` | spaCy model used for PERSON → `[NAME]` |
| `pii.use_spacy` | `false` | Whether Step B applies spaCy PERSON redaction |

### `configs/skill_aliases.yaml`

| key | default | controls |
|---|---|---|
| `source_candidates` | `data/interim/alias_candidates.csv` | Review file used to approve aliases |
| `aliases` | `{}` until approval | Variant → canonical map used only in lexical matching |

### `configs/generation_common.yaml`

| key | default | controls |
|---|---|---|
| `model` | `gpt-6-luna` | Shared generation model |
| `reasoning_effort` | `none` | Shared generation reasoning effort; chosen in the Phase 1.2 pilot |
| `temperature` | `1.0` | Shared generation temperature |
| `max_tokens` | `559` | Shared generation output cap; chosen in the Phase 1.2 pilot |
| `n_questions` | `10` | Shared N for every baseline arm |
| `max_words_per_question` | `40` | Per-question word limit stated by both baseline prompts |
| `seed_policy.base_seed` | `42` | Base seed |
| `seed_policy.rule` | `base_seed_plus_repeat_id` | Provider seed is `base_seed + repeat_id` |
| `max_retries` | `2` | Retries after a failed baseline generation |
| `arms.baseline_naive.prompt` | `prompts/baseline_v1.md` | Secondary baseline prompt |
| `arms.baseline_naive.prompt_sha256` | `9f72b99796de3f0d1933622cb950565c15678de839b059b8883f23dd5dd41c83` | SHA-256 of the naive baseline prompt body |
| `arms.baseline_naive.role` | `secondary` | Comparator role of the naive baseline |
| `arms.baseline_instructed.prompt` | `prompts/baseline_instructed_v1.md` | Primary baseline prompt |
| `arms.baseline_instructed.prompt_sha256` | `8b233202594fab72ea5de98543b691275d5f59f564b9be048dc65d9977b8aa62` | SHA-256 of the instructed baseline prompt body |
| `arms.baseline_instructed.role` | `primary` | Comparator role of the instructed baseline |
| `cv_field` | `cv_text_llm` | Cleaned CV column inserted at `{cv_text_llm}` |
| `jd_field` | `jd_text_llm` | Cleaned JD column inserted at `{jd_text_llm}` |

### `configs/treatment.yaml`

| key | default | controls |
|---|---|---|
| `generation_common` | `configs/generation_common.yaml` | Shared model, effort, temperature, N, and word limit |
| `competencies` | `configs/competencies.yaml` | Source of the five dimension quotas |
| `alpha` | `2` | Pool multiplier. Budgeted M per dimension is `alpha * quota` |
| `max_regen` | `2` | Maximum regeneration calls after the first pool call |
| `budget_shortfall.order` | `[regenerate, borrow]` | Final-set shortfall order: regenerate the short dimension, then borrow a leftover |
| `pool_variants.full` | gap-aware, budgeted | Treatment pool prompt `prompts/treatment_pool_v1.md` |
| `pool_variants.nogap` | budget only | Generic prompt `prompts/treatment_nogap_v1.md` |
| `pool_variants.nobudget` | gap-aware, no quotas | Same treatment prompt, no dimension counts |
| `pool_variants.instructed` | raw documents | Frozen `prompts/baseline_instructed_v1.md` asking for M questions |
| `selection.selector` | `TBD` | Chosen selector after judged development tuning |
| `selection.lambda` | `TBD` | MMR trade-off; higher values favour relevance |
| `selection.weight_set` | `TBD` | Named priority-weight set for competency-weighted MMR |
| `selection.enforce_budget` | `true` | Keep competency quotas during selection |
| `selection.pool_variant` | `nogap` | Cached pool used for tuning while the gap method is unselected |
| `selection.seed` | `42` | Seed for the 40-pair judge subset |
| `selection.shortlist` | `5` | Cells kept after the automatic composite |
| `selection.judge_pairs` | `40` | Development pairs sent to the judge |
| `selection.lambda_grid` | `[0.5, 0.6, 0.7, 0.8, 0.9]` | Registered MMR lambda search |
| `selection.priority_weight_sets` | four named sets | `uniform`, `quota`, `gap_first`, `must_first` |
| `selection.composite.automatic` | relevance + coverage - redundancy - L1 | Shortlist score on `filter_model` metrics |
| `selection.composite.judge` | relevance + redundancy + coverage | Winner score after GLM judging |

### `configs/treatment_v1.yaml` and `configs/arms/*.yaml`

| key | default | controls |
|---|---|---|
| `treatment_v1.status` | `incomplete` | Test runs stay blocked until the live pilot and tuned values exist |
| `treatment_v1.pilot.arms` | `treatment_full`, `instructed_plus_filter` | Arms allowed in the Phase 2.8 development pilot |
| `arms/*.yaml` `gap_method` | arm-specific | `selected`, `lexical`, `embedding`, `llm`, or `none` |
| `arms/*.yaml` `pool_variant` | arm-specific | Pool prompt and quota mode |
| `arms/*.yaml` `filter_mode` | `adaptive` or `fixed` | Redundancy threshold mode |
| `arms/*.yaml` `selection` | arm-specific | `competency_weighted_mmr`, `mmr`, `greedy_budget`, or `first_n` |

Pool `max_tokens` is `ceil((generation_common.max_tokens / n_questions) * questions_requested_in_this_call)`. Model, reasoning effort, and temperature are not overridden.

### `configs/redundancy.yaml`

| key | default | controls |
|---|---|---|
| `filter_model_key` | `embeddings.filter_model` | Encoder used by the treatment filter |
| `mode` | `adaptive` | Default filter mode; `fixed` is the ablation |
| `shrinkage_k` | `10` | Shrinkage strength `w = n_d / (n_d + k)` toward the global tau |
| `calibration_pairs` | `300` | Internal stratified calibration sample size |
| `human_export_rows` | `50` | Human labelling rows, also capped by `annotation.yaml` |
| `double_label_rows` | `50` | Rows labelled by both annotators |
| `seed` | `42` | Calibration sample seed |
| `bootstrap_draws` | `10000` | Bootstrap draws for each tau |
| `bootstrap_seed` | `42` | Bootstrap seed |
| `cosine_bands` | `[0.50, 0.70, 0.80, 0.90]` | Hidden sampling bands |
| `pool_variant` | `nogap` | Development pool variant used while the gap method is unselected |
| `pool_split` | `dev` | Calibration split; test is refused |
| `pool_repeat_id` | `1` | Repeat id for calibration pool generation |

### `configs/thresholds.yaml`

| key | default | controls |
|---|---|---|
| `status` | `TBD` | `fitted` only after human labels are imported |
| `global_tau` | `TBD` | Max-F1 global threshold |
| `adaptive` | `TBD` | Per-dimension shrunk thresholds |
| `shrinkage_k` | `10` | Copied from `redundancy.yaml` at fit time |
| `source_hash` | `TBD` | SHA-256 of the imported label file |
| `n_labels` | `0` | Labelled calibration rows used for fitting |
| `n_double` | `0` | Double-labelled rows used for kappa |
| `kappa` | `TBD` | Cohen's kappa on the double-labelled rows |

### `configs/pilot_baseline.yaml`

| key | default | controls |
|---|---|---|
| `split` | `dev` | Pilot split; test is refused |
| `seed` | `42` | Pair-selection and generation base seed |
| `arms` | `[baseline_naive, baseline_instructed]` | Arms included in the pilot |
| `compare_pairs` | `5` | Dev pairs used at both reasoning efforts |
| `confirm_pairs` | `10` | Dev pairs used at the chosen reasoning effort |
| `compare_reasoning_efforts` | `[none, low]` | Reasoning efforts compared on the comparison pairs |
| `pilot_generation_max_tokens` | `4096` | Temporary generation output cap during the pilot |
| `selection_rule` | `parse_success_then_length_then_cost` | Predeclared rule for choosing one shared reasoning effort |
| `classifier_prompt` | `prompts/classify_competency_pilot.md` | Draft pilot classifier prompt |
| `judge_prompt` | `prompts/judge_pilot.md` | Draft pilot judge prompt |
| `classifier_batch_size` | `8` | Questions per classifier call |
| `test_pairs` | `200` | Test-pair count used for the projected cost |
| `repeat_pairs` | `20` | Repeat-pair count used for the projected cost |
| `repeat_seeds` | `3` | Repeat seeds used for the projected cost |
| `report` | `docs/pilot_baseline.md` | Calibration report path |
| `concurrency` | `4` | Concurrent baseline generation calls |
| `rate_limit_retries` | `4` | Retries after a rate-limit error |
| `rate_limit_backoff_s` | `2.0` | Initial backoff in seconds; doubles after each rate-limit error |

### `configs/baseline_v1.yaml`


| key | default | controls |
|---|---|---|
| `generation_common` | `configs/generation_common.yaml` | Shared generation settings |
| `arms.baseline_naive.prompt` | `prompts/baseline_v1.md` | Naive baseline prompt |
| `arms.baseline_instructed.prompt` | `prompts/baseline_instructed_v1.md` | Instructed baseline prompt |
| `input_columns.cv` | `cv_text_llm` | Processed cleaned CV column |
| `input_columns.jd` | `jd_text_llm` | Processed cleaned JD column |
| `split` | `test` | Split used for the baseline run |
| `repeat_plan.n_pairs` | `20` | Pairs in the repeat subset |
| `repeat_plan.n_repeats` | `3` | Repeats per selected pair |
| `repeat_plan.repeat_ids` | `[1, 2, 3]` | Repeat identifiers. Repeat 1 is the main test run. The provider seed is `base_seed + repeat_id`. |
| `repeat_plan.seed` | `42` | Seed for choosing the repeat subset |
| `repeat_plan.pairs_file` | `data/splits/repeat20.json` | Frozen list of 20 test pairs used for the nondeterminism repeats |

### `configs/baseline_v1.freeze.json` and `configs/baseline_v1.outputs.freeze.json`

| key | default | controls |
|---|---|---|
| `configs/baseline_v1.freeze.json` `sha256` | recorded file hashes | Spec freeze of prompts, generation settings, models, prices, and budget |
| `configs/baseline_v1.outputs.freeze.json` `main_runs` | Phase 1.3 live run ids | Frozen main test outputs for both baseline arms |
| `configs/baseline_v1.outputs.freeze.json` `nondeterminism_run` | `20261224-p1-nondeterminism-r123` | Frozen repeat analysis across seeds 43, 44 and 45 |
| `configs/baseline_v1.outputs.freeze.json` `dirty` | working-tree flag | Records whether the freeze was written on a dirty tree; it does not commit |
| `experiments/BASELINE_FREEZE.json` | written by `scripts/freeze_baseline.py` | SHA-256 of baseline prompts, configs, split manifest, and live main/repeat outputs; git blob hashes of `metrics.py` and the scorer |

### `configs/extraction.yaml`

| key | default | controls |
|---|---|---|
| `chosen_extractor` | `hybrid` | Extractor frozen after Phase 0.5; packet export refuses TBD |
| `allowed_extractors` | `[lexical, ner, llm, hybrid]` | Names that may later be recorded as the choice |
| `skill_model` | `jjzha/jobbert_skill_extraction` | Public SkillSpan SKILL token classifier |
| `knowledge_model` | `jjzha/jobbert_knowledge_extraction` | Public SkillSpan KNOWLEDGE token classifier |
| `hybrid_components` | `[skill_ner, knowledge_ner]` | JobBERT hybrid components. No LLM. |
| `packet_seed` | `42` | Shuffle seed for the 50-row sample and annotator packet order |
| `annotators` | `[A, B]` | Both annotators label the same sampled rows |
| `max_human_annotation_rows` | `50` | Gap-export copy of the shared human-task cap |
| `batch_size` | `50` | Maximum rows per annotator packet; must not exceed the cap |
| `annotation_split` | `dev` | Gold split sampled for the current human gap task |
| `llm_max_tokens` | `8192` | Phase 2 LLM extraction and gap-LLM output cap. Used when `models.yaml` leaves `extraction.max_tokens` as TBD. |

### `configs/annotation.yaml`

| key | default | controls |
|---|---|---|
| `max_human_annotation_rows` | `50` | Maximum rows in one human annotation packet, labelling page, or review checklist |

### `configs/profiling.yaml`

| key | default | controls |
|---|---|---|
| `prompt_cv` | `prompts/profile_cv_v1.md` | CV profile prompt |
| `prompt_jd` | `prompts/profile_jd_v1.md` | JD profile prompt |
| `spotcheck_n` | `30` | Number of CVs exported for manual review |
| `spotcheck_seed` | `42` | Seed for the spot-check sample |
| `splits` | `[dev, test]` | Frozen pair splits whose documents are profiled |

`configs/models.yaml` `extraction.max_tokens` stays `TBD` so the Phase 1 baseline freeze hash of that file is unchanged. The Phase 2 cap is `configs/extraction.yaml` `llm_max_tokens: 8192`. Live profiling and live gap evaluation refuse to start if that cap is unset. The completing live profile run used 8192 after 2414 and 4096 truncated long JDs. Full-set JD output p95 is 3468.05; `ceil(1.5 × p95) = 5203`, above the observed JD max 5093. The pin stays 8192 until gap-output length is measured, because gap calls reuse the extraction role.

### `configs/gap.yaml`

| key | default | controls |
|---|---|---|
| `lexical.variant` | `tfidf` | Lexical scorer: `tfidf` or `bm25`; tuned on dev-gold |
| `lexical.analyzer` | `word` | TF-IDF analyser |
| `lexical.ngram_min` / `ngram_max` | `1` / `2` | TF-IDF n-gram range |
| `lexical.min_df` | `1` | Minimum document frequency for TF-IDF terms |
| `lexical.strength_threshold` | `TBD` | Lexical score at or above this is STRENGTH; tuned in Phase 2.3 |
| `lexical.partial_threshold` | `TBD` | Lexical score at or above this and below strength is PARTIAL |
| `embedding.model` | `sentence-transformers/all-MiniLM-L6-v2` | Local encoder for embedding gap; same family as `embeddings.filter_model` |
| `embedding.strength_threshold` | `TBD` | Embedding STRENGTH cut-off |
| `embedding.partial_threshold` | `TBD` | Embedding PARTIAL cut-off |
| `llm.prompt` | `prompts/gap_llm_v1.md` | LLM gap prompt |
| `hybrid.band_low` | `TBD` | Lexical scores below this are not sent to the LLM as STRENGTH; scores in `[band_low, band_high)` go to the LLM |
| `hybrid.band_high` | `TBD` | Lexical scores at or above this are STRENGTH without an LLM call |
| `hybrid.partial_threshold` | `TBD` | Outside the band, scores at or above this and below `band_low` are PARTIAL; lower scores are GAP |
| `label_weights.STRENGTH` / `PARTIAL` / `GAP` | `1.0` / `0.5` / `0.0` | Default JobFit fit-score weights |
| `eval.bootstrap_draws` | `10000` | Pair or CV bootstrap draws |
| `eval.bootstrap_seed` | `42` | Bootstrap seed |
| `eval.max_grid_configs` | `30` | Phase 2.3 grid cap |
| `eval.jobfit_split` | `val` | JobFit development split; `test` is refused |
| `chosen_method` | unset until live selection | Written only after the preregistered rule is applied on dev-gold |

Production labelling refuses TBD thresholds. The hybrid band is `[band_low, band_high)`. Phase 2.3 dry-run `20261224-114619-p2-gapdev` did not write `chosen_method`.

### `configs/metrics.yaml`

| key | default | controls |
|---|---|---|
| `n_questions` | `10` | Expected questions in a valid set |
| `max_words_per_question` | `40` | Word limit used by validity checks |
| `target_budget` | technical 3, behavioural 2, situational 2, cultural_motivational 1, role_specific 2 | Target counts for L1 coverage deviation |
| `redundancy_taus` | `[0.6, 0.7, 0.8, 0.9]` | Cosine thresholds for redundancy rate |
| `eval_model_key` | `embeddings.eval_model` | Local encoder used for redundancy and automatic relevance |
| `classifier.prompt` | `prompts/classify_competency_pilot.md` | Classifier prompt |
| `classifier.batch_size` | `8` | Questions per classifier call |
| `classifier.order_seed` | `42` | Seed that randomises question order before batching |
| `classifier.temperature` | `0.0` | Classifier temperature |
| `classifier.concurrency` | `4` | Concurrent classifier calls |
| `judge.prompt` | `prompts/judge_relevance_v1.md` | Judge prompt for relevance and set redundancy |
| `judge.order_seed` | `42` | Seed that randomises question order and set order |
| `judge.temperature` | `0.0` | Judge temperature |
| `judge.concurrency` | `4` | Concurrent judge calls |
| `judge.stability_pairs_per_arm` | `20` | Sets per arm re-judged in the stability pass |
| `summary.bootstrap_draws` | `10000` | Bootstrap resamples for descriptive mean intervals |
| `summary.bootstrap_seed` | `42` | Seed for those bootstrap resamples |
| `summary.keyword_groups` | six named groups | Primary-keyword groups used in the baseline summary |

### `configs/competencies.yaml`

| key | default | controls |
|---|---|---|
| `dimensions` | five RO2 names | Allowed competency labels |
| `n_questions` | `10` | Starting set size for the competency budget. Shared generation N is `generation_common.n_questions` |
| `budget.*` | `3/2/2/1/2` | Target count per dimension; must sum to `n_questions` |
| `redundancy.eval_thresholds` | `[0.70, 0.75, 0.80, 0.85, 0.90]` | Thresholds reported by the redundancy metric |
| `redundancy.independent_threshold` | `0.75` | Extra threshold independent of the later treatment filter |
| `redundancy.treatment_fixed_threshold` | `TBD` | Treatment filter threshold; calibrated later on dev |
| `classifier.prompt` | `prompts/classify_competency_v2.md` | Hashed classifier prompt. v2 names the JSON fields `items`, `id`, and `competency`. |
| `classifier.batch_size` | `8` | Questions per classifier call |
| `classifier.seed` | `42` | Shuffle seed before batching |
| `classifier.temperature` | `0.0` | Pinned classifier temperature |
| `validation.n_pairs` | `17` | Dev pairs used to draft validation questions |
| `validation.questions_per_pair` | `6` | Draft questions per sampled pair |
| `validation.seed` | `42` | Dev-pair sample seed |
| `validation.draft_prompt` | `prompts/draft_generation.md` | Draft prompt; not the frozen baseline |
| `pilot.n_pairs` | `10` | Phase 0.8 pilot size; hard-capped at 10 |
| `pilot.questions_per_pair` | `6` | Draft questions per pilot pair |
| `pilot.seed` | `42` | Pilot pair-sample seed |
| `pilot.draft_prompt` | `prompts/draft_generation.md` | Same draft prompt as validation; not the Phase 1 baseline |

## Variants

Phase 0.5 extractor variants:

- `lexical`: train-only SkillSpan dictionary match.
- `ner`: one `NerExtractor` that loads both JobBERT heads and concatenates their spans.
- `llm`: batched `gpt-6-luna` extraction. Not run live.
- `hybrid` (recorded choice): union of `skill_ner` (`jjzha/jobbert_skill_extraction`) and `knowledge_ner` (`jjzha/jobbert_knowledge_extraction`), with same-type overlap resolution. No LLM.

Phase 1 generation arms:

- `baseline_instructed` (primary comparator): prompt `prompts/baseline_instructed_v1.md`. The same cleaned CV and JD, plus an explicit instruction to cover the five competency types, probe matches and shortfalls, and avoid repetition. No gap matrix, budget enforcement, filter, or MMR. Recorded and hashed. Not yet generated.
- `baseline_naive` (secondary comparator): prompt `prompts/baseline_v1.md`. The same cleaned CV and JD, without the competency-mix, match/shortfall, or repetition instructions. Recorded and hashed. Not yet generated.

**QuestionSet** (`BaselineGenerator.generate`): `pair_id, arm, repeat_id, questions, raw_response, usage, finish_reason, prompt_hash, config_hash, status, error, attempts, seed, failures`.

Phase 2.4 pool variants, selected in `configs/treatment.yaml`:

- `full`: gap-aware prompt with dimension quotas. Shared by later full, fixed-threshold, plain-MMR, and no-MMR arms.
- `nogap`: generic budgeted prompt without gap labels.
- `nobudget`: gap-aware prompt without dimension quotas.
- `instructed`: frozen instructed baseline prompt asking for M questions from the cleaned CV and JD.

Phase 2.7 selectors, all behind `Selector`:

- `greedy_budget`: fill each competency quota with the highest-relevance remaining questions. *Relevance* is the mean cosine similarity of a question embedding to the JD and CV embeddings.
- `mmr`: plain Maximal Marginal Relevance. *MMR* scores `lambda * relevance - (1 - lambda) * max_similarity_to_selected`, trading relevance against similarity to questions already chosen.
- `competency_weighted_mmr`: the same MMR score, with relevance multiplied by the configured dimension, gap, and requirement-priority weights.

Phase 2.8 arms are the ten rows in `docs/phase2_plan.md`, each stored as `configs/arms/<name>.yaml`.

Phase 2.2 gap-method variants, all behind `GapComputer`:

- `lexical`: TF-IDF cosine of each requirement against CV sentences.
- `embedding`: sentence-embedding cosine against CV sentences.
- `llm`: one structured call per pair.
- `hybrid` (novel): lexical decision outside `[band_low, band_high)`; one LLM call for in-band requirements only.

Treatment and generation ablation arms will be defined when the treatment pipeline is implemented in Phase 2.

## Decision log

- 2026-12-24: Record the Phase 1.4 repeat subset in `data/splits/repeat20.json` and store its SHA-256 in `data/splits/manifest_notes.json`. Alternative: edit `data/splits/manifest.json`. Reason: the frozen split manifest must stay byte-for-byte unchanged. The subset is 20 test pairs stratified by tier and `primary_keyword` with seed 42. Repeat identifiers are 1, 2 and 3, with provider seed `42 + repeat_id`. RO impact: RO3, RO4.

- 2026-12-24: Shared generation temperature is `1.0` and `reasoning_effort` is `none`. Alternative: keep `temperature=0.7`. Reason: gpt-6-luna rejected `temperature=0.7` at `reasoning_effort=low`, and the user chose temperature 1 for both arms. The pilot then chose `none` because both efforts parsed successfully and `none` was cheaper. RO impact: RO3.

- 2026-12-24: Phase 1.2 pilot compares `reasoning_effort` none and low on dev pairs only, using `configs/pilot_baseline.yaml`. Alternative: freeze `generation_common.yaml` before the pilot. Reason: the pilot chooses one shared setting for both arms. The predeclared rule is higher parse success, then fewer length finishes, then lower cost per pair, with a tie choosing `none`. RO impact: RO3. Classifier and judge prompts for this pilot are drafts marked `pilot`.

- Layout: modules live under `src/qgen/<module>`; `progress.md` and `report.md` live at repo root.
- 2026-12-21: LLM wrapper lives in `src/qgen/llm/`, matching the Phase 0 scaffold. Alternative: `src/qgen/generation/` as in the architecture rule's generic layout. Reason: the existing package path is `src/qgen/llm`. RO impact: none; all later stages still call one wrapper.
- 2026-12-21: Disk cache is stored at `.cache/llm`, not inside a single run directory. Alternative: `experiments/<run_id>/llm_cache/`. Reason: identical extraction prompts must be reusable across arms and ablations. RO impact: lower cost, same outputs.
- 2026-12-21: Dry-run output tokens are estimated as `max_tokens` (upper bound). Alternative: guess a typical completion length. Reason: budget checks must be conservative. RO impact: estimates may overstate cost; they will not understate a cap breach.
- 2026-12-21: Role `gap` aliases `extraction` settings. Alternative: add a `gap:` block to `models.yaml`. Reason: the current YAML has no gap role, and gap LLM steps use OpenAI. RO impact: gap calls will share extraction model/params unless a later change splits them.
- 2026-12-21: SkillSpan was downloaded from `https://github.com/kris927b/SkillSpan`. Alternative: wait for a user-supplied URL, or use the Hugging Face mirror `jjzha/skillspan`. Reason: the task asked for a GitHub URL that was not included; this is the official NAACL 2022 release and contains both JSON and CoNLL. RO impact: Phase 0.3 can validate extraction on the canonical files.
- 2026-12-21: Raw downloads are stored under `data/raw/{djinni_cv,djinni_jd,skillspan,jobfit_jevbench}` and chmodded read-only. Alternative: keep Hugging Face cache layouts only. Reason: loaders need a stable local tree, and the protocol requires `data/raw/` to stay immutable. RO impact: later pairing cannot silently edit sources.
- 2026-12-22: Pin OpenAI roles to `gpt-6-luna` and judge/classifier to Z.AI `glm-5.3-flash`. Alternative: keep a stronger OpenAI generator such as `gpt-6.2-sol`, or keep Kimi K3 as judge. Reason: the approved model arrangement keeps generation and judging on different providers and replaces Kimi with a lower-cost OpenAI-compatible judge. RO impact: baseline and treatment still share one generator; absolute question quality may be lower than a flagship generator; GLM scores remain secondary to human ratings.
- 2026-12-22: GLM sampling is `temperature: 1`, `top_p: 0.95`, `reasoning_effort: low`, thinking enabled. Alternative: previous judge default `temperature: 0.0`, or vendor default `reasoning_effort: max`. Reason: Z.AI recommends temperature 1 and top_p 0.95; thinking cannot be disabled; `low` limits billed thinking tokens. RO impact: judge outputs are more variable than a temperature-0 setup; the same pins are used for every judged item.
- 2026-12-22: Luna extraction/gap/generation Chat Completions calls use `reasoning_effort: none`. Alternative: vendor default `medium`. Reason: Chat Completions function calling for Luna requires `none`, and `medium` would add hidden reasoning tokens. RO impact: cost and decoding stay pinned and comparable across arms.
- 2026-12-22: GLM judge/classifier temperature changed from `1` to `0.0` at the user's request. Alternative: keep Z.AI's recommended `temperature: 1`. Reason: the user asked for temperature 0. RO impact: intended to reduce judge/classifier sampling variation; Z.AI's OpenAI-compatible docs still list temperature as `(0, 1)` and state that `temperature = 0` is not applicable, so a live call may reject or remap this pin.
- 2026-12-22: Pin 35 Djinni `Primary Keyword` values as IT roles after inspecting the raw tables and receiving user approval. Alternative: core engineering keywords only, or also include `Design` and `Support`. Reason: the approved list keeps software, QA, data, and closely related IT delivery roles while dropping sales, HR, marketing, and `Other`. RO impact: later pairing draws from 141,724 CVs and 110,091 JDs.
- 2026-12-22: Person-name redaction uses labelled, honorific, and first-line header patterns only. Alternative: redact every capitalised two-token span. Reason: a global two-token rule replaced product names such as `Spring Boot`. RO impact: some unlabelled names may remain; the 50-record audit sample is required before LLM use.
- 2026-12-22: Processed Djinni `id` is a SHA-256 prefix of the original id; `source_id` keeps the original id locally. Alternative: reuse the publisher UUID as `id`. Reason: the task asked to keep the original id only locally while exposing a processed identifier. RO impact: pairing can still join back to raw rows through `source_id`.
- 2026-12-22: Near-duplicate detection uses an in-repo TF-IDF cosine (and optional MinHash) rather than scikit-learn. Alternative: `sklearn.feature_extraction.text.TfidfVectorizer`. Reason: scikit-learn was not installed in the environment and large wheel downloads failed; numpy was already available. RO impact: cluster inspection does not depend on an extra native package.
- 2026-12-22: Truncation token caps in `configs/prep.yaml` stay TBD after length inspection. Alternative: freeze caps at the inspected p95. Reason: the task left caps TBD until distributions were inspected, and freezing them is a later decision. RO impact: later prompt builders must not assume a truncation length yet.
- 2026-12-22: Djinni CV preprocessing is split into inspect-then-approve (Step A) and apply (Step B). Alternative: reuse the Phase 0.3 cleaner immediately. Reason: the current task requires showing raw distributions and waiting for approval of `it_keywords`, `min_cv_chars`, the token cap, and the near-dup threshold. RO impact: processed CV outputs stay unchanged until those values are approved.
- 2026-12-22: Djinni JD preprocessing uses the same inspect-then-approve split. Alternative: section-split the Phase 0.3 JD table immediately. Reason: heading styles, reposts, and leftover mixed-language text had to be measured before rules were frozen. RO impact: processed JD outputs stay unchanged until the proposed section, boilerplate, token, and near-dup rules are approved.
- 2026-12-22: Skill aliases require CSV approval before they enter `configs/skill_aliases.yaml`. Alternative: copy the starter `prep.yaml` alias map automatically. Reason: abbreviation mining can propose risky short forms such as `ts` or `k8`. Bare `go` is never rewritten, because it is also an English verb. RO impact: lexical matching stays unchanged until the review file is approved; LLM prompt text never receives alias rewrites.
- 2026-12-22: SkillSpan conversion uses the official JSON splits and rebuilds text by joining tokens with a single space. Alternative: punctuation-aware detokenisation, or the CoNLL files. Reason: the space-join rule makes `text[start:end]` equal the joined span tokens for every span; JSON is the project's chosen evaluation format. An orphan test `I` tag is treated as a span start and counted. RO impact: later span F1 can use character offsets without changing official membership.
- 2026-12-22: JobFit conversion joins official files and does not copy dataset-repository code. Text receives only encoding and whitespace fixes. Alternative: redact PII or reconstruct TF-IDF nearest pairs. Reason: the task allowed whitespace/encoding fixes and asked for a PII scan; the release stores no per-pair sampling flag. Original pair scores already lie on [0, 1], so the normalised copy equals the original. Inter-rater Spearman and quadratic weighted kappa are stored as a ceiling. RO impact: later JobFit checks can bootstrap over `cv_id` without changing official splits; processed text is not yet safe for LLM prompts.
- 2026-12-22: Preprocessing QA uses MinHash LSH plus exact Jaccard for Djinni near-duplicates, and it locks processed hashes in `PREPROCESSING_FREEZE.json`. Alternative: full pairwise TF-IDF on 141,724 CVs, or skip a freeze until Step B. Reason: a dense similarity matrix is not practical at this size, and later scripts need a hash check now. The JobFit manifest no longer hashes itself, so repeated conversion is stable. RO impact: the preprocessing gate stays closed because PII hits remain and Step B is unapproved; pair construction did not start.
- 2026-12-22: Pin `embeddings.filter_model` to `sentence-transformers/all-MiniLM-L6-v2`. Alternative: leave the key TBD, or use a larger local encoder. Reason: Phase 0.4 requires a named local sentence-transformers model, MiniLM is small enough to run on the candidate pools, and `eval_model` remains TBD so later evaluation can use a different encoder. RO impact: pairing similarity and the later redundancy filter share this model; evaluation must not reuse it.
- 2026-12-22: Pair tiers are heuristic, not gold fit labels. Strong and partial pairs share `primary_keyword`; strong scores sit at or above the keyword's 0.67 same-keyword similarity quantile, and partial scores lie between the 0.33 and 0.67 quantiles. Weak pairs use different keywords and prefer lower cosine similarity. Each keyword receives 3 or 4 pairs per tier. Alternative: fixed cosine cut-offs, or random same-keyword pairing. Reason: Djinni has no CV–JD link, and quantile bands keep the three tiers ordered without inventing a universal similarity threshold. RO impact: later gap annotation must treat these tiers as sampling strata, not as STRENGTH/PARTIAL/GAP gold.
- 2026-12-22: The frozen split hash is `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311`. Alternative: hash the parquet file bytes. Reason: the task asked for SHA-256 over sorted pair ids, which remains checkable from the manifest even if parquet serialisation changes. `scripts/verify_splits.py` recomputes the hash and fails on mismatch. Dev and test share no `cv_id` and no `jd_id`. Gold is 40 dev + 60 test pairs, with 30 test gold pairs flagged `double_annotated`. Human evaluation uses 50 test pairs that do not overlap the gold set. RO impact: Phase 1–3 must reuse this frozen membership.
- 2026-12-22: Skill extraction NER uses the public SkillSpan checkpoints `jjzha/jobbert_skill_extraction` and `jjzha/jobbert_knowledge_extraction`. Alternative: skip NER, train a local model, or use a later community checkpoint. Reason: the task required a search for a public SkillSpan-trained model and forbade training without approval; the official NAACL 2022 JobBERT taggers are public and were trained for this label set. No model was trained. RO impact: the NER arm can be scored without a training run.
- 2026-12-22: The SkillSpan extractor is **not selected yet**. On dev, NER strict overall F1 is 0.555 (95% CI 0.531–0.579) and lexical strict overall F1 is 0.205 (95% CI 0.185–0.225). Alternative: freeze NER now because it leads the two completed arms. Reason: LLM and hybrid have not been scored on dev, and the protocol selects the extractor on dev only after the planned variants are measured. Live LLM runs also need budget caps and user approval. RO impact: later profile extraction must not assume a frozen extractor until that choice is recorded.
- 2026-12-22: Gap-annotation packets stay unexported while `configs/extraction.yaml` `chosen_extractor` is TBD. Alternative: export gold requirements with the current NER leader. Reason: Phase 0.5 has not frozen an extractor, and using NER now would silently invent that choice. Packet export also refuses live LLM/hybrid extraction until a later approval, and never assigns STRENGTH/PARTIAL/GAP with a model. RO impact: human gold labels wait on the extractor freeze; the packet, import, and agreement code can still be tested.
- 2026-12-22: The competency classifier uses the pinned `classifier` role, currently Z.AI `glm-5.3-flash`, not Kimi. Alternative: restore Kimi as named in an earlier task note. Reason: Phase 0.1 already replaced Kimi with GLM, and the judge/classifier must stay different from the generator. Temperature stays 0.0. RO impact: classifier validation will use GLM; humans remain the gold labels.
- 2026-12-22: Validation-question generation stays dry-run until the user approves cost and until `generation.max_tokens` and budget caps are filled. Alternative: run the draft prompt immediately. Reason: the task required a cost estimate and an explicit ask before any paid call. The draft prompt is not the frozen Phase 1 baseline. RO impact: classifier accuracy remains TBD until humans label the questions.
- 2026-12-22: The Phase 0.8 pilot classifies with `glm-5.3-flash`, not Kimi. Alternative: call Kimi as named in the task. Reason: Phase 0.1 pinned the classifier role to GLM. RO impact: the cost-logger pilot, once live, will exercise OpenAI generation and GLM classification.
- 2026-12-23: Set `generation.max_tokens` to 4096 and `classifier.max_tokens` to 1024. Alternative: also change classifier temperature to 0.1 or rename the provider to `zai`. Reason: the user asked to set those two max_tokens values; classifier temperature stays pinned at 0.0 and the provider key remains `glm` with the Z.AI endpoint. RO impact: live generation and classification can now pass the config check; extraction and judge caps remain TBD.
- 2026-12-23: OpenAI Chat Completions now send `max_completion_tokens`; GLM still sends `max_tokens`. Alternative: send `max_tokens` to both providers, or send `max_completion_tokens` to both. Reason: live run `20261223-001351-p0-pilot-live` received OpenAI error 400 because `gpt-6-luna` rejects `max_tokens`. The second live attempt then completed one Luna generation call. RO impact: generation and later OpenAI extraction can call Luna; GLM judging still depends on a working Z.AI balance and endpoint.
- 2026-12-23: Budget caps are filled at `per_run_cap=5` and `phase_caps={p0:5, p1:10, p2:10, p3:10}`. Alternative: leave caps TBD. Reason: a live `LLMClient` run cannot start while caps are unset. RO impact: Phase 0 paid calls are now bounded; the live pilot still stopped on Z.AI billing.
- 2026-12-23: Raise `classifier.max_tokens` from 1024 to 2048. Alternative: keep 1024. Reason: the user requested 2048 after the completed Phase 0 pilot. Live run `20261223-002314-p0-pilot-live` used 1024 and no classifier call reached that cap (successful retries used 206–264 output tokens; failed first attempts used 219–540). The raise is headroom for GLM thinking tokens, not a measured truncation fix. RO impact: later classifier calls have a higher output ceiling; cache keys that include `max_tokens` will miss the 1024-cap cache; the refreshed dry-run upper bound is $0.03258585.
- 2026-12-23: Leave `chosen_extractor` as TBD after a request to pin JobSpanBERT. Alternative: record `ner`, fine-tune `jjzha/jobspanbert-base-cased`, or adopt an unofficial third-party checkpoint. Reason: the linked Hugging Face model is a continuously pretrained encoder (`model_type: bert`, no `id2label`). Official SkillSpan token-classification heads remain `jjzha/jobbert_skill_extraction` and `jjzha/jobbert_knowledge_extraction`. Fine-tuning is out of scope without approval, and an unofficial checkpoint has no usable model card. No JobSpanBERT span-F1 was measured in this repository. RO impact: gold packets stay unexported; the existing NER scores remain the only local neural baseline.
- 2026-12-23: Record `chosen_extractor: hybrid` as the union of `jjzha/jobbert_skill_extraction` and `jjzha/jobbert_knowledge_extraction`. Alternative: keep `ner`, which already loads both heads in one extractor, or wait for a live LLM hybrid. Reason: the user asked to use both public SkillSpan-trained models as a hybrid setting. The recorded hybrid runs the two heads as separate components, then merges spans. Live LLM extraction was not approved. On SkillSpan dev, hybrid strict overall F1 is 0.592 (run `20261223-011635-p0-skillspan-hybrid-dev`) versus NER 0.555 (run `20261222-225453-p0-skillspan-ner-dev`). RO impact: gold packets can use this local extractor; LLM span F1 remains TBD; packets were not exported in this step.
- 2026-12-23: Phase 1 does not depend on steps 0.5/0.6 (extractor choice and gap annotation), in the numbering used by `progress.md`. Alternative: keep the Phase 0 gate closed until the SkillSpan extractor is chosen and the gap gold set is annotated. Reason: the user directed this decoupling. The Phase 1 baseline generates questions from raw CV + JD and does not use an extractor or gap labels. RO impact: extractor selection and gap annotation remain Phase 0/Phase 2 work; Phase 1 readiness is judged on splits, metrics, cost logging, classifier validation, and the generation/classifier/judge configuration.
- 2026-12-23: Official pricing re-checked before Phase 1. `gpt-6-luna` remains $0.10 / $0.01 / $0.50 and `glm-5.3-flash` remains $0.15 / $0.03 / $0.50 per 1M input / cached input / output tokens. Alternative: rewrite `configs/pricing.yaml`. Reason: the official pages still match the recorded Standard rates. RO impact: none; cost estimates stay on the same prices.
- 2026-12-23: Human competency labels are collected in a standalone HTML page. Alternative: label directly in a spreadsheet. Reason: the user asked for browser labelling with one download of all results. The default page embeds the 60 existing draft questions from `20261223-002314-p0-pilot-live` and omits GLM labels. RO impact: human competency labels can be collected without a new API call; those 60 questions are draft pilot questions, not a new ~100-question validation set.
- 2026-12-23: Set shared N to 10 and implement `BaselineGenerator`. Alternative: keep the earlier shared N=20. Reason: the Phase 1.1 request explicitly set `n_questions=10`. `reasoning_effort` and `max_tokens` remain TBD until the Phase 1 pilot. Baseline inputs are the processed cleaned columns `cv_text_llm` and `jd_text_llm`. RO impact: both baseline arms share one generation contract; the frozen pair table still stores `cv_text` and `jd_text`, so those `*_llm` columns must be present before a live baseline run.
- 2026-12-23: Record the user-supplied naive baseline prompt as `prompts/baseline_v1.md` (SHA-256 `9f72b99796de3f0d1933622cb950565c15678de839b059b8883f23dd5dd41c83`) and set shared `generation_common.n_questions` to 20. Alternative: leave N TBD, or change the competency budget so it sums to 20. Reason: the user supplied the naive prompt and set shared N=20. The Phase 0 competency budget in `configs/competencies.yaml` still sums to 10 and was left unchanged. RO impact: both baseline prompts are versioned and share N=20; Phase 1 generation has not started.
- 2026-12-23: Djinni Step B is approved with CV near-dup 0.85, JD near-dup 0.92, `cv_max_tokens=1024`, `jd_max_tokens=1536`, JD boilerplate sections `benefits` and `company_blurb`, and company-and-title repost collapsing. Frozen documents that a Step B filter would drop are kept and listed as exceptions. Alternative: rebuild the frozen pairs. Reason: the Phase 0 gate plan approved these Step B rules and required frozen pair membership to stay unchanged. RO impact: baseline prompts can read processed llm texts.
- 2026-12-23: Step B llm texts are stored in `data/splits/pair_llm_texts.parquet` and joined by `pair_id`. Alternative: add `cv_text_llm` and `jd_text_llm` to `data/splits/pairs.parquet`. Reason: rewriting `pairs.parquet` would change the frozen pair artefact. RO impact: both baseline arms can read the same sidecar texts.
- 2026-12-23: Step B does not apply spaCy PERSON redaction (`pii.use_spacy: false`). Alternative: redact every spaCy PERSON span. Reason: `en_core_web_sm` PERSON tags on frozen pairs were mostly technologies such as Java, Docker, Git, and Kafka. Regex redaction remains. RO impact: unlabelled person names may remain in Djinni text; the 50-row audit is the check.
- 2026-12-23: Processed JobFit `cv_id`, `job_id`, and `pair_id` are SHA-256 prefixes of the official relative paths. Alternative: keep official paths, which contain person and company names. Reason: processed identifiers should not carry those names. Official raw labels keep the original paths. RO impact: JobFit joins still match official splits.
- 2026-12-23: Classifier prompt is versioned as `prompts/classify_competency_v2.md`. Alternative: edit `classify_competency_v1.md` in place. Reason: v1 omitted the required JSON fields `items`, `id`, and `competency`, and all 10 first GLM classifications in the live pilot needed a schema retry. RO impact: classifier validation uses v2.
- 2026-12-23: Record the user-supplied instructed baseline prompt as `prompts/baseline_instructed_v1.md` (SHA-256 `8b233202594fab72ea5de98543b691275d5f59f564b9be048dc65d9977b8aa62`). Alternative: treat the text as the naive baseline, or rewrite it. Reason: the prompt names the five competency types, asks the model to probe matches and shortfalls, and forbids repetition, which is the `baseline_instructed` comparator. The `{cv_text_llm}` and `{jd_text_llm}` placeholders are filled from the frozen `cv_text` and `jd_text` columns because Step B `*_llm` columns do not exist. N remains TBD. The naive prompt is not recorded. RO impact: the primary baseline prompt is versioned; Phase 1 generation has not started.
- 2026-12-23: Record the user-filled values `judge.max_tokens=2048` and `embeddings.eval_model=BAAI/bge-large-en-v1.5`. Alternative: leave those keys TBD. Reason: `configs/models.yaml` now contains both values. RO impact: judge calls can be estimated; evaluation embeddings no longer have to reuse `embeddings.filter_model`.
- 2026-12-24: Phase 1.7 baseline summaries are descriptive. They report both arms, the instructed-minus-naive paired difference, and seeded bootstrap 95% intervals that resample CV–JD pairs with at least 10,000 draws. Alternative: compute hypothesis tests now. Reason: the Phase 1.7 request reserved tests for Phase 3. Coverage fraction, L1 budget deviation, and normalised entropy stay TBD on the main test runs until classifier labels exist. RO impact: the summary can be reused by F7 and T4 without changing metric definitions.
- 2026-12-24: Classifier batches must return a valid competency for every requested question id. Alternative: keep a schema that only checks item shape, or drop the incomplete batch. Reason: live run `20261224-p1-score-main-classifier-live` received one reply with a malformed id, which passed the JSON schema and then failed label mapping. The wrapper now retries that batch. RO impact: coverage metrics can be computed without inventing labels.
- 2026-12-24: Freeze the Phase 1 baseline outputs after the repeats 1–3 nondeterminism analysis. Alternative: keep the earlier repeats 2–3 floor, or rewrite `configs/baseline_v1.freeze.json`. Reason: the spec freeze hashes still match, and the variance floor should use all three planned repeats. RO impact: RO3, RO4. The git tag `baseline-v1` was not created.
- 2026-12-24: Record the Phase 1.9 freeze in `experiments/BASELINE_FREEZE.json` and verify it with `scripts/verify_baseline_freeze.py`. Alternative: keep only `configs/baseline_v1.freeze.json`. Reason: the gate needs hashes of prompts, configs, the split manifest, live main and repeat outputs, and the metric/scorer git blobs. RO impact: RO3. The git tag `baseline-v1` was not created because the working tree is dirty and a commit was not requested.
- 2026-12-24: Close the Phase 1 gate and create tag `baseline-v1` on commit `76959c7f2b88ab6d3d155d3e21b8a0c5107d0225`. Alternative: leave the gate open until a later request. Reason: step 1.5 requires the tag after the freeze verifier passes, and the working tree was clean. RO impact: RO3. The tag was not pushed. Phase 2 was not started.
- 2026-12-24: Keep baseline freeze verification on the standard library. Alternative: install the full project dependencies in GitHub Actions. Reason: CI failed because `qgen.evaluation.__init__` imported NumPy, and importing `qgen.data.prep.manifest` would next require pandas and other packages. Hash checks do not need that stack. RO impact: RO3. Frozen metric and scorer blobs are unchanged.
- 2026-12-24: Profile each unique CV and JD once. JD requirements start from the recorded JobBERT hybrid, then one LLM call structures them. Alternative: one LLM-only profile with no extractor, or batch several documents per call. Reason: Phase 2.1 requires the chosen extractor, one call per document, and verbatim-only LLM additions flagged `llm_added`. RO impact: RO1. Live extraction waits on `extraction.max_tokens` and user approval.
- 2026-12-24: Hybrid gap uses lexical TF-IDF outside an uncertainty band and one LLM call only for in-band requirements. Alternative: a weighted lexical/LLM score for every row, or an LLM call for every requirement. Reason: RO4-i requires the LLM to adjudicate only uncertain items, and every row must record which path decided. Thresholds and bands stay TBD until Phase 2.3. RO impact: RO1, RO4.
- 2026-12-24: Phase 2.3 gap-method selection is deferred until adjudicated gold labels, `docs/preregistration_phase2.md`, `extraction.max_tokens`, and live approval exist. Alternative: write provisional thresholds from an unlabelled dry-run, or invent a selection rule. Reason: a chosen method without gold scores would be an unmeasured claim, and test-gold plus JobFit test are reserved for Phase 2.9. RO impact: RO1, RO4-i. Dry-run `20261224-114619-p2-gapdev` logged 19 grid cells and left `configs/gap.yaml` thresholds as TBD.
- 2026-12-24: Freeze the Phase 2 analysis protocol in `docs/preregistration_phase2.md` before gold-gap scores are inspected. Alternative: choose the gap method after seeing unregistered scores, or leave the selection rule implicit in code. Reason: Phase 2.0 requires a predeclared primary metric, tie-break, and ablation list. RO impact: RO1, RO3, RO4. The selection rule is macro-F1, then GAP recall, then lower LLM-call share, then lower cost. Gold labels are still absent, so no method is chosen.
- 2026-12-24: Raise `extraction.max_tokens` to 8192 after length stops at 2414 and 4096, then finish live profile extraction. Alternative: keep 2414 from the 10-document pilot, or drop long JDs. Reason: `finish_reason=length` is an error, and seven completed JDs later needed more than 4096 output tokens. RO impact: RO1. Completing run `20261224-131735-p2-profile-live` cached 300/300 CV and JD profiles. The pin remains 8192 until gap-output length is measured.
- 2026-12-24: Collect the 30-CV profile spot-check in a standalone HTML page. Alternative: review profiles only in JSON files or a spreadsheet. Reason: the reviewer needs the CV text beside the extracted fields and a downloadable checklist. RO impact: RO1. Manual review remains TBD.
- 2026-12-25: Generate treatment candidate pools from compact profiles and gap evidence, with pool variants as config switches. Alternative: send the full CV and JD in every treatment prompt, or generate only the final N questions. Reason: Phase 2.4 requires a gap-aware pool, over-generation for later selection, and ablations that remove the gap prompt or the budget. The instructed pool reuses the frozen instructed baseline prompt and asks for M questions. RO impact: RO1, RO2. No live pool run was made.
- 2026-12-25: Export gold gap packets with the recorded JobBERT hybrid. Alternative: keep packets unexported, or extract gold requirements with the LLM. Reason: `chosen_extractor` is now `hybrid`, packet export was requested, and the hybrid needs no LLM. The exporter still refuses LLM extraction and never assigns gap labels. RO impact: RO1. Packets are blank until humans label them.
- 2026-12-26: Label gold gaps in a local HTML page that downloads the original packet filenames. Alternative: edit the CSV packets by hand. Reason: 3,119 rows are hard to label in a spreadsheet, and import already expects completed `A_batchNN.csv` / `B_batchNN.csv` files. The page hides sampling tier and model predictions, and it never writes labels by itself. RO impact: RO1.
- 2026-12-26: Cap every human annotation task at 50 rows and restructure gold gap labelling as a seeded 50-row gold-dev sample labelled by both annotators. Alternative: keep the 3,119-row / 892-row packets, or split those packets into 50-row batches that still cover every requirement. Reason: the user judged 800+ rows excessive for human annotation, and no gold labels had been written yet. RO impact: RO1, RO4-i. Phase 2.3 F1 is computed on the labelled sample. This is a preregistration deviation.

## Change log

- 2026-12-21: Added config loader and LLM wrapper (`config.py`, `llm/*`), cost artifacts, budget guard, tests, and `scripts/smoke_llm.py`.
- 2026-12-21: Added raw download/load path and data cards for Djinni CVs, Djinni JDs, SkillSpan, and JobFit-JevBench.
- 2026-12-22: Pinned `gpt-6-luna` and `glm-5.3-flash`, filled official prices, and passed `top_p`, `reasoning_effort`, GLM thinking, and `json_object` through `LLMClient.complete`.
- 2026-12-22: Set GLM judge and classifier temperature to `0.0`.
- 2026-12-22: Added Djinni cleaning/anonymisation (`anonymise.py`, `djinni.py`, `scripts/clean_djinni.py`) and wrote processed CV/JD tables.
- 2026-12-22: Added reusable prep utilities under `src/qgen/data/prep/` and `configs/prep.yaml`.
- 2026-12-22: Added Djinni CV Step A inspection (`djinni_cv.py`, `scripts/prep_djinni_cv.py`). Step B is blocked pending threshold approval.
- 2026-12-22: Added Djinni JD Step A inspection (`djinni_jd.py`, `scripts/prep_djinni_jd.py`). Step B is blocked pending rule approval.
- 2026-12-22: Added skill-alias mining (`aliases.py`, `configs/skill_aliases.yaml`, `data/interim/alias_candidates.csv`). Approved map is still empty.
- 2026-12-22: Converted official SkillSpan JSON splits to offset JSONL, a train-only lexicon, a 50-sentence dev slice, and a manifest.
- 2026-12-22: Joined official JobFit-JevBench pairs, labels, and splits into `jobfit_pairs.parquet`, with double-rater agreement saved as an evaluation ceiling.
- 2026-12-22: Added preprocessing QA, a 50-row PII audit CSV, and `PREPROCESSING_FREEZE.json`. The preprocessing gate did not pass.
- 2026-12-22: Built 300 stratified Djinni pairs, froze dev/test/gold/human-eval membership, and recorded manifest hash `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311`.
- 2026-12-22: Added SkillSpan extractors and metrics. Lexical and NER were scored on dev; LLM and hybrid remain dry-run only.
- 2026-12-22: Added gap-annotation packet export, import, agreement, and draft guidelines. Gold packets were not written because the extractor is still TBD.
- 2026-12-22: Added competency config, metric/stat modules, classifier prompt, and validation scripts. Live validation-question generation was not run.
- 2026-12-22: Added `scripts/pilot_p0.py` and `docs/phase0_plan.md`. The Phase 0 gate remains open after a dry-run only.
- 2026-12-23: Filled `generation.max_tokens=4096` and `classifier.max_tokens=1024`.
- 2026-12-23: OpenAI adapter sends `max_completion_tokens`. Live pilot `20261223-001528-p0-pilot-live` generated one pair, then stopped on Z.AI error 1113.
- 2026-12-23: Completed Phase 0 live pilot `20261223-002314-p0-pilot-live` and cache re-run `20261223-002852-p0-pilot-cache`. Raised `classifier.max_tokens` to 2048.
- 2026-12-23: Retried preprocessing PII QA. Counts unchanged; gate still failed. Left `chosen_extractor` TBD because JobSpanBERT is an encoder, not a released extraction head.
- 2026-12-23: Recorded JobBERT hybrid as `chosen_extractor`. Hybrid SkillSpan dev run `20261223-011635-p0-skillspan-hybrid-dev` scored strict overall F1 0.592 at $0. Gold packets were not exported.
- 2026-12-23: Decision log records that Phase 1 does not depend on extractor choice or gap annotation. Phase 1.0 readiness check dry-run `20261223-191928-p0-pilot-dry`. No code or config values changed.
- 2026-12-23: Added the browser competency-labelling page and `scripts/export_competency_labeler.py`. Documented user-filled `judge.max_tokens=2048` and `embeddings.eval_model=BAAI/bge-large-en-v1.5`.
- 2026-12-23: Recorded and hashed `prompts/baseline_instructed_v1.md` and added `configs/generation_common.yaml`. N and the naive baseline prompt remain TBD.
- 2026-12-23: Recorded and hashed `prompts/baseline_v1.md`. Shared `generation_common.n_questions` is 20.
- 2026-12-23: Added `BaselineGenerator` and `configs/baseline_v1.yaml`. Shared N is 10. Baseline cache keys include `repeat_id`.
- 2026-12-23: Applied Djinni Step B, added the `pair_id` llm-text sidecar, tightened PII scans, and versioned the classifier prompt as `classify_competency_v2`.
- 2026-12-24: Recorded full-set classifier evaluation fields in `data/annotations/classifier_eval.json` and closed the Phase 0 gate.
- 2026-12-24: Added `scripts/run_baseline.py`, `scripts/calibrate_pilot.py`, and draft pilot classifier and judge prompts.
- 2026-12-24: Made `scripts/run_baseline.py` resumable, with a concurrency limit, rate-limit backoff, per-pair JSON, `all_sets.jsonl`, and a config snapshot. `write_baseline_freeze` refuses while generation settings are TBD.
- 2026-12-24: Recorded the live Phase 1.2 pilot settings: generation `reasoning_effort=none`, `temperature=1.0`, `max_tokens=559`; `classifier.max_tokens=810`; `judge.max_tokens=782`.
- 2026-12-24: Classifier scoring now retries a batch whose reply omits a requested question id.
- 2026-12-24: Added `scripts/summarize_baseline.py` and the F3, F4, F7, and T4 readers for Phase 1.7.
- 2026-12-24: Added `prompts/judge_relevance_v1.md` and `scripts/judge_sets.py` for Phase 1.6 judging.
- 2026-12-24: Added `scripts/score_sets.py` and `configs/metrics.yaml` for Phase 1.5 scoring.
- 2026-12-24: Added `data/splits/repeat20.json`, `data/splits/manifest_notes.json`, `--pairs-file` on `scripts/run_baseline.py`, and `scripts/analyze_nondeterminism.py`. Baseline cache keys now include `arm`.
- 2026-12-24: Wrote `configs/baseline_v1.outputs.freeze.json` after nondeterminism run `20261224-p1-nondeterminism-r123`.
- 2026-12-24: Added `scripts/freeze_baseline.py`, `scripts/verify_baseline_freeze.py`, and `experiments/BASELINE_FREEZE.json`.
- 2026-12-24: Created annotated tag `baseline-v1` on `76959c7` and recorded the Phase 1 gate as passed.
- 2026-12-24: Made baseline freeze verification stdlib-only so `.github/workflows/baseline-freeze.yml` can run without installing NumPy.
- 2026-12-24: Added CV/JD profile extraction (`src/qgen/profiling/`, `scripts/build_profiles.py`, `prompts/profile_{cv,jd}_v1.md`, `configs/profiling.yaml`).
- 2026-12-24: Added gap methods (`src/qgen/gap/`, `prompts/gap_llm_v1.md`, `configs/gap.yaml`). Hybrid is marked novel.
- 2026-12-24: Added Phase 2.3 gap evaluation (`eval_gold.py`, `eval_jobfit.py`, `eval_run.py`, `scripts/eval_gap.py`). Dry-run only; method not selected.
- 2026-12-24: Wrote `docs/preregistration_phase2.md`, set `extraction.max_tokens` to 8192, cached 300 CV and 300 JD profiles, and added the 30-CV spot-check HTML export.
- 2026-12-25: Added gap-aware pool prompts and `PoolGenerator` (`src/qgen/prompting/gap_prompt.py`, `src/qgen/generation/pool.py`, `configs/treatment.yaml`).
- 2026-12-25: Exported blank gold gap-annotation packets with the JobBERT hybrid (100 pairs, 3,119 requirements). Labels remain TBD.
- 2026-12-26: Added a browser page for gold gap annotation (`src/qgen/data/gap_labeler.html`, `scripts/export_gap_labeler.py`).
- 2026-12-26: Refreshed the Phase 2.3 dry-run at `extraction.max_tokens=8192`. Live gold scoring was refused because adjudicated labels are absent. Processed JobFit texts already had 0 regex PII hits.
- 2026-12-26: Capped human annotation tasks at 50 rows and rebuilt gap packets as a 50-row gold-dev sample (`configs/annotation.yaml`).
- 2026-12-26: Restored the frozen `configs/models.yaml` hash and recorded the Phase 2 LLM cap as `configs/extraction.yaml` `llm_max_tokens`.
- 2026-12-26: Added the Phase 2.5 competency-budget layer (`src/qgen/diversity/budget.py`, `configs/treatment.yaml` `budget_shortfall`).
- 2026-12-26: Added the Phase 2.6 redundancy filter, calibration scripts, and TBD `configs/thresholds.yaml`. Dry-run `20261226-100612-p2-pool-nogap-dry` estimated development `nogap` pools. Thresholds remain TBD.
- 2026-12-26: Added Phase 2.7 selectors (`src/qgen/diversity/{mmr,select,tune}.py`, `scripts/tune_selection.py`). Winners remain TBD because cached development pools are absent.
- 2026-12-26: Added the Phase 2.8 treatment pipeline, arm configs, dry-run `20261226-154417-p2-pilot-dry`, and incomplete `configs/treatment_v1.freeze.json`.
- 2026-12-26: Restored frozen `configs/models.yaml` and moved the Phase 2 extraction cap to `configs/extraction.yaml` `llm_max_tokens`. Alternative: rewrite `BASELINE_FREEZE.json` after the Phase 2 `extraction.max_tokens=8192` edit, or leave CI failing. Reason: GitHub freeze verification failed because Phase 2 changed a hashed Phase 1 file. Generation, judge, and classifier pins were unchanged. RO impact: RO3.
- 2026-12-26: Added `src/qgen/diversity/budget.py` and `configs/treatment.yaml` `budget_shortfall.order`. Quotas still come from `configs/competencies.yaml` via `treatment.yaml`. Alternative: keep final-set fill inside `generation/pool.py`, or relabel borrowed questions. Reason: Phase 2.5 needs an offline, ablation-friendly budget layer that never calls an LLM. Borrowed questions keep their original competency label so coverage metrics are not inflated. RO impact: RO2.
- 2026-12-26: Redundancy thresholds are not yet derived from labels. The fitting rule is recorded before any calibration labels exist: global tau maximises F1 on labelled same-dimension pairs; each dimension tau is shrunk toward that global value with `w = n_d / (n_d + k)` and `k=10`; a candidate is rejected when its max similarity to an accepted question is strictly greater than tau for its own dimension (adaptive) or the global tau (fixed). Alternative: use `>=`, fit thresholds on unlabelled cosine quantiles, or export 300 human rows. Reason: labels do not exist yet, the 50-row human cap still applies, and inventing tau would be an unmeasured result. Calibration pools currently use the `nogap` variant because the gap method is unselected. RO impact: RO2, RO4-ii.
- 2026-12-26: MMR relevance is the mean cosine of a question to the JD and CV embeddings. The score is `lambda * weight * relevance - (1 - lambda) * max_similarity_to_selected`. Ties break by higher score, higher relevance, earlier pool index, then question id. The registered automatic composite shortlists five cells; the judge composite then chooses the winner on 40 development pairs. Alternative: tune lambda on the test split, or pick the winner from automatic metrics alone. Reason: Phase 2.7 requires development-only tuning, a dry-run judge estimate before paid judging, and a pre-registered composite. Tuning currently expects `nogap` pools because the gap method is unselected. RO impact: RO2, RO4-iii.
- 2026-12-26: The treatment pipeline follows profiles → gap matrix → pool → budget allocation → redundancy filter → selection, and stores provenance on every set. `instructed_plus_filter` classifies unlabelled instructed questions before the adaptive filter. Live generation refuses TBD gap method, thresholds, and selector winners. The Phase 2.8 freeze records hashes with status `incomplete` while those values remain TBD. Alternative: shrink to N before filtering, or freeze the spec as complete after the dry-run. Reason: filtering after a hard N-cut can drop the set below N, and a complete freeze would claim unmeasured winners. The dry-run sizes the `treatment_full` prompt with a lexical gap proxy and reports the LLM/hybrid gap cost as an upper bound. RO impact: RO1-RO4.

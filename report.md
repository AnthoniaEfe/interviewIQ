# Hybrid Profile-Gap Analysis Framework for Personalized and Competency-Balanced LLM Interview Question Generation

## 1. Abstract
TBD

## 2. Introduction & motivation
TBD

## 3. Background / related work
TBD

## 4. Methodology

### 4.1 Source data (Phase 0.2)

A *data card* is a short record of a dataset’s schema, license, size, and known defects. Four sources were downloaded into read-only storage and inspected without transformation. The Djinni English tables provide candidate profiles and job descriptions. Both tables contain a `Primary Keyword` category, so coarse role matching is possible. The release does not contain a CV–JD link or overlapping identifiers, so later pairs must be constructed. SkillSpan provides expert skill and knowledge span labels on job-post sentences, with train/dev/test splits and HOUSE/TECH subsets. JobFit-JevBench provides synthetic CVs, public job posts, and LLM-judge fit scores for a later aggregate check. Measured counts and quirks are recorded in `docs/data_cards/`. Frozen pairs and splits are described in Section 4.5.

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

A preprocessing audit was run over the four sources. From `data/processed/cleaning_report.json`, Djinni kept 141,724 of 210,250 CVs and 110,091 of 141,897 JDs. SkillSpan and JobFit dropped no rows. Within the IT-eligible subset, CV seniority and English shares moved by less than one percentage point after the 300-character floor; JD shares were unchanged because every IT JD was kept. Truncation was not applied. The regex PII scan did not return 0 hits: JobFit texts still contain contact details, and SkillSpan still contains a telephone number. Near-duplicate clusters were recorded (1 CV cluster, 213 JD clusters) and left in place for a later group split. The SkillSpan lexicon used train spans only. JobFit and Djinni remained separate. Processed hashes were written to `data/processed/PREPROCESSING_FREEZE.json`. Pair construction was not started at the time of that audit. Full figures are in `docs/preprocessing_report.md`.

The same QA script was retried on 2026-12-23. The PII counts were unchanged: 21 Djinni CV messenger hits, 12 Djinni JD messenger hits, 8 SkillSpan hits, 640 JobFit CV hits, and 1,596 JobFit job hits. Reproducibility, lexicon isolation, and JobFit/Djinni separation still passed. Processed freeze hashes still matched. The preprocessing gate remains failed. No processed text was rewritten in that retry.

On 2026-12-23 Djinni Step B was applied. *Boilerplate* is repeated non-job material such as benefits or a company description. From `data/processed/step_b_report.json`, CV Step B kept 141,718 of 141,724 CVs after dropping 6 near-duplicates, and JD Step B kept 95,272 of 110,091 JDs after dropping 14,639 company-and-title reposts and 180 near-duplicates. All 300 frozen CVs and 300 frozen JDs were retained. Forty-two frozen JDs would have been collapsed as reposts and were kept as exceptions. `cv_text_llm` is capped at 1,024 tokens and `jd_text_llm` at 1,536 tokens. Those texts are joined to the frozen pairs through `data/splits/pair_llm_texts.parquet`. The messenger pattern was tightened so technology compounds such as Signal-R are not treated as contacts. Partially masked telephone numbers are now redacted. JobFit and SkillSpan processed texts were anonymised, and processed JobFit identifiers no longer store the official path. The 50-row audit in `data/interim/pii_audit.csv` was reviewed by the agent; that review is not an independent human audit. spaCy and `en_core_web_sm` are installed, and Step B leaves `pii.use_spacy` false because PERSON tags on frozen pairs were mostly technologies.

### 4.5 Pair construction and frozen splits (Phase 0.4)

A *sentence embedding* is a numeric vector that places a text in a space where similar meanings lie close together. *Cosine similarity* is the cosine of the angle between two such vectors. Phase 0.4 constructed 300 Djinni CV–JD pairs because the source tables share only a coarse `Primary Keyword` and have no native link. Candidate CVs and JDs were sampled with seed 42, near-duplicate extras in each candidate pool were dropped, and texts were encoded locally with `sentence-transformers/all-MiniLM-L6-v2`. Strong and partial pairs keep the same keyword. Within each keyword, strong pairs use similarity at or above the 0.67 quantile of same-keyword candidate scores, and partial pairs use the band from the 0.33 quantile up to that strong cut. Weak pairs join different keywords and prefer lower similarity. These tiers are sampling strata, not gold gap labels. Each of the 31 shared keywords contributed 3 or 4 pairs in each tier.

The 300 pairs use 300 distinct CVs and 300 distinct JDs. A group split assigned 100 pairs to dev and 200 to test so that the two splits share no `cv_id` and no `jd_id`. Near-duplicate documents, if selected, stay in one split. The gap gold set contains 40 dev pairs and 60 test pairs, stratified by tier; 30 of the test gold pairs are flagged for double annotation. The human-evaluation subset contains 50 test pairs, also stratified by tier, and does not overlap the gold set. Membership is frozen in `data/splits/manifest.json`. The SHA-256 over sorted pair ids is `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311`. Selected-pair cosine similarity was higher for strong pairs (median 0.745) than for partial pairs (median 0.483) and weak pairs (median 0.023). These figures describe the constructed sample; they are not evaluation results. No LLM calls were made.

### 4.6 Skill extraction validation (Phase 0.5)

*Span F1* treats each labelled interval as one item. Strict matching requires the same start, end, and type. Relaxed matching accepts a same-type overlap. *Token F1* scores whether each whitespace token is inside a span of a given type. A bootstrap 95% confidence interval resamples sentences with replacement (1,000 draws, seed 42). Four extractors share one interface: a train-only lexical dictionary, public SkillSpan JobBERT NER models, a batched `gpt-6-luna` extractor, and a hybrid union. The lexical dictionary used SkillSpan train labels only. NER used `jjzha/jobbert_skill_extraction` and `jjzha/jobbert_knowledge_extraction`; no model was trained.

On the official SkillSpan dev split (3,174 sentences), lexical strict overall F1 was 0.205 (95% CI 0.185–0.225) in run `20261222-2247-p0-skillspan-lexical`. NER strict overall F1 was 0.555 (95% CI 0.531–0.579) in run `20261222-225453-p0-skillspan-ner-dev`. NER also scored higher on relaxed span F1 (0.713) and token F1 (0.744).

On 2026-12-23 a request was made to record JobSpanBERT as `chosen_extractor`. The linked checkpoint, `jjzha/jobspanbert-base-cased`, is a SpanBERT encoder continuously pretrained on job-posting sentences. Its `config.json` has `model_type: bert` and no token-classification labels. The official SkillSpan release publishes extraction heads for JobBERT, not for JobSpanBERT. Fine-tuning was not started, because model training is out of scope without approval. No local JobSpanBERT span-F1 exists.

A later 2026-12-23 request asked to use both public SkillSpan-trained models as a hybrid extractor. The recorded setting unions `jjzha/jobbert_skill_extraction` and `jjzha/jobbert_knowledge_extraction`. Each head is run as its own component; same-type overlaps are then resolved. No LLM is used. On the same dev split, hybrid strict overall F1 was 0.592 (95% CI 0.566–0.618) in run `20261223-011635-p0-skillspan-hybrid-dev`. Relaxed span F1 was 0.762 and token F1 was 0.742. The hybrid strict interval overlaps the earlier NER interval, so the higher point estimate is consistent with a difference and is not treated as a proven gain. Token F1 is slightly lower than the NER token F1. `configs/extraction.yaml` now records `chosen_extractor: hybrid`. LLM SkillSpan scores remain TBD because that variant was not run live. Test-set scores for the selected extractor remain TBD.

| variant | split | strict F1 | relaxed F1 | token F1 | run_id |
|---|---|---|---|---|---|
| lexical | dev | 0.205 [0.185, 0.225] | 0.387 [0.365, 0.407] | 0.290 [0.271, 0.308] | `20261222-2247-p0-skillspan-lexical` |
| ner | dev | 0.555 [0.531, 0.579] | 0.713 [0.694, 0.731] | 0.744 [0.723, 0.763] | `20261222-225453-p0-skillspan-ner-dev` |
| llm | dev | TBD | TBD | TBD | dry-run `20261222-225336-p0-skillspan-llm-dev` |
| hybrid | dev | 0.592 [0.566, 0.618] | 0.762 [0.743, 0.781] | 0.742 [0.721, 0.761] | `20261223-011635-p0-skillspan-hybrid-dev` |
| selected (`hybrid`) | test | TBD | TBD | TBD | TBD |

A dry-run of the LLM extractor on the 50-sentence slice estimated 7 calls, 2,661 input tokens, and an upper-bound cost of $0.00385. Full dev and test dry-runs estimated $0.219 and $0.247. These are upper bounds that assume every call uses the 1,024-token output cap. No live extraction call was made.

### 4.7 Gap gold-set annotation protocol (Phase 0.6)

A *gap label* records whether a job requirement is already evidenced in the paired CV. **STRENGTH** means clear direct evidence. **PARTIAL** means related but incomplete evidence. **GAP** means the CV does not show the requirement, including cases where the candidate only wishes to learn it. These labels are distinct from the sampling tiers `strong` / `partial` / `weak`.

Human annotators receive blinded packets. Each row contains `pair_id`, `requirement_id`, `requirement_text`, anonymised `cv_text`, and blank `label`, `evidence_span`, and `added_by_annotator` fields. Packets omit sampling tier, extractor metadata, and any model prediction. Row order is shuffled with a recorded seed. Annotator A is assigned all 100 gold pairs; annotator B is assigned the 30 double-annotated pairs. Requirements are proposed by the extractor chosen in Phase 0.5. That choice is now the JobBERT hybrid, which uses no LLM and would cost $0. Gold packets were not written in this step because packet export was not requested. A dry-run over the 100 gold job descriptions split the texts into 2,794 sentences. If the later extractor were the LLM path, the upper-bound estimate is 350 calls, 124,731 input tokens, and $0.192, using the 1,024-token output cap from Phase 0.5. No language-model call was made, and no gap label was assigned by a model.

*Cohen’s kappa* measures agreement between two raters after subtracting the agreement expected by chance. After labels exist, agreement on the double-annotated set will report kappa, percent agreement, a 3×3 confusion matrix, and an adjudication file of disagreements. Those quantities remain TBD. Draft guidelines with synthetic examples are in `docs/annotation_guidelines/gap_labels.md`.

### 4.8 Competency metrics and classifier validation design (Phase 0.7)

The five competency dimensions are technical, behavioural, situational, cultural/motivational, and role-specific. Coverage is reported as the fraction of dimensions with at least one question, the L1 gap to the target budget, and normalised Shannon entropy of the mix. Redundancy is the share of question pairs at or above stated cosine thresholds, plus mean pairwise similarity. Relevance and preference follow the same frozen definitions in `docs/ARCHITECTURE.md`. Paired tests, effect sizes, bootstrap intervals with at least 10,000 draws, and Holm correction are implemented as pure functions.

A draft generation prompt, distinct from the later frozen baseline, is prepared for 17 dev pairs and 6 questions per pair (102 questions). A dry-run estimated 17 calls, 12,526 input tokens, and an upper-bound cost of $0.010. No generation call was made. Human competency labels and classifier accuracy, macro-F1, and kappa remain TBD. The classifier role is the pinned GLM model, not the generator.

### 4.9 Phase 0 pilot and gate (Phase 0.8)

The Phase 0 gate requires frozen splits, tested metric code, and a live cost-logger pilot on at most 10 pairs. Splits remain frozen at hash `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311`. Metric unit tests passed. The pilot script samples 10 dev pairs and plans draft generation with `gpt-6-luna` plus classification with `glm-5.3-flash`. The draft prompt is not the frozen Phase 1 baseline, and the pilot uses 6 questions per pair. The SkillSpan extractor was later recorded as the JobBERT hybrid; that later decision does not change the pilot artifacts.

The first live attempt, `20261223-001351-p0-pilot-live`, failed on the first generation call because Luna rejected Chat Completions `max_tokens`. That run logged 1 call, 447 input tokens, 0 output tokens, and $0.00. The wrapper now sends `max_completion_tokens` to OpenAI and keeps `max_tokens` for GLM. A later partial run, `20261223-001528-p0-pilot-live`, completed one Luna generation ($0.0001332) and then failed on Z.AI error 1113.

Live run `20261223-002314-p0-pilot-live` then completed all 10 pairs with `classifier.max_tokens=1024`. It wrote 60 questions and logged 30 calls, 29,128 input tokens, 7,101 output tokens, and $0.0074161. One generation call was a cache hit from the earlier partial run. Every GLM classification needed one schema retry: the first attempt returned JSON that did not match `items`/`competency`, and the retry succeeded. Successful classifier replies used 206–264 output tokens. No call reached the 1024 cap. GLM temperature 0.0 was accepted on this run. Cache re-run `20261223-002852-p0-pilot-cache` returned identical question texts and labels, with 20/20 cache hits and $0.00 (`cache_check.json`).

Supporting automatic metrics from `pilot_outputs.json` are descriptive only. Mean coverage fraction was 0.50, mean L1 budget deviation was 5.60, and mean normalised entropy was 0.455. Two sets used a single competency for all six questions. Mean automatic relevance against the job description was 0.340. Mean pairwise similarity was 0.356, and redundancy rates were 0.0 at every reported threshold from 0.70 to 0.90. These figures used `embeddings.filter_model` because `eval_model` is TBD. Human relevance remains TBD. GLM labels are unvalidated against human competency labels. The figures therefore do not support a claim about baseline quality or treatment effect.

After the completed pilot, `classifier.max_tokens` was raised to 2048. Dry-run `20261223-003449-p0-pilot-dry` estimated 20 calls, 14,791 input tokens, 61,440 output tokens as an upper bound, and $0.03258585. Cumulative paid cost after that pilot was $0.0075493, or $0.00075493 per completed pilot question set when the earlier cached generation is included. The three named gate checks are met. The SkillSpan extractor is now recorded as the JobBERT hybrid. Phase 1 was not started. The checklist is in `docs/phase0_plan.md`.

Later Phase 0 runs on 2026-12-23 added $0.0011116 for additional validation questions and $0.0047991 for v2 classification across two runs. Cumulative paid cost is $0.01346 (`docs/costs.md`). Preprocessing QA subsequently passed. The Phase 0 gate was recorded as passed after the classifier was scored on all 102 human-labelled validation questions.

Limitations noticed in this run: the classifier prompt does not name the required JSON fields, so the first GLM reply failed schema validation on every pair; supporting embeddings reused the pairing model; and the draft 6-question sets are not the Phase 1 baseline.

On 2026-12-23 a Phase 1.0 readiness check re-verified the frozen splits and the processed CV/JD freeze hashes. Dry-run `20261223-191928-p0-pilot-dry` again estimated 20 calls and an upper-bound cost of $0.03258585. The decision log now states that Phase 1 does not depend on extractor choice or gap annotation. Classifier accuracy, macro-F1, and kappa against human labels remain TBD. `judge.max_tokens` and `embeddings.eval_model` remain TBD. Phase 1 work was not started.

Later on 2026-12-23, `judge.max_tokens` was observed as 2048 and `embeddings.eval_model` as `BAAI/bge-large-en-v1.5`. A standalone browser page, `data/annotations/competency_labeler.html`, was added so a human annotator can label interview questions and download all results as CSV. The default page contains the 60 draft questions from `20261223-002314-p0-pilot-live` with model labels omitted. No human competency labels have been collected.

Later on 2026-12-23 the classifier prompt was versioned as `prompts/classify_competency_v2.md`, which names `items`, `id`, and `competency`. Human labels for the 60 pilot draft questions were imported from a downloaded CSV into `data/annotations/competency_human_labels_A.csv`. The labels are from annotator A: technical 29, situational 16, behavioural 12, role_specific 2, and cultural_motivational 1. The existing 60 questions were generated before Step B, from the frozen `cv_text` and `jd_text` columns.

Live run `20261223-232103-p0-validation-questions` generated 42 additional questions from 7 unused dev pairs using the sidecar llm texts. The validation set is 102 questions. Logged cost was $0.0011116.

Live run `20261223-232206-p0-classify-questions` classified the original 60 questions with `classify_competency_v2`. All 10 classifier calls finished with `finish_reason=stop` on the first attempt. Logged cost was $0.0027998. Against annotator A, accuracy on that subset was 0.65, macro-F1 was 0.649, and Cohen's kappa was 0.500 (`experiments/20261223-232206-p0-classify-questions/classifier_eval.json`).

Annotator A subsequently labelled the remaining 42 questions. The full human set is `data/annotations/competency_human_labels_A.csv`: technical 54, situational 27, behavioural 16, role_specific 3, and cultural_motivational 2. Live run `20261223-235911-p0-classify-questions` classified those 42 questions with the same v2 prompt. All 7 classifier calls finished with `finish_reason=stop` on the first attempt. Logged cost was $0.0019993. The 60 earlier predictions were reused. The combined predictions are `experiments/20261223-235911-p0-classify-questions/classifier_labels_full.jsonl`.

On all 102 questions, accuracy was 0.696, macro-F1 was 0.650, and Cohen's kappa was 0.542 (`data/annotations/classifier_eval.json`). Macro-F1 is the unweighted average of the F1 score for each competency. F1 balances precision, the share of predicted labels of a class that are correct, and recall, the share of human labels of that class that the classifier recovers. The 95% intervals below resample the 17 CV–JD pairs 10,000 times with seed 42.

| quantity | value | 95% pair-bootstrap CI | source |
|---|---|---|---|
| n labelled | 102 | — | `data/annotations/competency_human_labels_A.csv` |
| accuracy | 0.696 | 0.578–0.814 | `data/annotations/classifier_eval.json` |
| macro-F1 | 0.650 | 0.396–0.711 | `data/annotations/classifier_eval.json` |
| Cohen's kappa | 0.542 | 0.398–0.682 | `data/annotations/classifier_eval.json` |

| competency | human support | precision | recall | F1 |
|---|---|---|---|---|
| technical | 54 | 0.833 | 0.741 | 0.784 |
| behavioural | 16 | 0.500 | 0.750 | 0.600 |
| situational | 27 | 0.889 | 0.593 | 0.711 |
| cultural_motivational | 2 | 1.000 | 1.000 | 1.000 |
| role_specific | 3 | 0.100 | 0.333 | 0.154 |

These results suggest moderate agreement between the GLM classifier and annotator A. The classifier is therefore usable as a secondary label source, but human ratings remain primary. The estimate is limited by a single annotator and by very small support for cultural/motivational and role-specific questions. Role-specific questions were often labelled as another competency, and role-specific predictions were usually not role-specific according to the human labels. The original 60 questions were generated before Step B, whereas the additional 42 used the sidecar llm texts.

The preprocessing QA gate passed. The Phase 0 gate was recorded as passed on 2026-12-24.


## 5. Implementation

### 5.1 Shared LLM wrapper (Phase 0.1)

A single client, `LLMClient.complete`, is the only path to a language-model API. A *language-model API* is a paid remote service that returns text given a prompt. Centralising calls is required for RO3 so that baseline and treatment arms share the same model, logging, caching, and budget rules.

The client reads provider and model names from `configs/models.yaml`, prices from `configs/pricing.yaml`, and USD caps from `configs/budget.yaml`. A value marked `TBD` is rejected rather than replaced with a guessed default. Responses are stored in a disk cache keyed by model, decoding parameters, and a hash of the prompt. A cache hit is logged with `cache_hit=true` and `cost_usd=0`. Every call is appended to `experiments/<run_id>/llm_calls.jsonl`; each run writes `cost_summary.json`. Dry-run mode counts tokens and estimates cost without contacting a provider. Structured JSON answers are checked against a schema, with at most two retries.

As of 2026-12-22, OpenAI roles use `gpt-6-luna` with `reasoning_effort: none` on Chat Completions. Judge and classifier roles use Z.AI `glm-5.3-flash` with `temperature: 0.0`, `top_p: 0.95`, `reasoning_effort: low`, thinking enabled, and JSON mode `json_object`. Official Standard prices copied that day are $0.10 / $0.01 / $0.50 per 1M input / cached / output tokens for Luna, and $0.15 / $0.03 / $0.50 for GLM-5.3-Flash. Thinking tokens on GLM are billed as output. On 2026-12-23, `generation.max_tokens` was set to 4096 and `classifier.max_tokens` to 1024. After the completed pilot, `classifier.max_tokens` was raised to 2048. Extraction and judge caps remain TBD. Budget caps were later filled (`per_run_cap=5`, Phase 0 cap $5). OpenAI Chat Completions now send `max_completion_tokens` because Luna rejected `max_tokens` in live run `20261223-001351-p0-pilot-live`. The completed cost-logger pilot is reported in Section 4.9.

### 5.2 Raw data access (Phase 0.2)

`scripts/download_data.py` fetches the four source collections into `data/raw/` and marks the copies read-only. `src/qgen/data/loaders.py` reads those files without filtering or rewriting them. This separation keeps later anonymisation and pairing steps from editing the original dumps.

### 5.3 Pair construction and split freeze (Phase 0.4)

`scripts/build_pairs.py` verifies `PREPROCESSING_FREEZE.json`, reads the processed Djinni tables, and writes `data/splits/pairs.parquet` plus `data/splits/manifest.json`. Local embeddings use `embeddings.filter_model`. If the project interpreter cannot import sentence-transformers, `QGEN_EMBED_PYTHON` may point at another local interpreter that already has the package; the helper `scripts/embed_texts.py` still encodes with the configured model. `scripts/verify_splits.py` recomputes the pair-id hash and checks that `cv_id` and `jd_id` do not cross the dev/test boundary. Unit tests cover unique pairing, the group-split assertion, near-duplicate grouping, gold and human-eval flags, and hash mismatch failure.

### 5.4 Skill extractors (Phase 0.5)

`scripts/eval_skillspan.py` verifies the preprocessing freeze, runs one extractor variant, and writes `predictions.jsonl`, `metrics.csv`, and `cost_summary.json` under `experiments/<run_id>/`. The recorded hybrid loads `skill_model` and `knowledge_model` from `configs/extraction.yaml` and does not call an LLM. LLM prompts come from `prompts/extract_skills_v1.md` (SHA-256 `1e6d7f859b95591500adbbf93d1f2fa9bf88a4f0d635d5a9e68dd4d7a0bce9ce`). Sentences are batched eight at a time. Live LLM evaluation is refused unless `--live` is set. Test evaluation is refused while `chosen_extractor` is TBD. Unit tests cover lexical matching, strict versus relaxed F1, bootstrap intervals, hybrid union, single-task JobBERT names, and offset recovery.

### 5.5 Gap annotation packets (Phase 0.6)

`scripts/export_annotation_packets.py` verifies the preprocessing freeze and split hash, dry-runs extraction cost, and writes one JSONL and one CSV packet per annotator per batch. Requirement extraction is cached under `data/annotations/cache/`. Export refuses to run while `configs/extraction.yaml` leaves `chosen_extractor` as TBD. It accepts the recorded JobBERT hybrid and still refuses LLM extraction. `scripts/import_annotations.py` checks allowed labels and completeness against the blank packets, then writes long-format `data/annotations/gap_labels.parquet`. `scripts/compute_agreement.py` scores only the double-annotated pairs. Unit tests cover packet blinding, label validation, incomplete packets, shuffle reproducibility, and a hand-checked kappa value. Gold packets have not been written.

### 5.6 Metrics, statistics, and competency classifier (Phase 0.7)

`src/qgen/evaluation/metrics.py` implements the frozen metric definitions as pure functions. `src/qgen/evaluation/stats.py` implements paired tests, effect sizes, seeded bootstrap intervals, and Holm correction without SciPy. `scripts/make_validation_questions.py` samples 17 dev pairs and dry-runs the draft prompt. Live generation is refused until `max_tokens`, budget caps, and user approval are in place. `scripts/classify_questions.py` batches questions after a seeded shuffle and hashes the classifier prompt. `scripts/eval_classifier.py` will score classifier labels against human labels. Unit tests use hand-built similarity matrices, budgets, and mocked classifier calls.

### 5.7 Phase 0 pilot (Phase 0.8)

`scripts/pilot_p0.py` verifies the preprocessing freeze and split hash, samples at most 10 dev pairs, writes a dry-run estimate, and refuses a live run until `max_tokens`, budget caps, `.env`, and user approval are in place. A live run writes config snapshots, git hash, seeds, `llm_calls.jsonl`, `cost_summary.json`, and pilot metrics under `experiments/<run_id>/`, then optionally re-runs to check the cache. Completed artifacts are in `20261223-002314-p0-pilot-live` and `20261223-002852-p0-pilot-cache`. After that run, the dry-run classifier cap in the script was aligned to `classifier.max_tokens=2048`.


### 5.8 Instructed baseline prompt (Phase 1.1)

The primary comparator, `baseline_instructed`, is recorded in `prompts/baseline_instructed_v1.md`. The prompt asks the model to write N interview questions from the job description and the candidate CV, cover a balanced mix of technical, behavioural, situational, cultural/motivational, and role-specific topics, probe areas where the candidate's experience matches the job and areas where it falls short, and avoid repeating or paraphrasing earlier questions. Each question is limited to 40 words. The requested output is JSON of the form `{"questions": ["...", "..."]}`. The SHA-256 of the prompt file is `8b233202594fab72ea5de98543b691275d5f59f564b9be048dc65d9977b8aa62`.

The placeholders `{jd_text_llm}` and `{cv_text_llm}` are filled from the frozen cleaned columns `jd_text` and `cv_text`, because the planned Step B `*_llm` columns do not exist. The secondary `baseline_naive` prompt is recorded in `prompts/baseline_v1.md` (SHA-256 `9f72b99796de3f0d1933622cb950565c15678de839b059b8883f23dd5dd41c83`). It uses the same job description and CV, the same 40-word limit, and the same JSON form, but it does not instruct the model to cover the five competency types, probe matches and shortfalls, or avoid repetition. Both arms share N=10. No baseline questions have been generated. The Phase 0 competency budget still sums to 10.

`BaselineGenerator.generate` builds either baseline arm from the processed cleaned columns `cv_text_llm` and `jd_text_llm`. It validates the JSON response, retries at most twice, and logs a final failure. The cache key includes `repeat_id`. `generation_common.reasoning_effort` and `generation_common.max_tokens` remain TBD until the Phase 1 pilot.


## 6. Results

Twenty test pairs were selected for repeated baseline generation, stratified by tier and primary keyword with seed 42 (`data/splits/repeat20.json`). Repeats 1, 2 and 3 use provider seeds 43, 44 and 45. *Intraclass correlation* measures how consistently a metric agrees across repeats of the same pair. *Set-overlap* is the share of questions in one repeat that reappear in another repeat, either exactly or at a cosine-similarity threshold. The *coefficient of variation* is the standard deviation of a quantity divided by its mean. Live repeats 2 and 3 were generated for both arms. The nondeterminism comparison below was computed from repeats 2 and 3 only. Repeat 1 was generated later as the main Phase 1.3 test runs.

### Judge scores for baseline sets (Phase 1.6)

`prompts/judge_relevance_v1.md` asks the GLM judge for a 1–5 relevance score for each question and a 1–5 redundancy score for the whole set. *Spearman correlation* compares the rank order of two score lists. *Quadratic weighted kappa* measures agreement on an ordered scale and penalises larger disagreements more heavily. These judge scores are secondary. Human ratings remain the primary evidence, and Phase 3 will validate the judge against human ratings.

The live judge `20261224-p1-judge-r1-live` scored all 400 main test sets. Mean relevance was 4.12 for `baseline_naive` and 4.23 for `baseline_instructed`. Mean set redundancy was 1.90 and 1.95. The stability pass `20261224-p1-judge-stability-r2-live` re-judged 20 sets per arm. Relevance Spearman was 0.620 and relevance weighted kappa was 0.613. Redundancy Spearman was 0.250 and redundancy weighted kappa was 0.250. These stability figures describe agreement between two judge passes only.

### Automatic scoring of baseline sets (Phase 1.5)

`scripts/score_sets.py` scores each question set for validity, length, competency coverage, redundancy and automatic relevance. Redundancy and automatic relevance use the local evaluation encoder `BAAI/bge-large-en-v1.5`. Competency coverage uses GLM classifier labels. The scorer does not use the arm name when computing metrics. Local redundancy and relevance, and live classifier coverage, were computed for the 80 live repeat sets (`experiments/20261224-p1-score-classifier-live`). The main Phase 1.3 test runs were later generated as `20261224-011546-p1-naive-main-live` and `20261224-011827-p1-instructed-main-live`, each with 200 successful test sets. Those main runs have not yet been scored.

| run | valid | coverage fraction | L1 budget deviation | normalised entropy | redundancy tau 0.8 | mean pairwise cosine | relevance JD | relevance CV |
|---|---|---|---|---|---|---|---|---|
| `20261224-005038-p1-naive-r2-live` | 20/20 | 0.66 | 6.90 | 0.618 | 0.004 | 0.606 | 0.589 | 0.550 |
| `20261224-005102-p1-naive-r3-live` | 20/20 | 0.65 | 7.00 | 0.593 | 0.000 | 0.600 | 0.590 | 0.548 |
| `20261224-005125-p1-instructed-r2-live` | 20/20 | 0.79 | 5.80 | 0.719 | 0.000 | 0.611 | 0.605 | 0.567 |
| `20261224-005148-p1-instructed-r3-live` | 20/20 | 0.86 | 4.30 | 0.812 | 0.002 | 0.610 | 0.605 | 0.570 |

These figures come from each run's `analysis/metrics_per_set.csv`. They describe the 20-pair repeat subset and are not the main test-set results.

### Nondeterminism across baseline repeats (Phase 1.4)

Per-metric mean, within-pair SD, and ICC(A,1) across repeats: coverage_fraction mean/sd/icc baseline_instructed 0.825000/0.063640/0.054299, baseline_naive 0.655000/0.077782/0.471092; l1_budget_deviation mean/sd/icc baseline_instructed 5.050000/1.626346/0.016783, baseline_naive 6.950000/1.060660/0.636943; mean_pairwise_similarity mean/sd/icc baseline_instructed 0.610362/0.011695/0.560797, baseline_naive 0.603275/0.010946/0.824802; normalised_entropy mean/sd/icc baseline_instructed 0.765527/0.087965/0.141487, baseline_naive 0.605530/0.077710/0.707932; redundancy_tau_0.6 mean/sd/icc baseline_instructed 0.563333/0.084853/0.507922, baseline_naive 0.525000/0.084067/0.663734; redundancy_tau_0.7 mean/sd/icc baseline_instructed 0.108333/0.033784/0.406343, baseline_naive 0.102222/0.020428/0.851060; redundancy_tau_0.8 mean/sd/icc baseline_instructed 0.001111/0.001571/0.000000, baseline_naive 0.002222/0.003143/0.000000; redundancy_tau_0.9 mean/sd/icc baseline_instructed 0.000000/0.000000/TBD, baseline_naive 0.000000/0.000000/TBD; relevance_cv mean/sd/icc baseline_instructed 0.568538/0.012774/0.958595, baseline_naive 0.549000/0.010330/0.975677; relevance_jd mean/sd/icc baseline_instructed 0.604677/0.011122/0.846532, baseline_naive 0.589296/0.008131/0.912153.
Exact set-overlap between repeat pairs: baseline_instructed=0.000000, baseline_naive=0.005000.
Cosine set-overlap at tau=0.75: baseline_instructed=0.735000, baseline_naive=0.770000.
Coefficient of variation of question count: baseline_instructed=0.000000, baseline_naive=0.000000; mean question length: baseline_instructed=0.046164, baseline_naive=0.046597.
Live repeat outputs were not byte-identical for 40 of 40 pair-arm groups.

Source: `experiments/20261224-p1-nondeterminism/analysis/nondeterminism.csv`.

## 7. Discussion
TBD

## 8. Threats to validity

OpenAI positions `gpt-6-luna` for focused, high-volume tasks such as field extraction. Baseline and treatment share this generator, so the comparison remains fair, but absolute question quality may be lower than with a flagship generator. GLM-5.3-Flash keeps always-on thinking. Judge and classifier temperature is pinned to 0.0. Z.AI’s OpenAI-compatible documentation lists temperature as an open interval `(0, 1)` and states that `temperature = 0` is not applicable, so live calls may reject or remap this pin. The same GLM pins are used for every judged item. Human ratings remain the primary evidence; GLM scores stay secondary and must be checked against humans. Pair tiers are constructed from keyword agreement and embedding similarity; they are not human fit labels. The preprocessing PII gate remained failed after the 2026-12-23 retry, and Djinni Step B is still unapproved, so later LLM use of these texts still requires the open audit. SkillSpan validation now includes lexical, NER, and the JobBERT hybrid on dev. LLM scores remain unmeasured. JobSpanBERT has no released extraction head in this setup. The recorded extractor is the JobBERT hybrid. Test-set scores for that extractor remain TBD. Gold packets have not yet been exported, so human gap labels, kappa, and adjudication outcomes remain unmeasured. The hybrid and NER strict intervals overlap, so the higher hybrid point estimate is not treated as a proven improvement. Classifier validation questions have not been generated, so competency-classifier accuracy is unmeasured. The Phase 0 cost logger was verified on live run `20261223-002314-p0-pilot-live` and cache re-run `20261223-002852-p0-pilot-cache`. That pilot used a draft prompt, GLM labels without human validation, and the pairing embedding model for supporting metrics. Those figures must not be treated as Phase 1 baseline results. Other threats remain TBD until the experimental phases run.

## 9. Conclusion & future work
TBD

## 10. References
TBD

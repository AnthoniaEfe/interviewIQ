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

Human annotators receive blinded packets. Each row contains `pair_id`, `requirement_id`, `requirement_text`, anonymised `cv_text`, and blank `label`, `evidence_span`, and `added_by_annotator` fields. Packets omit sampling tier, extractor metadata, and any model prediction. Row order is shuffled with a recorded seed. Requirements are proposed by the extractor chosen in Phase 0.5. That choice is the JobBERT hybrid, which uses no LLM.

Each human annotation task is capped at 50 rows (`configs/annotation.yaml`). On 2026-12-26 the gold gap task was restructured before any labels existed. Export now samples 50 requirements from the 40 gold-dev pairs with seed 42, spreading the sample across pairs. Both annotators label that same 50-row sample, so the double-annotated set is the whole task. Test-gold labelling, if done later, is a separate task of at most 50 rows. This is a dated deviation from the registered plan to label every requirement on 40 gold-dev and 60 test-gold pairs. Phase 2.3 gold metrics will be computed on the labelled sample only. Because the sample is small, F1 intervals are expected to be wide, and the result is treated as a selection aid rather than a precise ranking.

The 2026-12-25 export had written 3,119 requirements across 100 gold pairs. Annotator A then received 3,119 blank rows and annotator B received 892 blank rows on 30 pairs. Those oversized packets are archived under `data/annotations/packets_full_20261225/`. The requirement inventory remains in `data/annotations/gap_requirements.jsonl`. The 2026-12-26 re-export keeps seed 42 and writes one 50-row packet per annotator. The sample covers all 40 gold-dev pairs: 30 pairs contribute one requirement and 10 pairs contribute two. The two annotators receive the same requirement ids in different shuffled orders. The sample manifest is `data/annotations/gap_annotation_sample.json`. No language-model call was made, and no STRENGTH, PARTIAL, or GAP label was assigned. Human labels, kappa, and adjudication remain TBD.

*Cohen’s kappa* measures agreement between two raters after subtracting the agreement expected by chance. After labels exist, agreement on the 50 double-annotated rows will report kappa, percent agreement, a 3×3 confusion matrix, and an adjudication file of disagreements. Those quantities remain TBD. Draft guidelines with synthetic examples are in `docs/annotation_guidelines/gap_labels.md`.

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

### 4.10 Baseline definitions (Phase 1)

This subsection records the Phase 1 baseline definitions. The report skeleton numbers Methodology as Section 4, so the requested method items appear here rather than as 3.6.

A *baseline* is a comparison method that later treatment results must beat. Two baseline arms were frozen before any treatment code was written. Both arms receive the same cleaned inputs: `cv_text_llm` and `jd_text_llm` from `data/splits/pair_llm_texts.parquet`. Both arms use the same generator, `gpt-6-luna`, with `reasoning_effort=none`, `temperature=1.0`, `max_tokens=559`, `N=10` questions, and a 40-word limit per question (`configs/generation_common.yaml`, SHA-256 `c11bb132b38dbd85e36fcbc812caf921a967a4be910a0aa3d1e80164fae56a44`). The provider seed is `42 + repeat_id`, so repeat 1 uses seed 43, repeat 2 uses seed 44, and repeat 3 uses seed 45. At most two retries are allowed after a failed parse.

*Reasoning effort* controls how many hidden thinking tokens a model may spend before answering. The Phase 1.2 pilot compared `none` and `low` on dev pairs at temperature 1.0. Both settings parsed successfully. The predeclared rule then preferred fewer length stops and lower cost, and a remaining tie selected `none` (`docs/pilot_baseline.md`; evaluation run `20261224-002152-p1-pilot-t1-eval-live`). Shared `max_tokens=559` was set as 1.5 times the observed p95 output length in that pilot.

`baseline_naive` is the secondary comparator. Its prompt asks only for N interview questions from the job description and CV, with the word limit and JSON form, and does not mention competency coverage, strengths, gaps, or repetition (`prompts/baseline_v1.md`, file SHA-256 `2d4b5c90b668554aa3148881d7c8592b8d42c287706ce5122ad2502eab53af4d`).

`baseline_instructed` is the primary comparator. Its prompt uses the same inputs and output contract, and it also asks the model to cover a balanced mix of technical, behavioural, situational, cultural/motivational and role-specific topics, to probe matches and shortfalls, and to avoid repeating or paraphrasing earlier questions (`prompts/baseline_instructed_v1.md`, file SHA-256 `6bf9c28cfae8bd97447853ce0e70b28657cef463733c01764b1ed13de7ea691a`). The instructed arm is the primary comparator because a later treatment claim is meaningful only if the treatment beats a well-prompted language model. A gain over the naive arm alone could be explained by ordinary prompt instructions. Both frozen prompts are reproduced in the Appendix. The freeze record is `configs/baseline_v1.freeze.json` (SHA-256 `6463957c0bc4f3e9a4c73242571a1b9c20b3a2c816c68a14939ef6de4b22a811`).

### 4.11 Experimental design (Phase 1)

This subsection records the Phase 1 experimental design.

The frozen pair table contains 300 CV–JD pairs: 100 dev pairs and 200 test pairs, with no shared `cv_id` or `jd_id`. The pair-id hash is `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311` (`data/splits/manifest.json`). The test split contains 66 strong pairs, 67 partial pairs, and 67 weak pairs. These tiers are sampling strata, not gold fit labels. Fifty test pairs are reserved for later human evaluation and do not overlap the 60 test gold pairs.

Phase 1 generation used the 200 test pairs only. Repeat 1 is the main test run for each arm. A 20-pair subset, stratified by tier and primary keyword with seed 42, was generated again as repeats 2 and 3 (`data/splits/repeat20.json`). The freeze nondeterminism analysis compares repeats 1, 2 and 3 (`experiments/20261224-p1-nondeterminism-r123/analysis/nondeterminism_manifest.json`). An earlier analysis, `20261224-p1-nondeterminism`, compared repeats 2 and 3 only and is retained as a historical run.

Dev pairs were used only for the Phase 1.2 calibration pilot. Treatment arms have not been generated. Treatment results remain TBD.

### 4.12 Metrics and judge (Phase 1)

This subsection records the Phase 1 metrics and judge.

Each metric is defined so that a non-specialist reader can interpret the later tables.

*Automatic relevance* is the mean cosine similarity between a question and the job description, or between a question and the CV. Cosine similarity is near 1 when two texts point in a similar semantic direction and near 0 when they do not. These scores use the local encoder `BAAI/bge-large-en-v1.5`. [CITATION NEEDED: sentence embeddings and cosine similarity]

*Judge relevance* is the mean of per-question scores from 1 to 5 assigned by `glm-5.3-flash` using `prompts/judge_relevance_v1.md` (SHA-256 `11c6cdf9e218f9906647bb46c0bcb140077dc8856eb9773257f8a7d32f4f1ef7`). A score of 1 means unrelated to this candidate and this job; a score of 5 means clearly relevant to both. The same judge also scores whole-set redundancy from 1 to 5. Judge scores are secondary. Human relevance and preference remain TBD, and the judge has not yet been validated against human ratings.

*Coverage fraction* is the share of the five competency dimensions that appear at least once in a set. *L1 budget deviation* is the sum of absolute differences between observed competency counts and the target budget of 3 technical, 2 behavioural, 2 situational, 1 cultural/motivational, and 2 role-specific questions. A lower L1 value means the mix is closer to that target. *Normalised entropy* measures how evenly questions are spread across the five dimensions, scaled so that 1 is a perfectly even mix. Coverage labels come from `glm-5.3-flash` with `prompts/classify_competency_pilot.md` (SHA-256 `5b351da8fe44d3d595bb86b343bf12bb142009b1aec9779b749847dca92df70b`). That prompt is the frozen Phase 1 scoring copy of `prompts/classify_competency_v2.md`. The Phase 0 validation against annotator A used the v2 prompt.

*Redundancy rate* is the share of question pairs in a set whose cosine similarity is at least a threshold tau. It is reported at tau = 0.6, 0.7, 0.8 and 0.9. *Mean pairwise cosine* is the average similarity among questions in the same set. Higher values mean the questions are more alike.

*Words per question* is the mean word count of the ten questions in a set. *Cost per set* is the logged generation cost in USD for that set.

A *bootstrap 95% confidence interval* resamples CV–JD pairs with replacement and records the range that contains the middle 95% of resampled means. Phase 1 intervals use 10,000 draws and seed 42 (`20261224-p1-baseline-summary`). No hypothesis test is reported in Phase 1. Human preference remains TBD. [CITATION NEEDED: bootstrap confidence intervals]

### 4.13 Profile extraction (Phase 2.1)

A *profile* is a structured JSON summary of one CV or one job description. Later gap analysis is intended to read these fields rather than the raw documents.

Each unique CV is sent once to `gpt-6-luna` with `prompts/profile_cv_v1.md` (SHA-256 `b9a7230cb86652577db9463f08305517e43e760ede5207b3bae8317187e2a91d`) and a strict JSON schema. Each unique JD is first scanned by the recorded JobBERT hybrid extractor. One LLM call with `prompts/profile_jd_v1.md` (SHA-256 `6dc1d6940ad0dc250a2211b24772f5d97b4e3bec2b1ccd651e0b0b743871b337`) then labels type, must/nice priority, minimum years, and level. The model may add a missed requirement only when that text appears verbatim in the JD; those rows are stored with `llm_added=true`. Documents are not batched together. Extraction uses `reasoning_effort=none`. Profiles are cached by document hash.

Dry-run `20261224-104821-p2-profile-dry` counted 300 CVs and 300 JDs from the 300 frozen dev and test pairs, 633,928 input tokens, and 9,166 extractor candidate requirements (mean 30.55 per JD). A later 10-document dry-run, `20261224-121017-p2-profile-dry`, estimated 8,885 input tokens and an upper-bound cost of $0.0418485 at cap 8192. Live pilot `20261224-121039-p2-profile-live` then extracted 5 CVs and 5 JDs for $0.006065; all 10 replies were schema-valid and finished with `finish_reason=stop`. The observed pilot p95 output was 1,609 tokens, so the first full-run cap was set to 2,414. That cap truncated two JDs. A raise to 4,096 still truncated six long JDs. The completing live run used cap 8,192.

Thirty CVs were sampled for manual spot-check with seed 42. The review page is `data/annotations/cv_profile_spotcheck.html`. Manual fidelity marks remain TBD.

### 4.14 Gap computation (Phase 2.2)

A *gap matrix* labels every job requirement as STRENGTH, PARTIAL, or GAP against the candidate CV. STRENGTH means the CV clearly meets the requirement. PARTIAL means related or insufficient evidence. GAP means no evidence.

Four methods share one interface. The lexical method scores TF-IDF cosine similarity between a requirement and CV sentences. The embedding method does the same with sentence vectors from `sentence-transformers/all-MiniLM-L6-v2`. The LLM method sends all requirements and compact CV text in one `gpt-6-luna` call with `prompts/gap_llm_v1.md` (SHA-256 `7706d5b6b910687134f3e3ddb5b53e3a350bd87970ab6e62a15194c0eb937a67`) and `reasoning_effort=none`. The hybrid method, marked as a novel combination, lets the lexical score decide clear cases and calls the LLM only for requirements inside an uncertainty band. Each hybrid row records whether lexical matching or the LLM decided, and the matrix records the share of requirements sent to the LLM. Every row stores a CV evidence snippet.

Score thresholds and the hybrid band in `configs/gap.yaml` remain TBD until Phase 2.3 tuning on the gold gap set. No gap-method F1 has been measured.

### 4.15 Gap-method evaluation design (Phase 2.3)

Phase 2.3 compares gap methods on development material only. *Macro-F1* is the unweighted mean of STRENGTH, PARTIAL, and GAP F1. *GAP recall* is the share of gold GAP rows that a method also labels GAP. *Cohen's kappa* here compares a method with the adjudicated gold labels after correcting for chance agreement. Bootstrap 95% intervals resample gold pairs, with 10,000 draws and seed 42. Because the development gold set has 40 pairs, confidence-interval widths are reported and the best grid cell is treated as an overfitting risk rather than a confirmed ranking.

The search grid is capped at 30 configurations and is logged in full. It varies the lexical variant (`tfidf` or `bm25`), lexical and embedding thresholds, and hybrid band and partial thresholds. JobFit validation maps each gap matrix to `fit = sum(w_label * importance) / sum(importance)` with default weights STRENGTH 1, PARTIAL 0.5, and GAP 0, then compares that scalar with `skills_match`, `experience_level_match`, and `overall_fit` using Spearman correlation and mean absolute error. Bootstrap resampling is over CVs. The double-rated JobFit agreement from preprocessing is the reported ceiling. JobFit test pairs and test-gold labels are reserved for a later step and were not read.

Dry-runs `20261224-114619-p2-gapdev` and `20261224-114619-p2-jobfit-dev` counted tokens only. The 40 development gold pairs contained 1,252 extractor requirements. One LLM gap call per gold pair used 77,674 input tokens (input-only $0.0077674). The 500 JobFit validation pairs used 2,172,002 input tokens (input-only $0.2172002). A hybrid worst case that sends every requirement to the LLM, times six gold grid bands, adds 240 gold calls and 500 JobFit calls. Combined input-only worst case is $0.4887722. Those dry-runs left output tokens and full USD as TBD because `extraction.max_tokens` was then unset.

On 2026-12-26 the dry-run was repeated as `20261226-090709-p2-gapdev` and `20261226-090709-p2-jobfit-dev` with an extraction/gap output cap of 8192. That cap was later moved from `configs/models.yaml` to `configs/extraction.yaml` `llm_max_tokens` so the Phase 1 freeze hash of `models.yaml` could be restored. The numeric cap itself did not change. The gold set still has 40 pairs and 1,252 requirements. Gold LLM input tokens are 71,848, with an upper-bound cost of $0.1710248. The gold hybrid worst case is 240 calls and $1.0261488. JobFit validation still has 500 pairs; LLM and hybrid worst-case upper bounds are $2.2652002 each. Adding the four upper bounds gives $5.727574, which is above the $5 per-run cap, so a later live all-methods run would need a split or an explicit cap decision. The logged grid now has 21 cells. Gold F1, JobFit correlations, and the selected method remain TBD. A live `--live` attempt stopped because `data/annotations/gap_labels.parquet` is absent. No live gap-LLM call was made. The selection rule is recorded in `docs/preregistration_phase2.md`.

### 4.16 Gap-aware candidate pools (Phase 2.4)

A *candidate pool* is a larger set of generated questions than the final interview set. Later selection keeps N questions from that pool. For each competency dimension, the pool requests M = α × quota questions, with default α = 2 from `configs/treatment.yaml`. The shared generation settings stay those in `configs/generation_common.yaml`. The per-question output cap is `generation_common.max_tokens / n_questions`. A pool call that asks for M questions uses `ceil(per_question_cap × M)` output tokens. Model, reasoning effort, and temperature are not changed.

The treatment prompt uses compact CV and JD profile fields plus gap-matrix evidence snippets. It does not receive the full CV or JD text. Three ablation switches reuse the same generator: `nogap` keeps the budget and drops gap labels, `nobudget` keeps the gap matrix and drops dimension quotas, and `instructed` reuses `prompts/baseline_instructed_v1.md` with N replaced by M. Invalid JSON is retried. A budgeted pool regenerates only under-filled dimensions, at most twice, and logs any remaining shortfall. No live pool was generated in this step, so parse rates and pool cost remain TBD.

### 4.17 Competency budget (Phase 2.5)

A *competency budget* is the target number of final questions in each of the five interview dimensions. The default quotas are 3 technical, 2 behavioural, 2 situational, 1 cultural/motivational, and 2 role-specific, which sum to the shared set size N=10. The budget layer groups a labelled candidate pool by dimension and then fills those quotas. If a dimension is still short, the recorded order is to regenerate that dimension, then to borrow the highest-scoring unused leftover from another dimension that has already met its own quota. Each borrow or remaining gap is logged as `budget_shortfall`. A borrowed question keeps its original competency label so later coverage scores are not rewritten. This step made no language-model calls, so live budget-compliance rates remain TBD.

### 4.18 Redundancy filter and threshold calibration (Phase 2.6)

*Semantic redundancy* means two questions are so similar that asking both would add little new interview evidence. Similarity is cosine similarity of sentence embeddings from `embeddings.filter_model`. The treatment filter rejects a candidate when its maximum similarity to any already accepted question is strictly greater than a threshold. The fixed mode uses one global tau. The adaptive mode uses the tau of the candidate's own competency dimension. Those numbers are fitted only after human labels exist: the global tau maximises F1, and each dimension tau is shrunk toward the global value by `w = n_d / (n_d + k)` with `k = 10`. Calibration sampling draws same-dimension pairs from development pools, stratified by dimension and hidden cosine band. The internal sample size is 300. The human labelling task is capped at 50 rows and is double-labelled. Annotators do not see scores or arm names. Development pools were not generated in this step. Dry-run `20261226-100612-p2-pool-nogap-dry` estimated 100 first-pass `nogap` pool calls for the 100 development pairs, with an upper bound of $0.2503155 if every pool regenerates twice. Fitted thresholds, kappa, and precision/recall remain TBD.

### 4.19 Competency-weighted selection (Phase 2.7)

A *selector* chooses the final N questions from a labelled candidate pool. *Relevance* is the mean cosine similarity of a question embedding to the job-description embedding and the CV embedding. *Maximal Marginal Relevance (MMR)* scores a candidate as `lambda * relevance - (1 - lambda) * max similarity to questions already selected`. A higher lambda favours relevance; a lower lambda favours diversity. *Competency-weighted MMR* multiplies the relevance term by a configured weight for the question's competency dimension, and, when present, its gap label and requirement priority. Greedy budget fill takes the most relevant remaining questions in each quota. Ties break by higher score, higher relevance, earlier pool position, then question identifier. Each candidate is logged with its score components and the reason it was selected or rejected.

Selector tuning uses only cached development pools. The registered grid is greedy budget fill, plain MMR at lambda in {0.5, 0.6, 0.7, 0.8, 0.9}, and competency-weighted MMR at those lambda values with four priority-weight sets. Automatic metrics for the shortlist use `embeddings.filter_model`. The automatic composite is `0.5 * (relevance_jd + relevance_cv) + coverage_fraction - redundancy_tau_0.8 - l1_budget_deviation / (2N)`. The top five cells are judged on a seeded 40-pair development subset. The judge composite is `mean_relevance / 5 + (5 - set_redundancy) / 5 + coverage_fraction`. Both composites were registered before any selection scores were computed. Cached development pools are not yet present, so lambda, weights, the chosen selector, shortlist scores, and judge costs remain TBD.

### 4.20 Treatment pipeline and development pilot dry-run (Phase 2.8)

The treatment pipeline loads cached CV and JD profiles, computes a gap matrix when the arm needs one, generates a candidate pool, allocates the competency budget, filters redundant questions, and selects the final set. Each output stores provenance: the pool, accepted and rejected questions with reasons, and scores. At start, the runner checks that split pair ids equal the Phase 1 manifest, that `configs/generation_common.yaml` matches the Phase 1 freeze hash, and that the classifier, judge, and metric hashes still match `experiments/BASELINE_FREEZE.json`.

Dry-run `20261226-154417-p2-pilot-dry` estimated 10 development pairs for `treatment_full` and `instructed_plus_filter`. First-pass generation was 20 calls, 58,887 input tokens, and $0.0170687. Extraction used the cached profiles, so extraction calls and cost were 0. Because the gap method is unselected, the `treatment_full` prompt was sized with a lexical gap proxy, and the gap LLM upper bound for those 10 pairs was 10 calls, 16,597 input tokens, and $0.0426197. The combined first-pass upper bound is $0.0596884. Parse rate, pool sizes, shortfalls, regeneration rate, latency of live calls, p95 pool output tokens, and filter rejection rates remain TBD. Pool `max_tokens` stays at the current scaled cap of 1,118 until a live p95 is measured. `configs/treatment_v1.freeze.json` records the current hashes with status `incomplete`.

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

`scripts/export_annotation_packets.py` verifies the preprocessing freeze and split hash, dry-runs extraction cost, and writes one JSONL and one CSV packet per annotator. Requirement extraction is cached under `data/annotations/cache/`. Export refuses to run while `configs/extraction.yaml` leaves `chosen_extractor` as TBD. It accepts the recorded JobBERT hybrid and still refuses LLM extraction. It also refuses a human packet larger than `configs/annotation.yaml` `max_human_annotation_rows`. The 2026-12-26 re-export samples 50 gold-dev requirements and writes the blank packets described in Section 4.7. `scripts/export_gap_labeler.py` embeds those packets into `data/annotations/gap_labeler_A.html` and `data/annotations/gap_labeler_B.html`. Each page shows the CV beside one requirement, records STRENGTH, PARTIAL, or GAP plus an evidence span, and downloads completed CSVs with the original packet filenames. `scripts/import_annotations.py` checks allowed labels and completeness against the blank packets and the sampled requirement ids, then writes long-format `data/annotations/gap_labels.parquet`. `scripts/compute_agreement.py` scores the sampled rows labelled by both annotators. Unit tests cover packet blinding, label validation, incomplete packets, shuffle reproducibility, the 50-row cap, a hand-checked kappa value, and labeler-page embedding.

### 5.6 Metrics, statistics, and competency classifier (Phase 0.7)

`src/qgen/evaluation/metrics.py` implements the frozen metric definitions as pure functions. `src/qgen/evaluation/stats.py` implements paired tests, effect sizes, seeded bootstrap intervals, and Holm correction without SciPy. `scripts/make_validation_questions.py` samples 17 dev pairs and dry-runs the draft prompt. Live generation is refused until `max_tokens`, budget caps, and user approval are in place. `scripts/classify_questions.py` batches questions after a seeded shuffle and hashes the classifier prompt. `scripts/eval_classifier.py` will score classifier labels against human labels. Unit tests use hand-built similarity matrices, budgets, and mocked classifier calls.

### 5.7 Phase 0 pilot (Phase 0.8)

`scripts/pilot_p0.py` verifies the preprocessing freeze and split hash, samples at most 10 dev pairs, writes a dry-run estimate, and refuses a live run until `max_tokens`, budget caps, `.env`, and user approval are in place. A live run writes config snapshots, git hash, seeds, `llm_calls.jsonl`, `cost_summary.json`, and pilot metrics under `experiments/<run_id>/`, then optionally re-runs to check the cache. Completed artifacts are in `20261223-002314-p0-pilot-live` and `20261223-002852-p0-pilot-cache`. After that run, the dry-run classifier cap in the script was aligned to `classifier.max_tokens=2048`.


### 5.8 Instructed baseline prompt (Phase 1.1)

The primary comparator, `baseline_instructed`, is recorded in `prompts/baseline_instructed_v1.md`. The prompt asks the model to write N interview questions from the job description and the candidate CV, cover a balanced mix of technical, behavioural, situational, cultural/motivational, and role-specific topics, probe areas where the candidate's experience matches the job and areas where it falls short, and avoid repeating or paraphrasing earlier questions. Each question is limited to 40 words. The requested output is JSON of the form `{"questions": ["...", "..."]}`. The SHA-256 of the prompt file is `6bf9c28cfae8bd97447853ce0e70b28657cef463733c01764b1ed13de7ea691a`. The body SHA-256 recorded in `configs/generation_common.yaml` is `8b233202594fab72ea5de98543b691275d5f59f564b9be048dc65d9977b8aa62`.

The placeholders `{jd_text_llm}` and `{cv_text_llm}` are filled from the sidecar columns `cv_text_llm` and `jd_text_llm`. The secondary `baseline_naive` prompt is recorded in `prompts/baseline_v1.md`. The body SHA-256 values recorded in `configs/generation_common.yaml` are `9f72b99796de3f0d1933622cb950565c15678de839b059b8883f23dd5dd41c83` for the naive prompt and `8b233202594fab72ea5de98543b691275d5f59f564b9be048dc65d9977b8aa62` for the instructed prompt. Both arms share N=10. The Phase 0 competency budget still sums to 10.

`BaselineGenerator.generate` builds either baseline arm from the processed cleaned columns `cv_text_llm` and `jd_text_llm`. It validates the JSON response, retries at most twice, and logs a final failure. The cache key includes `repeat_id` and `arm`. After the Phase 1.2 pilot, `generation_common.reasoning_effort` is `none`, `temperature` is `1.0`, and `max_tokens` is `559`.

### 5.9 Baseline generation, scoring, and summary modules (Phase 1)

`scripts/run_baseline.py` generates one arm on a split or on a named pair list and writes `experiments/<run_id>/all_sets.jsonl`. `scripts/calibrate_pilot.py` records the Phase 1.2 pilot. `scripts/score_sets.py` computes validity, automatic relevance, redundancy, and, when classifier labels exist, coverage, L1 deviation, and entropy. `scripts/judge_sets.py` writes blinded judge scores. `scripts/analyze_nondeterminism.py` compares repeated sets. `scripts/summarize_baseline.py` writes the descriptive Phase 1 summary. Figure and table readers for F3, F4, F7, and T4 can load the baseline files; those figures and tables are rendered only on request.

### 5.10 Profile extraction and spot-check (Phase 2.1)

`scripts/build_profiles.py` extracts one profile per unique CV and JD on the frozen dev and test splits. Profiles are cached under `data/processed/profiles/`. `scripts/export_cv_spotcheck.py` rebuilds `data/annotations/cv_profile_spotcheck.html` from the seeded 30-CV sample and the cached profiles. The page shows CV text beside skills, experience, education, responsibilities, domain, seniority, and soft skills, and it downloads a checklist CSV.

### 5.11 Gap-aware pool generation (Phase 2.4)

`src/qgen/prompting/gap_prompt.py` builds the pool prompts. `src/qgen/generation/pool.py` estimates tokens, calls the shared LLM client, validates JSON and dimension counts, and writes shortfalls to `pool_shortfalls.jsonl`. Cache keys include the pool variant and `repeat_id`. Unit tests cover the token estimate, quota validation, the regeneration path, and cache separation by variant and repeat.

### 5.12 Gap-method evaluation (Phase 2.3)

`scripts/eval_gap.py` refuses `--split test` and JobFit test. Dry-run is the default. Requirement spans from the recorded JobBERT hybrid extractor are cached under `data/interim/gap_spans/`. Gold requirement identifiers use the same pair-level scheme as the annotation packets. Live scoring writes per-class metrics, confusion matrices, grid logs, and JobFit comparison tables under `experiments/<run_id>/`. Method selection reads a YAML `selection_rule` block from `docs/preregistration_phase2.md` and writes the winner into `configs/gap.yaml` only after that live scoring. Unit tests cover the test-split refusal, synthetic gold metrics, the 30-cell cap, default fit scores, JobFit MAE, and the selection helper.

### 5.13 Competency budget (Phase 2.5)

`src/qgen/diversity/budget.py` loads quotas through `configs/treatment.yaml` and rejects a budget that misses a dimension or does not sum to N. `allocate` returns ranked candidate lists for each dimension. `apply_budget` fills the quotas, accepts an optional regenerator callback, borrows leftovers only after regeneration, and writes a compliance report. Unit tests cover exact quotas, the regenerate path, the borrow path, an unfilled shortfall, and invalid budgets. No live pool was filled in this step.

### 5.14 Redundancy filter and calibration (Phase 2.6)

`src/qgen/diversity/redundancy.py` caches local filter-model embeddings, computes pairwise cosine similarity, and applies the fixed or adaptive rejection rule. `scripts/make_redundancy_calibration.py` dry-runs development pool generation, and writes a blinded calibration task only after those pools exist. `scripts/import_redundancy_labels.py` checks completed packets. `scripts/fit_thresholds.py` writes `configs/thresholds.yaml` with the source hash and sample sizes. Unit tests use fixture vectors with known similarities. Live pool generation was not started.

### 5.15 Question selectors (Phase 2.7)

`src/qgen/diversity/mmr.py` implements the MMR score and the priority-weight product. `src/qgen/diversity/select.py` implements `GreedyBudget`, `MMR`, and `CompetencyWeightedMMR` behind one `Selector` interface. Weights, the lambda grid, and the registered composites live in `configs/treatment.yaml`. `scripts/tune_selection.py` refuses the test split and refuses to run when cached development pools are missing. Judge scoring of the shortlist is dry-run by default and needs `--live --approved`. Winners are written to `configs/treatment.yaml` only after those judge scores exist. Unit tests cover a hand-built MMR similarity matrix, quota enforcement, deterministic tie-breaking, and a constructed example where weighted and plain MMR choose different first questions. The selected selector, lambda, and weight set remain TBD.

### 5.16 Treatment pipeline (Phase 2.8)

`src/qgen/pipeline/treatment.py` runs one arm for one pair. `scripts/run_treatment.py` accepts `--arm`, `--split`, `--limit`, `--repeat-id`, `--dry-run`, and `--run-name`. Dry-run is the default. Live generation needs `--live --approved` and still refuses TBD gap, threshold, and selector values. Arm configs live under `configs/arms/`. Unit tests check the Phase 1 contracts, the ten arm files, the incomplete freeze, and a one-pair dry-run. The live pilot was not started.

## 6. Results

### 6.1 Baseline (Phase 1)

This subsection records the Phase 1 baseline results. The report skeleton numbers Results as Section 6, so the requested baseline results appear here rather than as 5.1.

This section reports the frozen Phase 1 baselines. Treatment results remain TBD. No hypothesis test is reported. Differences between the two baseline arms are descriptive and do not support a claim that one arm is better. All measured values below cite `20261224-p1-baseline-summary` unless another run ID is named. The Phase 1.9 hash freeze is `experiments/BASELINE_FREEZE.json`, checked by `scripts/verify_baseline_freeze.py`.

#### Setup

| item | value | source |
|---|---|---|
| test pairs | 200 | `data/splits/manifest.json` |
| questions per set | 10 | `configs/generation_common.yaml` |
| generator | `gpt-6-luna` | `configs/generation_common.yaml` |
| reasoning effort / temperature / max tokens | `none` / `1.0` / `559` | `configs/generation_common.yaml` |
| word limit | 40 | `configs/generation_common.yaml` |
| repeat-1 seed | 43 | main-run manifests |
| generation config hash | `c11bb132b38dbd85e36fcbc812caf921a967a4be910a0aa3d1e80164fae56a44` | `configs/generation_common.yaml` |
| freeze file hash | `6463957c0bc4f3e9a4c73242571a1b9c20b3a2c816c68a14939ef6de4b22a811` | `configs/baseline_v1.freeze.json` |
| naive main run | `20261224-011546-p1-naive-main-live` | 200/200 sets |
| instructed main run | `20261224-011827-p1-instructed-main-live` | 200/200 sets |
| summary run | `20261224-p1-baseline-summary` | descriptive means and intervals |

#### Metric table

Values are mean (SD) [bootstrap 95% CI] on the 200 test pairs. The source is `experiments/20261224-p1-baseline-summary/analysis/summary.json`, which reads scores from the two main runs, judge scores from `20261224-p1-judge-r1-live`, and classifier labels from `20261224-p1-score-main-classifier-live`.

| metric | baseline_naive | baseline_instructed | instructed minus naive |
|---|---|---|---|
| automatic JD relevance | 0.5903 (0.0302) [0.5861, 0.5945] | 0.6020 (0.0310) [0.5977, 0.6063] | 0.0117 (0.0203) [0.0089, 0.0145] |
| automatic CV relevance | 0.5627 (0.0636) [0.5537, 0.5713] | 0.5799 (0.0584) [0.5717, 0.5878] | 0.0172 (0.0212) [0.0142, 0.0201] |
| judge relevance | 4.1225 (0.7236) [4.0200, 4.2180] | 4.2260 (0.5690) [4.1440, 4.3020] | 0.1035 (0.5421) [0.0310, 0.1780] |
| coverage fraction | 0.6510 (0.1816) [0.6260, 0.6760] | 0.8560 (0.1137) [0.8400, 0.8720] | 0.2050 (0.1683) [0.1820, 0.2280] |
| L1 budget deviation | 7.4000 (2.5598) [7.0500, 7.7500] | 5.0600 (1.8584) [4.8100, 5.3200] | -2.3400 (2.4483) [-2.6800, -2.0000] |
| normalised entropy | 0.5786 (0.1999) [0.5509, 0.6062] | 0.7917 (0.1215) [0.7745, 0.8078] | 0.2130 (0.1550) [0.1917, 0.2346] |
| redundancy tau 0.6 | 0.5142 (0.1651) [0.4918, 0.5371] | 0.5327 (0.1710) [0.5091, 0.5562] | 0.0184 (0.1668) [-0.0041, 0.0418] |
| redundancy tau 0.7 | 0.0923 (0.0755) [0.0823, 0.1031] | 0.0949 (0.0773) [0.0846, 0.1056] | 0.0026 (0.0736) [-0.0076, 0.0129] |
| redundancy tau 0.8 | 0.0040 (0.0117) [0.0026, 0.0058] | 0.0036 (0.0093) [0.0023, 0.0049] | -0.0004 (0.0134) [-0.0023, 0.0014] |
| redundancy tau 0.9 | 0.0000 (0.0000) [0.0000, 0.0000] | 0.0000 (0.0000) [0.0000, 0.0000] | 0.0000 (0.0000) [0.0000, 0.0000] |
| mean pairwise cosine | 0.6026 (0.0286) [0.5986, 0.6065] | 0.6061 (0.0289) [0.6021, 0.6101] | 0.0035 (0.0259) [0.00002, 0.00722] |
| words per question | 19.8660 (1.9975) [19.5795, 20.1460] | 25.3100 (1.9023) [25.0430, 25.5705] | 5.4440 (2.3529) [5.1235, 5.7720] |
| generation cost per set (USD) | 0.0001886 (0.0000293) [0.0001846, 0.0001928] | 0.0002265 (0.0000280) [0.0002226, 0.0002305] | 0.0000378 (0.0000162) [0.0000355, 0.0000400] |
| human relevance | TBD | TBD | TBD |
| human preference | TBD | TBD | TBD |
| treatment metrics | TBD | TBD | TBD |

These figures describe the two frozen baselines. They are not a treatment comparison.

#### Breakdown by tier

Run `20261224-p1-baseline-summary` reports means by sampling tier. Strong pairs n=66; partial and weak pairs n=67.

| tier | arm | JD relevance | judge relevance | coverage | L1 | entropy | redundancy tau 0.8 |
|---|---|---|---|---|---|---|---|
| strong | baseline_naive | 0.5915 [0.5854, 0.5976] | 4.5758 [4.5197, 4.6288] | 0.5879 [0.5485, 0.6273] | 8.1818 [7.6061, 8.7273] | 0.5086 [0.4652, 0.5525] | 0.0030 [0.0010, 0.0054] |
| strong | baseline_instructed | 0.6052 [0.5980, 0.6124] | 4.5485 [4.4955, 4.6015] | 0.8273 [0.8000, 0.8545] | 5.4545 [5.0000, 5.9091] | 0.7506 [0.7193, 0.7808] | 0.0027 [0.0010, 0.0047] |
| partial | baseline_naive | 0.5857 [0.5787, 0.5925] | 4.3985 [4.3060, 4.4881] | 0.6269 [0.5851, 0.6657] | 7.4328 [6.8060, 8.0896] | 0.5673 [0.5199, 0.6112] | 0.0036 [0.0013, 0.0073] |
| partial | baseline_instructed | 0.6023 [0.5948, 0.6097] | 4.4164 [4.3627, 4.4701] | 0.8716 [0.8448, 0.8985] | 4.9254 [4.5373, 5.3433] | 0.8057 [0.7785, 0.8306] | 0.0033 [0.0013, 0.0056] |
| weak | baseline_naive | 0.5937 [0.5855, 0.6019] | 3.4000 [3.2179, 3.5776] | 0.7373 [0.6925, 0.7791] | 6.5970 [6.0000, 7.2239] | 0.6590 [0.6092, 0.7055] | 0.0053 [0.0023, 0.0086] |
| weak | baseline_instructed | 0.5984 [0.5908, 0.6061] | 3.7179 [3.5463, 3.8791] | 0.8687 [0.8418, 0.8955] | 4.8060 [4.3284, 5.2537] | 0.8181 [0.7901, 0.8453] | 0.0046 [0.0023, 0.0073] |

#### Nondeterminism and the variance floor

Live repeats of the 20-pair subset were not byte-identical for 40 of 40 pair-arm groups (`20261224-p1-nondeterminism-r123`). Exact set-overlap across the three repeat pairs was 0.006667 for `baseline_naive` and 0.000000 for `baseline_instructed`. Cosine set-overlap at tau 0.75 was 0.748333 for `baseline_naive` and 0.753333 for `baseline_instructed`. The *variance floor* used here is the mean within-pair standard deviation of a metric across repeats 1, 2 and 3. A later treatment-minus-instructed difference smaller than that floor would be difficult to distinguish from ordinary regeneration noise on this subset. For `baseline_instructed`, the within-pair SD was 0.011826 for JD relevance, 0.013297 for CV relevance, 0.067735 for coverage fraction, 1.534248 for L1 deviation, 0.083402 for entropy, 0.012768 for mean pairwise cosine, and 0.003208 for redundancy at tau 0.8. For `baseline_naive`, the corresponding SDs were 0.009403, 0.010789, 0.089282, 1.092820, 0.086432, 0.013283, and 0.002566. On this subset, an instructed coverage difference smaller than about 0.068, or an instructed JD-relevance difference smaller than about 0.012, would sit inside ordinary regeneration variation. Intraclass correlation ICC(A,1) was 0.838443 for instructed JD relevance and 0.963645 for instructed CV relevance, and 0.235294 for instructed coverage and 0.167579 for instructed L1. ICC at tau 0.9 remains TBD because every repeat scored 0. Source: `experiments/20261224-p1-nondeterminism-r123/analysis/nondeterminism_summary.md`. [CITATION NEEDED: intraclass correlation]

#### Judge stability

The first judge pass scored all 400 main sets (`20261224-p1-judge-r1-live`). Mean set-level redundancy was 1.90 for `baseline_naive` and 1.95 for `baseline_instructed`. A second pass re-judged 20 sets per arm (`20261224-p1-judge-stability-r2-live`). Across 400 questions, relevance Spearman correlation was 0.620 and quadratic weighted kappa was 0.613. Set-redundancy Spearman correlation was 0.250 and quadratic weighted kappa was 0.250 (`experiments/20261224-p1-judge-stability-r2-live/analysis/judge_stability.json`). These figures measure agreement between two judge passes only. Agreement between the judge and human ratings remains TBD. [CITATION NEEDED: Spearman correlation and quadratic weighted kappa]

#### Cost, tokens, and parse failures

| run | calls | input tokens | output tokens | USD | USD per set |
|---|---|---|---|---|---|
| `20261224-011546-p1-naive-main-live` | 200 | 119413 | 51577 | 0.0377298 | 0.0001886 |
| `20261224-011827-p1-instructed-main-live` | 200 | 131013 | 64563 | 0.0452902 | 0.0002265 |
| `20261224-p1-score-main-classifier-live` | 1200 logged, including 599 cache hits | 1045014 | 264989 | 0.1448292 | 0.0003621 |
| `20261224-p1-judge-r1-live` | 402 | 482079 | 93546 | 0.1190388 | 0.0002976 |
| `20261224-p1-judge-stability-r2-live` | 40 | 45988 | 9435 | 0.0115927 | 0.0002898 |

Main-run generation cost was $0.0830200 for 400 sets (`20261224-011546-p1-naive-main-live` and `20261224-011827-p1-instructed-main-live`). All 200 sets in each main run parsed on the first attempt, finished with `finish_reason=stop`, contained 10 questions, and had no empty questions and no questions over the 40-word limit. The four live repeat runs `20261224-005038-p1-naive-r2-live`, `20261224-005102-p1-naive-r3-live`, `20261224-005125-p1-instructed-r2-live`, and `20261224-005148-p1-instructed-r3-live` also succeeded on the first attempt, 20/20 sets each. One judge set was retried after the first reply omitted a question (`20261224-p1-judge-r1-live`). One classifier batch was retried after a malformed question id (`20261224-p1-score-main-classifier-live`). Classifier and first-pass judge USD per set use 400 sets; stability USD per set uses 40 sets. Phase 1 spend recorded in `docs/costs.md` is $0.4401615.

#### Limitations noticed in Phase 1

Only one generator, `gpt-6-luna`, was used. The CV and JD texts are anonymised Djinni documents assembled into constructed pairings, not records of real applications. Reasoning effort was fixed at `none` after a small dev pilot. Competency labels come from a classifier with moderate agreement against one human annotator (kappa 0.542 on 102 questions; `data/annotations/classifier_eval.json`; predictions from `20261223-232206-p0-classify-questions` and `20261223-235911-p0-classify-questions`). The GLM judge has not yet been validated against human ratings, and judge redundancy scores were weakly stable across two passes. Treatment results, human preference, and judge-human agreement remain TBD.


### Incremental Phase 1 notes retained from earlier steps

Twenty test pairs were selected for repeated baseline generation, stratified by tier and primary keyword with seed 42 (`data/splits/repeat20.json`). Repeats 1, 2 and 3 use provider seeds 43, 44 and 45. *Intraclass correlation* measures how consistently a metric agrees across repeats of the same pair. *Set-overlap* is the share of questions in one repeat that reappear in another repeat, either exactly or at a cosine-similarity threshold. The *coefficient of variation* is the standard deviation of a quantity divided by its mean. Live repeats 2 and 3 were generated for both arms. The nondeterminism comparison below was computed from repeats 2 and 3 only. Repeat 1 was generated later as the main Phase 1.3 test runs.

### Judge scores for baseline sets (Phase 1.6)

`prompts/judge_relevance_v1.md` asks the GLM judge for a 1–5 relevance score for each question and a 1–5 redundancy score for the whole set. *Spearman correlation* compares the rank order of two score lists. *Quadratic weighted kappa* measures agreement on an ordered scale and penalises larger disagreements more heavily. These judge scores are secondary. Human ratings remain the primary evidence, and Phase 3 will validate the judge against human ratings.

The live judge `20261224-p1-judge-r1-live` scored all 400 main test sets. Mean relevance was 4.12 for `baseline_naive` and 4.23 for `baseline_instructed`. Mean set redundancy was 1.90 and 1.95. The stability pass `20261224-p1-judge-stability-r2-live` re-judged 20 sets per arm. Relevance Spearman was 0.620 and relevance weighted kappa was 0.613. Redundancy Spearman was 0.250 and redundancy weighted kappa was 0.250. These stability figures describe agreement between two judge passes only.

### Automatic scoring of baseline sets (Phase 1.5)

`scripts/score_sets.py` scores each question set for validity, length, competency coverage, redundancy and automatic relevance. Redundancy and automatic relevance use the local evaluation encoder `BAAI/bge-large-en-v1.5`. Competency coverage uses GLM classifier labels. The scorer does not use the arm name when computing metrics. Local redundancy and relevance, and live classifier coverage, were computed for the 80 live repeat sets (`experiments/20261224-p1-score-classifier-live`). The main Phase 1.3 test runs were later generated as `20261224-011546-p1-naive-main-live` and `20261224-011827-p1-instructed-main-live`, each with 200 successful test sets. Local redundancy, automatic relevance, and validity were later written for those main runs. Live classifier run `20261224-p1-score-main-classifier-live` then labelled all 4,000 main-run questions. Mean coverage fraction was 0.651 for `baseline_naive` and 0.856 for `baseline_instructed`. Mean L1 budget deviation was 7.40 and 5.06. Mean normalised entropy was 0.579 and 0.792. One classifier batch returned a malformed question id and was retried. These coverage figures use the GLM classifier and remain secondary to later human labels.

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

The freeze analysis across repeats 1, 2 and 3 is `experiments/20261224-p1-nondeterminism-r123/analysis/nondeterminism.csv`. The lines above are the earlier repeats 2 and 3 analysis and are retained as history.

Source: `experiments/20261224-p1-nondeterminism/analysis/nondeterminism.csv`.

### Descriptive baseline summary (Phase 1.7)

A *bootstrap confidence interval* resamples the observed CV–JD pairs many times and records how much a mean moves. The interval used here is descriptive. *Interquartile range* is the distance between the 25th and 75th percentiles. The Phase 1.7 summary, run `20261224-p1-baseline-summary`, reports both baseline arms side by side and the paired instructed-minus-naive difference. Bootstrap intervals used 10,000 resamples and seed 42. No hypothesis test was computed. Those tests remain Phase 3 work.

The summary reads local scores from `20261224-011546-p1-naive-main-live` and `20261224-011827-p1-instructed-main-live`, judge relevance from the same run directories, generation cost from each set's usage record, and nondeterminism from `experiments/20261224-p1-nondeterminism/analysis/nondeterminism.csv`. Both main runs produced 200 successful sets and zero recorded failures. Coverage fraction, L1 budget deviation, and normalised entropy use the main-run classifier labels from `20261224-p1-score-main-classifier-live`.

| metric | baseline_naive mean (95% CI) | baseline_instructed mean (95% CI) | instructed minus naive mean (95% CI) |
|---|---|---|---|
| automatic relevance to the JD | 0.5903 [0.5861, 0.5945] | 0.6020 [0.5977, 0.6063] | 0.0117 [0.0089, 0.0145] |
| automatic relevance to the CV | 0.5627 [0.5537, 0.5713] | 0.5799 [0.5717, 0.5878] | 0.0172 [0.0142, 0.0201] |
| judge relevance | 4.1225 [4.0200, 4.2180] | 4.2260 [4.1440, 4.3020] | 0.1035 [0.0310, 0.1780] |
| coverage fraction | 0.6510 [0.6260, 0.6760] | 0.8560 [0.8400, 0.8720] | 0.2050 [0.1820, 0.2280] |
| L1 budget deviation | 7.4000 [7.0500, 7.7500] | 5.0600 [4.8100, 5.3200] | -2.3400 [-2.6800, -2.0000] |
| normalised entropy | 0.5786 [0.5509, 0.6062] | 0.7917 [0.7745, 0.8078] | 0.2130 [0.1917, 0.2346] |
| redundancy at tau 0.6 | 0.5142 [0.4918, 0.5371] | 0.5327 [0.5091, 0.5562] | 0.0184 [-0.0041, 0.0418] |
| redundancy at tau 0.7 | 0.0923 [0.0823, 0.1031] | 0.0949 [0.0846, 0.1056] | 0.0026 [-0.0076, 0.0129] |
| redundancy at tau 0.8 | 0.0040 [0.0026, 0.0058] | 0.0036 [0.0023, 0.0049] | -0.0004 [-0.0023, 0.0014] |
| redundancy at tau 0.9 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| mean pairwise cosine | 0.6026 [0.5986, 0.6065] | 0.6061 [0.6021, 0.6101] | 0.0035 [0.0000, 0.0072] |
| words per question | 19.8660 [19.5795, 20.1460] | 25.3100 [25.0430, 25.5705] | 5.4440 [5.1235, 5.7720] |
| cost per set (USD) | 0.0001886 [0.0001846, 0.0001928] | 0.0002265 [0.0002226, 0.0002305] | 0.0000378 [0.0000355, 0.0000400] |

Median, standard deviation, and IQR for every metric, plus breakdowns by tier, primary-keyword group, and seniority, are stored in `experiments/20261224-p1-baseline-summary/analysis/summary.json` and `analysis/tables/baseline_summary.csv`. Generation cost for the two main runs was $0.0377298 for `baseline_naive` and $0.0452902 for `baseline_instructed`. The live repeat outputs were not byte-identical for 40 of 40 pair-arm groups. Exact set-overlap was 0.005 for `baseline_naive` and 0 for `baseline_instructed`.

These figures describe how much the instructed prompt changes each available metric relative to the naive prompt. On this descriptive summary, the instructed arm has a higher mean coverage fraction, a lower mean L1 deviation, and a higher mean entropy than the naive arm. They are not a claim that the treatment improves on the instructed baseline, and no hypothesis test was computed. Judge relevance and GLM competency labels remain secondary to later human ratings. F3, F4, F7, and T4 can read the baseline inputs; no figure or table was rendered in this step.

### 6.2 Profile extraction (Phase 2.1)

Live profile extraction finished in `20261224-131735-p2-profile-live` after two incomplete runs. Cache hits reused every previously valid profile. The completing report records 300/300 schema-valid CVs and 300/300 schema-valid JDs. Across the four live profile runs, 624 calls were logged, including 24 length-stop attempts on long JDs. Combined live profile cost is $0.44367452.

| item | value | source |
|---|---|---|
| CV profiles | 300 / 300 schema-valid | `data/processed/profiles/cv/` |
| JD profiles | 300 / 300 schema-valid | `data/processed/profiles/jd/` |
| requirements | 9,553 | `20261224-131735-p2-profile-live` |
| mean requirements per JD | 31.84 | same |
| must share | 0.807 | same |
| nice share | 0.193 | same |
| `llm_added` share | 0.041 | same |
| completing-run retries | 0 | same |
| JD output p95 / max tokens | 3,468.05 / 5,093 | successful live JD calls |
| live profile cost | $0.44367452 | `docs/costs.md` |

These figures describe extraction coverage and cost. They are not a gap-method score, and they do not replace the pending manual 30-CV spot-check.

Limitation: two earlier live attempts stopped after length errors, so the logged profile cost includes failed retries. The completing run itself had no length stops.

### 6.3 Gap-method evaluation (Phase 2.3)

Gold-set F1, JobFit validation correlations, and the selected gap method remain TBD. Dry-run token counts and the 2026-12-26 upper-bound USD figures are in Section 4.15. No live gap-LLM call was made. Processed JobFit CVs and jobs were rechecked on 2026-12-26: 250 unique CVs and 403 unique jobs had 0 regex PII hits.

Limitation: competency labels come from a classifier whose agreement with annotator A was moderate (kappa 0.542), so coverage, L1, and entropy inherit that measurement error.

### 6.4 Cost analysis

Phase 2 live profile extraction cost $0.44367452. Cumulative project cost is $0.89729602. Phase 0 remaining budget is $4.98654 of $5. Phase 1 spend remains $0.4401615 of $10. Phase 2 spend is $0.44367452 of $10, leaving $9.55632548. Treatment question-set cost, cost per question set, and component overhead remain TBD until Phase 2 generation runs.

## 7. Discussion
TBD

## 8. Threats to validity

OpenAI positions `gpt-6-luna` for focused, high-volume tasks such as field extraction. Baseline and treatment share this generator, so the comparison remains fair, but absolute question quality may be lower than with a flagship generator. GLM-5.3-Flash keeps always-on thinking. Judge and classifier temperature is pinned to 0.0. Z.AI’s OpenAI-compatible documentation lists temperature as an open interval `(0, 1)` and states that `temperature = 0` is not applicable, so live calls may reject or remap this pin. The same GLM pins are used for every judged item. Human ratings remain the primary evidence; GLM scores stay secondary and must be checked against humans. Pair tiers are constructed from keyword agreement and embedding similarity; they are not human fit labels. The preprocessing PII gate remained failed after the 2026-12-23 retry, and Djinni Step B is still unapproved, so later LLM use of these texts still requires the open audit. SkillSpan validation now includes lexical, NER, and the JobBERT hybrid on dev. LLM scores remain unmeasured. JobSpanBERT has no released extraction head in this setup. The recorded extractor is the JobBERT hybrid. Test-set scores for that extractor remain TBD. Gold packets have not yet been exported, so human gap labels, kappa, and adjudication outcomes remain unmeasured. Live CV/JD profiles now exist, but the 30-CV spot-check has not been marked, so profile fidelity is still unmeasured. The hybrid and NER strict intervals overlap, so the higher hybrid point estimate is not treated as a proven improvement. Classifier validation questions have not been generated, so competency-classifier accuracy is unmeasured. The Phase 0 cost logger was verified on live run `20261223-002314-p0-pilot-live` and cache re-run `20261223-002852-p0-pilot-cache`. That pilot used a draft prompt, GLM labels without human validation, and the pairing embedding model for supporting metrics. Those figures must not be treated as Phase 1 baseline results. Other threats remain TBD until the experimental phases run.

## 9. Conclusion & future work
TBD

## 10. References
[CITATION NEEDED: sentence embeddings and cosine similarity]
[CITATION NEEDED: bootstrap confidence intervals]
[CITATION NEEDED: intraclass correlation]
[CITATION NEEDED: interview-question generation with large language models]
[CITATION NEEDED: competency-based interviewing]
[CITATION NEEDED: Spearman correlation and quadratic weighted kappa]

## Appendix A. Frozen baseline prompts

### A.1 `prompts/baseline_v1.md`

File SHA-256: `2d4b5c90b668554aa3148881d7c8592b8d42c287706ce5122ad2502eab53af4d`. Body SHA-256: `9f72b99796de3f0d1933622cb950565c15678de839b059b8883f23dd5dd41c83`.

```
version: baseline_v1
placeholders: {N}, {jd_text_llm}, {cv_text_llm}
body_sha256: 9f72b99796de3f0d1933622cb950565c15678de839b059b8883f23dd5dd41c83

SYSTEM: You are an experienced interviewer.
USER: Below are a job description and a candidate's CV. Write {N} interview questions for this
candidate for this job. Each question must be at most 40 words. Return only valid JSON in the form
{"questions": ["...", "..."]}.

## Job description
{jd_text_llm}

## Candidate CV
{cv_text_llm}
```

### A.2 `prompts/baseline_instructed_v1.md`

File SHA-256: `6bf9c28cfae8bd97447853ce0e70b28657cef463733c01764b1ed13de7ea691a`. Body SHA-256: `8b233202594fab72ea5de98543b691275d5f59f564b9be048dc65d9977b8aa62`.

```
version: baseline_instructed_v1
placeholders: {N}, {jd_text_llm}, {cv_text_llm}
body_sha256: 8b233202594fab72ea5de98543b691275d5f59f564b9be048dc65d9977b8aa62

SYSTEM: You are an experienced interviewer.
USER: Below are a job description and a candidate's CV. Write {N} interview questions for this
candidate for this job. Cover a balanced mix of technical, behavioural, situational,
cultural/motivational and role-specific topics. Tailor the questions to this candidate: probe areas
where their experience matches the job requirements and areas where it falls short. Avoid repeating or
paraphrasing earlier questions. Each question must be at most 40 words. Return only valid JSON in the
form {"questions": ["...", "..."]}.

## Job description
{jd_text_llm}

## Candidate CV
{cv_text_llm}
```

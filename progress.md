# Progress

## Status snapshot
- Date: 2026-12-22
- Current phase: P0 (Foundations) | Gate: open. Preprocessing QA gate: failed
- RO completion: RO1 18% · RO2 0% · RO3 34% · RO4 0%
- Next 3 actions: (1) review `data/interim/pii_audit.csv` and decide JobFit/SkillSpan PII handling; (2) approve or revise CV/JD Step A rules and the alias candidate CSV; (3) run CV and JD Step B after those approvals. Pair construction stays blocked.
- Blockers: Preprocessing QA failed the 0-hit PII check. CV and JD Step B are waiting for approval. Alias CSV is waiting for review, so `configs/skill_aliases.yaml` is still empty. `max_tokens` and budget caps are still TBD. spaCy is not installed, so prep PERSON detection currently falls back to regex names. Pair construction cannot use a native Djinni CV–JD link. Manual PII audit is still open. Processed JobFit text still contains names, emails, phones, and URLs.
- Cumulative API cost: $0 / TBD
- Tags: none

## Objective checklist
- [~] RO1 Profile-gap analysis
  - [~] Raw Djinni / SkillSpan / JobFit download and data cards — `src/qgen/data/loaders.py`, `docs/data_cards/`
  - [~] Djinni IT filter + anonymisation — `src/qgen/data/{djinni,anonymise}.py`; processed tables written; manual PII audit pending
  - [~] Djinni CV Step A inspection — `src/qgen/data/djinni_cv.py`, `scripts/prep_djinni_cv.py`; Step B not started pending approval
  - [~] Djinni JD Step A inspection — `src/qgen/data/djinni_jd.py`, `scripts/prep_djinni_jd.py`; Step B not started pending approval
  - [~] Skill alias candidates — `src/qgen/data/prep/aliases.py`, `data/interim/alias_candidates.csv`; approved YAML still empty
  - [x] SkillSpan inspect + conversion — `src/qgen/data/skillspan.py`, `scripts/prep_skillspan.py`, `tests/test_skillspan.py` (4 passed)
  - [x] JobFit inspect + pair join — `src/qgen/data/jobfit.py`, `scripts/prep_jobfit.py`, `tests/test_jobfit.py` (5 passed)
  - [ ] Structured CV/JD profiles
  - [ ] Gap matrix (STRENGTH / PARTIAL / GAP)
- [ ] RO2 Diversity and anti-redundancy
  - [ ] Competency budget
  - [ ] Semantic redundancy filter
- [~] RO3 Controlled experiment
  - [~] Phase 0.1 LLM wrapper, cache, cost log, budget guard — `src/qgen/llm/`, tests in `tests/test_llm_client.py` (22 passed, including data-loader tests)
  - [~] Models pinned: OpenAI `gpt-6-luna` for generation/extraction/gap; Z.AI `glm-5.3-flash` for judge/classifier
  - [~] Phase 0.2 source data downloaded and inspected; splits not frozen yet
  - [~] Reusable prep utilities — `src/qgen/data/prep/`, `configs/prep.yaml`, `tests/test_prep.py`
  - [~] Preprocessing QA — `scripts/qa_preprocessing.py`, `docs/preprocessing_report.md`; gate failed on PII and unfinished Step B
  - [ ] Frozen baseline vs treatment comparison
- [ ] RO4 Novel contributions + blind human evaluation

## Phase log
- 2026-12-22: Ran preprocessing QA over Djinni, SkillSpan, and JobFit. Serves: RO3 | Phase 0. Files: `src/qgen/data/{qa_preprocessing,freeze}.py`, `scripts/qa_preprocessing.py`, `docs/preprocessing_report.md`, `docs/ARCHITECTURE.md`, `report.md`, `progress.md`. Run IDs: none (no LLM calls). Outcome: funnel, distributions, near-duplicates, lexicon isolation, and reproducibility were recorded; freeze hashes written. Gate failed because regex PII hits remain and Step B is unapproved. Pair construction was not started.
- 2026-12-22: Inspected and converted official JobFit-JevBench pairs. Serves: RO1, RO3 | Phase 0. Files: `src/qgen/data/jobfit.py`, `scripts/prep_jobfit.py`, `tests/test_jobfit.py`, `docs/data_cards/jobfit_jevbench.md`, `docs/ARCHITECTURE.md`, `report.md`, `progress.md`. Run IDs: none (no LLM calls). Outcome: 5,000 pairs written with official splits 3,500/500/500/500 and 25 test CVs; 300 double-rated rows kept; agreement saved as an evaluation ceiling. Text received encoding/whitespace fixes only. PII was scanned and not rewritten. No dataset-repo code was copied.
- 2026-12-22: Inspected and converted official SkillSpan splits. Serves: RO1 | Phase 0. Files: `src/qgen/data/skillspan.py`, `scripts/prep_skillspan.py`, `tests/test_skillspan.py`, `docs/data_cards/skillspan.md`, `docs/ARCHITECTURE.md`, `progress.md`. Run IDs: none (no LLM calls). Outcome: 4,800/3,174/3,569 sentences kept; 9,618 spans passed offset validation; train-only lexicon has 3,709 entries; 50-sentence dev slice written. Duplicate extras were recorded and not dropped.
- 2026-12-22: Mined skill-alias candidates for manual approval. Serves: RO1, RO4-i | Phase 0. Files: `src/qgen/data/prep/aliases.py`, `configs/skill_aliases.yaml`, `scripts/build_alias_candidates.py`, `tests/test_aliases.py`, `src/qgen/data/prep/text.py`, `docs/ARCHITECTURE.md`, `progress.md`. Run IDs: none (no LLM calls). Outcome: 104 candidate rows in 15 clusters written to `data/interim/alias_candidates.csv`; `approved` left blank; YAML aliases remain empty until review.
- 2026-12-22: Inspected raw Djinni JDs (Step A only). Serves: RO1, RO3 | Phase 0. Files: `src/qgen/data/djinni_jd.py`, `scripts/prep_djinni_jd.py`, `tests/test_djinni_jd_inspect.py`, `docs/data_cards/djinni_jd.md`, `docs/ARCHITECTURE.md`, `progress.md`. Run IDs: none (no LLM calls). Outcome: 141,897 raw JDs measured; exact description duplicate rate 0; 14,035 same-company/title extras; proposed section, boilerplate, token, and near-dup rules written for approval. Processed parquet was not rewritten.
- 2026-12-22: Inspected raw Djinni CVs (Step A only). Serves: RO1, RO3 | Phase 0. Files: `src/qgen/data/djinni_cv.py`, `scripts/prep_djinni_cv.py`, `tests/test_djinni_cv_inspect.py`, `docs/data_cards/djinni_cv.md`, `docs/ARCHITECTURE.md`, `progress.md`. Run IDs: none (no LLM calls). Outcome: 210,250 raw CVs measured; exact duplicate rate 0; proposed filters written for approval. Processed parquet was not rewritten.
- 2026-12-22: Added reusable preprocessing utilities. Serves: RO3 | Phase 0. Files: `src/qgen/data/prep/{text,lang,dedupe,pii,tokens,manifest}.py`, `configs/prep.yaml`, `tests/test_prep.py`, `docs/ARCHITECTURE.md`, `report.md`, `progress.md`. Run IDs: none (no LLM calls). Outcome: unit tests cover names, phones, mixed language, and near-duplicates. Processed length distributions were inspected; truncation caps remain TBD. spaCy/`en_core_web_sm` could not be installed in this environment, so PERSON NER is inactive until that model is present.
- 2026-12-22: Filtered and anonymised Djinni CVs/JDs. Serves: RO1, RO3 | Phase 0.3. Files: `configs/data.yaml`, `src/qgen/data/{anonymise,djinni}.py`, `scripts/clean_djinni.py`, `tests/test_anonymise.py`, `tests/test_djinni_clean.py`, `docs/data_cards/{djinni_cv,djinni_jd}.md`, `docs/ARCHITECTURE.md`, `report.md`. Run IDs: none (no LLM calls). Outcome: kept 141,724 CVs and 110,091 JDs; drop counts in `data/processed/cleaning_report.json`; 50-record audit sample written. Manual PII review still required. spaCy is not installed, so unlabelled names may remain.
- 2026-12-22: Set GLM judge and classifier temperature to `0.0`. Serves: RO3 | Phase 0.1. Files: `configs/models.yaml`, tests, `docs/ARCHITECTURE.md`, `report.md`, `progress.md`, project rules. Run IDs: none (no API calls). Outcome: config and docs now pin temperature 0.0. Z.AI OpenAI-compatible docs still say `temperature = 0` is not applicable; live smoke must confirm whether the API accepts the pin.
- 2026-12-22: Pinned `gpt-6-luna` and `glm-5.3-flash`, filled official prices, and extended the LLM wrapper with `top_p`, `reasoning_effort`, GLM thinking, and `json_object`. Serves: RO3 | Phase 0.1. Files: `configs/models.yaml`, `configs/pricing.yaml`, `.env.example`, `src/qgen/config.py`, `src/qgen/llm/client.py`, `tests/test_llm_client.py`, `tests/conftest.py`, `scripts/smoke_llm.py`, `docs/ARCHITECTURE.md`, `report.md`, project rules. Run IDs: none (no API calls). Outcome: 22 tests passed with fake providers. Models and prices are no longer TBD. Smoke dry-run still blocked on `max_tokens` and budget caps; no API calls. Live smoke left for the user after those values and `.env` keys are set.
- 2026-12-21: Downloaded and inspected Phase 0.2 source data. Serves: RO1, RO3 | Phase 0.2. Files: `src/qgen/data/loaders.py`, `scripts/download_data.py`, `tests/test_data_loaders.py`, `docs/data_cards/{djinni_cv,djinni_jd,skillspan,jobfit_jevbench}.md`, `docs/ARCHITECTURE.md`. Run IDs: none (no LLM calls). Outcome: raw copies stored read-only; Djinni JDs have `Primary Keyword`; no CV–JD link; SkillSpan has skill/knowledge BIO labels and train/dev/test splits. No transformation or split freeze yet.
- 2026-12-21: Implemented Phase 0.1 core infrastructure. Serves: RO3 | Phase 0.1. Files: `src/qgen/config.py`, `src/qgen/llm/{client,cache,cost,budget,tokens}.py`, `tests/test_llm_client.py`, `tests/conftest.py`, `scripts/smoke_llm.py`, `docs/ARCHITECTURE.md`. Run IDs: none (no API calls). Outcome: unit tests passed with a fake provider; smoke dry-run stopped because required config values were TBD. Live smoke left for the user after configs and cost review.

## Open questions / risks
- 2026-12-22 | owner: user | Fill `max_tokens` for each role and USD caps in `configs/budget.yaml` before any live call or cost estimate.
- 2026-12-22 | owner: user | `.env` needs `OPENAI_API_KEY` and `ZAI_API_KEY`; live smoke will fail until they are set. Do not paste keys into chat or commit them.
- 2026-12-22 | owner: agent | `gpt-6-luna` is a cost-efficient model; absolute question quality may be lower than a flagship generator. Baseline and treatment still share this pin.
- 2026-12-22 | owner: user | GLM judge/classifier temperature is pinned to 0.0. Z.AI OpenAI-compatible docs list temperature as `(0, 1)` and say `temperature = 0` is not applicable; live smoke must check whether calls succeed. GLM scores remain secondary to human ratings.
- 2026-12-21 | owner: user | Confirm SkillSpan source: the official GitHub repo `kris927b/SkillSpan` was used because no URL was supplied.
- 2026-12-21 | owner: agent | Djinni pairing must be constructed; `Primary Keyword` overlap is coarse and a few JD keywords are JD-only.
- 2026-12-22 | owner: user | Review `data/processed/pii_audit_sample.jsonl` before any LLM call on processed Djinni text. Pattern-based name redaction can miss unlabelled names.
- 2026-12-22 | owner: user | Install `spacy` and `en_core_web_sm` so `prep.pii` can apply PERSON → `[NAME]`. Freeze `configs/prep.yaml` truncation caps after reviewing the inspected length distributions.
- 2026-12-22 | owner: user | Approve or revise Djinni CV Step A proposals: 35 IT keywords, `min_cv_chars=300`, `cv_max_tokens=1024`, near-dup threshold `0.85`. Step B will not run until then.
- 2026-12-22 | owner: user | Approve or revise Djinni JD Step A proposals: heading lexicon, boilerplate rules, `jd_max_tokens=1536`, near-dup `0.92`, company+title repost rule. Step B will not run until then.
- 2026-12-22 | owner: user | Review `data/interim/alias_candidates.csv` and mark `approved`. Risky short forms include `ts`, `k8`, and `js`. Bare `go` is blocked.
- 2026-12-22 | owner: agent | Near-dup threshold `0.90` is a starting config value, not a tuned result.
- 2026-12-22 | owner: user | Processed JobFit CVs and jobs still contain names, emails, phones, and URLs. Decide whether a later anonymisation pass is required before any LLM call on this benchmark.
- 2026-12-22 | owner: agent | JobFit does not store a per-pair TF-IDF-nearest flag, so `is_tfidf_nearest_pair` is null. Reconstructing that flag is out of scope unless a later task asks for it.
- 2026-12-22 | owner: user | Review `data/interim/pii_audit.csv`. Preprocessing QA requires 0 regex PII hits before the gate can pass. JobFit is unredacted; SkillSpan still has a telephone number; some Djinni messenger hits look like false positives (`Signal-R`).
- 2026-12-22 | owner: agent | Step 0.4 must keep the recorded Djinni near-duplicate clusters together. Pair construction was not started.

## Experiment index
| run_id | purpose | arms | N | status | report section |
|---|---|---|---|---|---|

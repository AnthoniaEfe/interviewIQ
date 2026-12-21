# Progress

## Status snapshot
- Date: 2026-12-21
- Current phase: P0 (Foundations) | Gate: open
- RO completion: RO1 5% · RO2 0% · RO3 15% · RO4 0%
- Next 3 actions: (1) anonymise and construct stratified CV–JD pairs, then freeze dev/test/human splits; (2) fill model/pricing/budget configs and re-run the LLM smoke dry-run; (3) start Phase 0.3 SkillSpan extraction validation
- Blockers: model names, Kimi base URL, prices, and budget caps are still TBD. Pair construction cannot use a native Djinni CV–JD link because none exists.
- Cumulative API cost: $0 / TBD
- Tags: none

## Objective checklist
- [~] RO1 Profile-gap analysis
  - [~] Raw Djinni / SkillSpan / JobFit download and data cards — `src/qgen/data/loaders.py`, `docs/data_cards/`
  - [ ] Structured CV/JD profiles
  - [ ] Gap matrix (STRENGTH / PARTIAL / GAP)
- [ ] RO2 Diversity and anti-redundancy
  - [ ] Competency budget
  - [ ] Semantic redundancy filter
- [~] RO3 Controlled experiment
  - [~] Phase 0.1 LLM wrapper, cache, cost log, budget guard — `src/qgen/llm/`, tests in `tests/test_llm_client.py` (12 passed)
  - [~] Phase 0.2 source data downloaded and inspected; splits not frozen yet
  - [ ] Frozen baseline vs treatment comparison
- [ ] RO4 Novel contributions + blind human evaluation

## Phase log
- 2026-12-21: Downloaded and inspected Phase 0.2 source data. Serves: RO1, RO3 | Phase 0.2. Files: `src/qgen/data/loaders.py`, `scripts/download_data.py`, `tests/test_data_loaders.py`, `docs/data_cards/{djinni_cv,djinni_jd,skillspan,jobfit_jevbench}.md`, `docs/ARCHITECTURE.md`. Run IDs: none (no LLM calls). Outcome: raw copies stored read-only; Djinni JDs have `Primary Keyword`; no CV–JD link; SkillSpan has skill/knowledge BIO labels and train/dev/test splits. No transformation or split freeze yet.
- 2026-12-21: Implemented Phase 0.1 core infrastructure. Serves: RO3 | Phase 0.1. Files: `src/qgen/config.py`, `src/qgen/llm/{client,cache,cost,budget,tokens}.py`, `tests/test_llm_client.py`, `tests/conftest.py`, `scripts/smoke_llm.py`, `docs/ARCHITECTURE.md`. Run IDs: none (no API calls). Outcome: unit tests passed with a fake provider; smoke dry-run stopped because required config values are TBD. Live smoke left for the user after configs and cost review.

## Open questions / risks
- 2026-12-21 | owner: user | Pin exact OpenAI and Kimi model names, Kimi base URL, official prices, and USD caps before any live call.
- 2026-12-21 | owner: user | `.env` currently has empty `OPENAI_API_KEY` and `KIMI_API_KEY`; live smoke will fail until they are set.
- 2026-12-21 | owner: user | Confirm SkillSpan source: the official GitHub repo `kris927b/SkillSpan` was used because no URL was supplied.
- 2026-12-21 | owner: agent | Djinni pairing must be constructed; `Primary Keyword` overlap is coarse and a few JD keywords are JD-only.

## Experiment index
| run_id | purpose | arms | N | status | report section |
|---|---|---|---|---|---|

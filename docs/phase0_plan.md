# Phase 0 plan and gate checklist

Serves: RO3 | Phase 0.

This file records the Phase 0 gate. Each item is marked with evidence from a file or command. Phase 1 must not start until the gate passes.

Gate rule from the phase plan: splits frozen, metrics code tested, cost logger verified on a pilot of ≤10 pairs.

## Checklist

| item | status | evidence |
|---|---|---|
| 0.1 Configs, LLM wrapper, cache, cost logger, pricing, budget | partial | `src/qgen/llm/`, `configs/{models,pricing,budget}.yaml`, `tests/test_llm_client.py`. `generation.max_tokens=4096`. `classifier.max_tokens` was 1024 for the live pilot and is now 2048. Budget caps are `per_run_cap=5` and `p0=5`. Extraction/judge caps remain TBD. OpenAI requests send `max_completion_tokens`. GLM requests send `max_tokens`. |
| 0.2 Data cards and source download | done | `docs/data_cards/{djinni_cv,djinni_jd,skillspan,jobfit_jevbench}.md`, `data/raw/` |
| 0.2 Djinni filter and anonymisation | partial | `data/processed/cleaning_report.json`: 141,724 CVs and 110,091 JDs kept. Manual PII audit open. PII QA retry on 2026-12-23 found the same hits. |
| 0.2 300 stratified pairs and frozen splits | done | `scripts/verify_splits.py` → hash `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311` |
| 0.3 SkillSpan extractor validation and selection | partial | Lexical `20261222-2247-p0-skillspan-lexical`; NER `20261222-225453-p0-skillspan-ner-dev`; JobBERT hybrid `20261223-011635-p0-skillspan-hybrid-dev`. `chosen_extractor: hybrid` uses `jjzha/jobbert_skill_extraction` ∪ `jjzha/jobbert_knowledge_extraction`. LLM extractor unrun. Selected-extractor test scores TBD. |
| 0.4 Gap guidelines and gold annotation | partial | `docs/annotation_guidelines/gap_labels.md` drafted. Extractor is now `hybrid`. Packets not exported in this step. Human labels and kappa TBD. |
| 0.5 Competency classifier and metric code | partial | `src/qgen/evaluation/{metrics,stats,competency}.py`; `tests/test_metrics_stats.py` and `tests/test_competency_classifier.py` passed. Human classifier validation TBD. Browser labelling page `data/annotations/competency_labeler.html` holds 60 pilot draft questions. Live pilot labels from `20261223-002314-p0-pilot-live` are GLM scores, not human gold. |
| Gate: splits frozen | done | `data/splits/manifest.json`, `scripts/verify_splits.py` |
| Gate: metrics code tested | done | `pytest tests/test_metrics_stats.py tests/test_competency_classifier.py` |
| Gate: cost logger verified on ≤10 pair pilot | done | Live `20261223-002314-p0-pilot-live`: 10 pairs, 30 logged calls, $0.0074161. Cache re-run `20261223-002852-p0-pilot-cache`: identical outputs, 20/20 cache hits, $0.00. |
| Preprocessing QA gate | failed | Retry `scripts/qa_preprocessing.py` on 2026-12-23: `pii_zero_hits: false`, Step B incomplete, manual audit open. Counts unchanged from 2026-12-22. Freeze hashes still match. |

## Gate status

**Open / not passed.** The three named gate checks are met. The SkillSpan extractor is recorded as the JobBERT hybrid, but gold labels, classifier human validation, and preprocessing QA are unfinished. Phase 1 is not started.

On 2026-12-23 a Phase 1.0 readiness check recorded that Phase 1 does not depend on steps 0.5/0.6 (extractor choice and gap annotation). The remaining Phase 1 blockers are listed below.

## Blockers

- Preprocessing QA failed again on 2026-12-23: PII hits remain, Step B is unapproved, manual audit is open.
- `judge.max_tokens` is now 2048 and `embeddings.eval_model` is now `BAAI/bge-large-en-v1.5`. Extraction `max_tokens` remains TBD.
- Browser competency labelling page: `data/annotations/competency_labeler.html` (60 existing pilot draft questions). Human labels are still uncollected.
- Both baseline prompts are recorded: `prompts/baseline_v1.md` (`baseline_naive`) and `prompts/baseline_instructed_v1.md` (`baseline_instructed`). Shared N is now 10. Phase 1 generation has not started.
- JobBERT hybrid is recorded as `chosen_extractor`. LLM SkillSpan scores remain TBD. Test-set scores for the selected extractor are TBD. Phase 1 does not depend on extractor choice or gap annotation.
- Gap gold packets and human labels are missing. Packet export can now use the recorded JobBERT hybrid at $0, but packets were not written in this step.
- Classifier validation on ~100 human-labelled questions is missing.
- `embeddings.eval_model` is TBD. Pilot supporting metrics used `embeddings.filter_model`.
- Extraction and judge `max_tokens` remain TBD.
- Classifier prompt does not name the required JSON fields. In `20261223-002314-p0-pilot-live`, all 10 first GLM classification attempts failed schema validation and succeeded on retry.

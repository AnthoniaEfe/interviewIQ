# Phase 0 plan and gate checklist

Serves: RO3 | Phase 0.

This file records the Phase 0 gate. Each item is marked with evidence from a file or command. Phase 1 must not start until the gate passes.

Gate rule from the phase plan: splits frozen, metrics code tested, cost logger verified on a pilot of ≤10 pairs.

## Checklist

| item | status | evidence |
|---|---|---|
| 0.1 Configs, LLM wrapper, cache, cost logger, pricing, budget | partial | `src/qgen/llm/`, `configs/{models,pricing,budget}.yaml`, `tests/test_llm_client.py`. `generation.max_tokens=4096`. `classifier.max_tokens` was 1024 for the live pilot and is now 2048. Budget caps are `per_run_cap=5` and `p0=5`. Extraction/judge caps remain TBD. OpenAI requests send `max_completion_tokens`. GLM requests send `max_tokens`. |
| 0.2 Data cards and source download | done | `docs/data_cards/{djinni_cv,djinni_jd,skillspan,jobfit_jevbench}.md`, `data/raw/` |
| 0.2 Djinni filter and anonymisation | done | Step B applied. `data/processed/step_b_report.json`. Preprocessing QA passed on 2026-12-23. Sidecar `data/splits/pair_llm_texts.parquet`. |
| 0.2 300 stratified pairs and frozen splits | done | `scripts/verify_splits.py` → hash `a3ab68bcad2f3d0eb1cf1bf26a2dff07ecf921345dbd0c05bc423fafce5f6311` |
| 0.3 SkillSpan extractor validation and selection | partial | Lexical `20261222-2247-p0-skillspan-lexical`; NER `20261222-225453-p0-skillspan-ner-dev`; JobBERT hybrid `20261223-011635-p0-skillspan-hybrid-dev`. `chosen_extractor: hybrid` uses `jjzha/jobbert_skill_extraction` ∪ `jjzha/jobbert_knowledge_extraction`. LLM extractor unrun. Selected-extractor test scores TBD. |
| 0.4 Gap guidelines and gold annotation | partial | `docs/annotation_guidelines/gap_labels.md` drafted. Extractor is now `hybrid`. Packets not exported in this step. Human labels and kappa TBD. |
| 0.5 Competency classifier and metric code | partial | Classifier prompt `prompts/classify_competency_v2.md`. Validation set is 102 questions. Human labels cover 60 (`data/annotations/competency_human_labels_A.csv`). v2 classifier run `20261223-232206-p0-classify-questions`: accuracy 0.65, macro-F1 0.649, kappa 0.500 on those 60. 42 questions remain unlabelled. |
| Gate: splits frozen | done | `data/splits/manifest.json`, `scripts/verify_splits.py` |
| Gate: metrics code tested | done | `pytest tests/test_metrics_stats.py tests/test_competency_classifier.py` |
| Gate: cost logger verified on ≤10 pair pilot | done | Live `20261223-002314-p0-pilot-live`: 10 pairs, 30 logged calls, $0.0074161. Cache re-run `20261223-002852-p0-pilot-cache`: identical outputs, 20/20 cache hits, $0.00. |
| Preprocessing QA gate | done | `scripts/qa_preprocessing.py` on 2026-12-23: `preprocessing_gate_passed: true`. PII zero hits, Step B complete, audit reviews present, reproducibility passed. Freeze refreshed. |

## Gate status

**Open / not passed.** The three named gate checks are met, and preprocessing QA passed. Classifier human validation covers 60 of 102 questions. The Phase 0 gate is not marked passed until the remaining 42 questions have human labels. Phase 1 generation is not started.

On 2026-12-23 a Phase 1.0 readiness check recorded that Phase 1 does not depend on steps 0.5/0.6 (extractor choice and gap annotation). The remaining Phase 1 blockers are listed below.

## Blockers

- Preprocessing QA passed on 2026-12-23 after Step B and PII clearance.
- `judge.max_tokens` is now 2048 and `embeddings.eval_model` is now `BAAI/bge-large-en-v1.5`. Extraction `max_tokens` remains TBD.
- Browser competency labelling page: `data/annotations/competency_labeler.html` holds 102 questions. Human labels exist for 60. The 42 additional questions are unlabelled.
- Both baseline prompts are recorded: `prompts/baseline_v1.md` (`baseline_naive`) and `prompts/baseline_instructed_v1.md` (`baseline_instructed`). Shared N is now 10. Phase 1 generation has not started.
- JobBERT hybrid is recorded as `chosen_extractor`. LLM SkillSpan scores remain TBD. Test-set scores for the selected extractor are TBD. Phase 1 does not depend on extractor choice or gap annotation.
- Gap gold packets and human labels are missing. Packet export can now use the recorded JobBERT hybrid at $0, but packets were not written in this step.
- Classifier validation on ~100 human-labelled questions is incomplete: 60 of 102 questions have human labels. v2 classifier accuracy on those 60 is 0.65 (`20261223-232206-p0-classify-questions`).
- `embeddings.eval_model` is `BAAI/bge-large-en-v1.5`. The earlier pilot supporting metrics used `embeddings.filter_model`.
- Extraction and judge `max_tokens` remain TBD.
- Classifier prompt does not name the required JSON fields. In `20261223-002314-p0-pilot-live`, all 10 first GLM classification attempts failed schema validation and succeeded on retry.

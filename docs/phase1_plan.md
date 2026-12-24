# Phase 1 plan and gate checklist

Serves: RO3 | Phase 1.9.

This file records the Phase 1 gate. Each item is marked with evidence from a file or command. Phase 2 must not start until the gate passes.

Gate rule from the phase plan: both baselines frozen. Any later change to a baseline prompt, model, or generation parameter creates `baseline-v2` and requires a full re-run of both arms.

## Checklist

| item | status | evidence |
|---|---|---|
| 1.1 Freeze both prompts and shared generation settings | done | `prompts/baseline_v1.md` SHA-256 `2d4b5c90b668554aa3148881d7c8592b8d42c287706ce5122ad2502eab53af4d`. `prompts/baseline_instructed_v1.md` SHA-256 `6bf9c28cfae8bd97447853ce0e70b28657cef463733c01764b1ed13de7ea691a`. `configs/generation_common.yaml`: `gpt-6-luna`, `reasoning_effort=none`, `temperature=1.0`, `max_tokens=559`, `n_questions=10`, `max_words_per_question=40`. Spec freeze `configs/baseline_v1.freeze.json`. |
| 1.2 Dev-only pilot, calibration, cost estimate, approval | done | `docs/pilot_baseline.md`. Live runs `20261224-002113-p1-pilot-t1-compare-none-live`, `20261224-002127-p1-pilot-t1-compare-low-live`, `20261224-002140-p1-pilot-t1-confirm-none-live`, evaluation `20261224-002152-p1-pilot-t1-eval-live`. Chosen `reasoning_effort=none` and `max_tokens=559`. |
| 1.3 Generate both arms on all test pairs, including the human-eval subset | done | Test split n=200 in `data/splits/manifest.json`, including 50 `human_eval` pairs. Live runs `20261224-011546-p1-naive-main-live` and `20261224-011827-p1-instructed-main-live`: 200/200 sets each, seed 43. |
| 1.3 Three-seed repeats on 20 pairs for both arms | done | `data/splits/repeat20.json`. Repeat 1 is the main-run slice. Repeats 2 and 3: `20261224-005038-p1-naive-r2-live`, `20261224-005102-p1-naive-r3-live`, `20261224-005125-p1-instructed-r2-live`, `20261224-005148-p1-instructed-r3-live`. Seeds 43, 44 and 45. Nondeterminism `20261224-p1-nondeterminism-r123`. |
| 1.4 Automatic metrics for both arms | done | Main-run `analysis/metrics_per_set.csv` files. Classifier labels from `20261224-p1-score-main-classifier-live` (4,000/4,000). Coverage, L1 and entropy are present. |
| 1.4 GLM-5.3-Flash judge scores for both arms | done | `20261224-p1-judge-r1-live`: 400/400 sets. Prompt `prompts/judge_relevance_v1.md`. Stability `20261224-p1-judge-stability-r2-live`. Judge scores remain secondary to later human ratings. |
| 1.5 Baseline results section in `report.md` | done | `report.md` sections 4.10–4.12, 5.9, 6.1 and Appendix A. Treatment results TBD. No improvement claim. |
| 1.5 Update `progress.md` and `docs/costs.md` | done | Phase 1 spend $0.4401615 of $10. Cumulative project cost $0.4536215. |
| 1.5 Hash freeze and verify script | done | `scripts/freeze_baseline.py` wrote `experiments/BASELINE_FREEZE.json`. `scripts/verify_baseline_freeze.py` returned ok. Pre-commit definition `.pre-commit-config.yaml` and CI `.github/workflows/baseline-freeze.yml` run the verifier. Hooks were not installed into `.git/`. |
| 1.5 Tag git `baseline-v1` | not done | Tag was requested only if every item is green. The working tree is dirty, HEAD is `80340fad9a2031b4a87120dbf54eb7ee6a2a8b2e` (`phase 1.6 complete`), and a commit was not requested. Tagging that commit would omit the later freeze artefacts. |
| Gate: both baselines frozen | partial | Output hashes are recorded and verify cleanly. The git tag `baseline-v1` is not created. Phase 2 is not started. |

## Gate status

**Open.** The scientific Phase 1 artefacts are frozen and `scripts/verify_baseline_freeze.py` passes, but step 1.5 is incomplete because `baseline-v1` has not been tagged. Phase 2 was not started.

## Remaining items

- Commit the Phase 1 freeze files if requested.
- Create tag `baseline-v1` only after that commit, and only if the verifier still passes.
- Do not change a frozen baseline prompt, model, or generation parameter without creating `baseline-v2`.

# Human-eval addendum: treatment arm is T′

The committed protocol in `docs/human_eval_protocol.md` names conditions **T** and **B1**. That file is not rewritten.

After `docs/selector_tprime_adoption.md`, the treatment arm **T** in any new blinded study is the **T′** selector (dimension quotas + reserved non-gap slots + weighted MMR remainder), not historical `competency_weighted_mmr`.

## Rubric pilot (ready to rate)

Five primary-30 pairs sampled with seed `20261126`:

```bash
PYTHONPATH=backend python experiments/scripts/prepare_human_eval_pilot.py
```

Inputs: `experiments/human_eval/inputs/pilot5_Tprime_vs_B1.json`.  
Manifest: `experiments/human_eval/manifest_pilot.json`.  
Rater UI: `experiments/human_eval/rater_app.html`.  
Launch checklist: `docs/human_eval_launch.md`.

Blinded keys remain `T` / `B1`; here **T means T′**.

## Exploratory main (15-item cap, offline HTML)

After the rubric pilot (≥5 complete raters), build the capped exploratory main pack
from primary-30 pairs **excluding** the pilot sample. Holdout-30 still has no T′
questions, so this is not the confirmatory holdout study.

```bash
PYTHONPATH=backend python experiments/scripts/prepare_human_eval_main_offline.py
```

- Inputs: `experiments/human_eval/inputs/main15_Tprime_vs_B1.json` (seed `20261207`)
- Manifest: `experiments/human_eval/manifest_main.json`
- Offline packs: `experiments/human_eval/offline/main_R{N}/rater_R{N}.html` (per-rater Vercel root or open in browser)
- Cap: **15 items per rater** (hard limit in the prepare script)

Label this contrast **exploratory**. Confirmatory main study stays holdout-30.

Full primary-30 (30 items) must not be assigned to one rater. Prefer the capped offline pack above, or:

```bash
PYTHONPATH=backend python experiments/human_eval/build_study.py \
  --inputs experiments/human_eval/inputs/main15_Tprime_vs_B1.json \
  --raters R1 R2 R3 \
  --mode main
```

## Holdout main study

When holdout T pools are generated, use `--selection tprime`. Do not build a main study from historical weighted-MMR treatment files.

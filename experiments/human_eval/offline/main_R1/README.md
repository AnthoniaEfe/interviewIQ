# Offline main pack — R1

**Mode:** main (exploratory primary-15; holdout-30 T′ not generated yet)  
**Cap:** 15 items  
**Seed:** 20261207  
**Rater:** R1 only

This directory is a **standalone Vercel project root**. Deploy it separately from
`main_R2` / `main_R3` so each rater gets an independent URL.

## Files

| File | Role |
| --- | --- |
| `rater_R1.html` | Blinded rating UI (self-contained; works offline too) |
| `vercel.json` | Rewrites `/` → `/rater_R1.html` |

## Deploy on Vercel (this folder only)

1. Create a **new** Vercel project (do not reuse another rater’s project).
2. Set the project **Root Directory** to `experiments/human_eval/offline/main_R1`.
3. Framework: Other / static. No build command; output is this directory.
4. Deploy. The site root serves `rater_R1.html`.

Do not point one Vercel project at more than one `main_R*` folder.

## How to rate

1. Open the deployed URL (or open `rater_R1.html` via File → Open).
2. Score Set X and Set Y with the rubric. Ratings save in this browser’s localStorage.
3. When all 15 items are complete, download CSV and send it to the study owner.

Do not open another rater’s HTML or URL. Do not use AI assistance. Do not guess methods.

## Owner files

- Inputs: `experiments/human_eval/inputs/main15_Tprime_vs_B1.json`
- Manifest: `experiments/human_eval/manifest_main.json`
- Condition key (gitignored): `experiments/human_eval/keys/condition_key_main.json`

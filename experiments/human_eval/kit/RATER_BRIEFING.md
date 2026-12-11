# Rater briefing

You are rating interview questions for a thesis. You are not one of the
gold-set annotators, and you should not use that pack.

## Task

You rate the items in your pack (pilot: **five**; exploratory main: **fifteen**).
Each item shows one job and one candidate, then **Set X** and **Set Y**. Score
each set from 1 to 5 on relevance, coverage, and non-redundancy, using the
anchors in the study rubric. Then choose Set X, Set Y, or no preference.

The two sets are different methods. The page does not say which is which. Do
not try to guess.

## Effort

Use the measured median time from the completed rubric pilot when the study
owner sends it. Until then, plan a multi-hour session for the 15-item main pack.
Do not treat any number in this file as a measured duration.

## How to work — offline main pack (preferred for main)

1. Open **your** pack only: the personal Vercel URL, or `rater_R*.html` via File → Open.
2. No API URL or token is required (hosted packs still store ratings in this browser only).
3. Score Set X and Set Y, set a preference, and Save. Progress is stored in this
   browser only.
4. When every item is complete, use **Download results (CSV)** and send that file
   to the study owner.

Do not open another rater’s HTML file.

## How to work — online pilot / API (legacy)

You receive a personal token. There is no account and no password.

Open `experiments/human_eval/rater_app.html` (or the hosted `/rater` URL), paste
the API base if needed, mode (`pilot` or `main`), and your token, then Load
session. Save ratings as you go. Download CSV when finished.

## Independence

Work alone. Do not discuss items with other raters. **Do not use AI assistance**
to choose scores.

## Problems

If scores disappear after reload, the download button stays disabled after all
items look complete, or you see a label other than Set X and Set Y, stop and
email the contact who sent the pack.

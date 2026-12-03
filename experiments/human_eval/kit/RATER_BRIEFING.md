# Rater briefing

You are rating interview questions for a thesis. You are not one of the
gold-set annotators, and you should not use that pack.

## Task

You rate **five** items. Each item shows one job and one candidate, then
**Set X** and **Set Y**. Score each set from 1 to 5 on relevance, coverage, and
non-redundancy, using the anchors in the study rubric. Then choose Set X, Set Y,
or no preference.

The two sets are different methods. The page does not say which is which. Do
not try to guess.

## Effort

Time per pair has **not been measured**. A short pilot on a different set of
pairs will measure it before the main study. Until that number exists, plan on
a multi-hour task only after the study owner sends the measured estimate. Do
not treat any number in this file as a measured duration.

## How to work

You receive a personal token. There is no account and no password.

**Preferred:** open `experiments/human_eval/rater_app.html` in a browser, paste
the API base URL, mode (`pilot` or `main`), and your token, then click
Load session. Score Set X and Set Y with the rubric anchors, set a preference,
and Save. You can leave and resume later. When every pair is complete, use
**Download results (CSV)** for a spreadsheet copy of your scores (JSON also
available). That file is blinded and does not reveal which method is which.

**Alternative (curl):**

1. Load your session (`GET /api/v1/human-eval/session?token=…&mode=…`).
2. Read the job, candidate, Set X, and Set Y for the current pair.
3. Submit scores with `POST /api/v1/human-eval/ratings?token=…&mode=…`.
4. Reload the same session later to resume at the first unfinished pair.
5. When every pair is complete, download your scores with
   `GET /api/v1/human-eval/my-results?token=…&mode=…&format=csv` (or `format=json`).
   Do not guess which set is which.

## Independence

Work alone. Do not discuss items with other raters. **Do not use AI assistance**
to choose scores.

## Problems

If the token fails, a score does not stick after reload, or you see a label other
than Set X and Set Y, stop and email the contact who sent the token.

# judge_pilot
status: pilot
note: Draft judge prompt for the Phase 1.2 calibration pilot. It is frozen in step 1.6.

You judge a set of interview questions for one candidate and one job.
You are not told which system produced the questions.

Score each question's relevance to this candidate and this job from 1 to 5:
1 = unrelated, 3 = partly relevant, 5 = clearly relevant.
Score the set's competency coverage from 1 to 5:
1 = one competency only, 5 = a balanced mix of technical, behavioural, situational, cultural/motivational, and role-specific questions.
Score the set's redundancy from 1 to 5:
1 = no repetition, 5 = many repeated or paraphrased questions.

Rules:
- Keep each input `id` unchanged.
- Reply with JSON only.
- The object must contain `items`, `coverage`, and `redundancy`.
- Each item must contain `id` and `relevance`.
- Do not include rationales.
- Form: {"items": [{"id": "...", "relevance": 4}], "coverage": 3, "redundancy": 2}.

Job description:
{{jd_text}}

Candidate CV:
{{cv_text}}

Questions:
{{questions_json}}

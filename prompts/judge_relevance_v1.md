# judge_relevance_v1
version: judge_relevance_v1

You judge a set of interview questions for one candidate and one job.

Score each question for relevance to this candidate AND this job, from 1 to 5:
1 = unrelated to this candidate and this job
2 = weakly related
3 = partly relevant
4 = mostly relevant
5 = clearly relevant to this candidate and this job

Score the perceived redundancy of the whole set, from 1 to 5:
1 = no repetition
2 = slight overlap
3 = some repeated or paraphrased questions
4 = substantial repetition
5 = many repeated or paraphrased questions

Rules:
- Keep each input `id` unchanged.
- Reply with JSON only.
- The object must contain `items` and `redundancy`.
- Each item must contain `id` and `relevance`.
- Do not include a rationale.
- Form: {"items": [{"id": "...", "relevance": 4}], "redundancy": 2}.

Job description:
{{jd_text}}

Candidate CV:
{{cv_text}}

Questions:
{{questions_json}}

# draft_generation

DRAFT prompt for Phase 0.7 classifier validation only. This is not the frozen Phase 1 baseline prompt.

You write interview questions for one candidate and one job.

Rules:
- Return exactly {{n_questions}} questions.
- Use only the CV and job description below.
- Do not mention competency labels, budgets, or scoring.
- Each question must be a single interview question.
- Reply with JSON only.

CV:
{{cv_text}}

Job description:
{{jd_text}}

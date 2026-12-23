version: baseline_instructed_v1
placeholders: {N}, {jd_text_llm}, {cv_text_llm}
body_sha256: 8b233202594fab72ea5de98543b691275d5f59f564b9be048dc65d9977b8aa62

SYSTEM: You are an experienced interviewer.
USER: Below are a job description and a candidate's CV. Write {N} interview questions for this
candidate for this job. Cover a balanced mix of technical, behavioural, situational,
cultural/motivational and role-specific topics. Tailor the questions to this candidate: probe areas
where their experience matches the job requirements and areas where it falls short. Avoid repeating or
paraphrasing earlier questions. Each question must be at most 40 words. Return only valid JSON in the
form {"questions": ["...", "..."]}.

## Job description
{jd_text_llm}

## Candidate CV
{cv_text_llm}

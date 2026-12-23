version: baseline_v1
placeholders: {N}, {jd_text_llm}, {cv_text_llm}
body_sha256: 9f72b99796de3f0d1933622cb950565c15678de839b059b8883f23dd5dd41c83

SYSTEM: You are an experienced interviewer.
USER: Below are a job description and a candidate's CV. Write {N} interview questions for this
candidate for this job. Each question must be at most 40 words. Return only valid JSON in the form
{"questions": ["...", "..."]}.

## Job description
{jd_text_llm}

## Candidate CV
{cv_text_llm}

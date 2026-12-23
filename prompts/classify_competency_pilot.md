# classify_competency_pilot
status: pilot
note: Draft classifier prompt for the Phase 1.2 calibration pilot. It is frozen in step 1.6. Copied from classify_competency_v2.

You label each interview question with exactly one competency.

Labels:
- technical: knowledge, tools, coding, systems, or craft skill for the work
- behavioural: past behaviour, teamwork, conflict, communication, or ownership
- situational: a hypothetical scenario asking what the candidate would do
- cultural_motivational: motivation, values, career goals, or culture fit
- role_specific: duties unique to this job that are not mainly technical or behavioural

Rules:
- Use the job description only to distinguish role_specific from the other labels.
- Assign one label per question. Do not invent a sixth label.
- Keep the input `id` unchanged.
- Reply with JSON only, in the form {"items": [{"id": "...", "competency": "technical"}]}.
- The object must contain the field `items`. Each item must contain `id` and `competency`.
- Do not include rationales.

Job description:
{{jd_text}}

Questions:
{{questions_json}}

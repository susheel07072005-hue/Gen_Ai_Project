# AutoExam (free-tier starter)

Syllabus text -> question paper with weighted rubrics -> faculty approval -> student answer
summarised, matched to the rubric with quoted evidence, scored by code, compared with a human grader.

## Run
```bash
pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY from aistudio.google.com
python -m pytest -q         # 34 tests, no quota used
streamlit run app.py        # start with Provider = mock, then switch to gemini
```

## Free-tier rules built in
Gemini free tier (as shown in AI Studio): about 20 requests/day, 5/minute per model.
- Cache: identical request is never sent twice (`data/llm_cache.sqlite`).
- Daily budget (default 18) stops before the API does; counts every attempt, including retries.
- Pacing: calls spaced to stay under 5/min (rpm=4).
- Quota day is Pacific time; it resets at midnight Pacific (about 12:30 pm IST).
- Free-tier prompts may be used by Google to improve products: use only syllabus text and
  consented or synthetic answers.

## Request cost
| Action | Requests |
|---|---|
| One question + rubric | 1 |
| One answer, with summary | 2 |
| One answer, no summary (baseline) | 1 |

So one day of quota is roughly 3 questions + 7 answers. That is enough to build and demo,
not to run the full experiment (about 450 answers). That needs the paid API, see below.

## Scoring
`marks = max_marks * sum(weight * credit) / sum(weight)`; credit 1 / 0.5 / 0.
Marks are rounded to the nearest 0.5. The model only labels each rubric point and quotes evidence;
a point whose quote is not found in the student's text counts as missing.

## Running the experiment
Mark every answer in every condition from one command, instead of clicking through the UI:

```bash
python -m experiments.run_experiment --answers experiments/answers.csv
python -m experiments.run_experiment --answers answers.csv --provider mock      # dry run
python -m experiments.run_experiment --answers answers.csv --tau-sweep 0.7,0.8,0.9
python -m experiments.run_experiment --answers answers.csv --inject injected.csv
```

Copy `experiments/answers.example.csv` and fill it in: `question_id, student, answer,
human1, human2`. Question ids come from tab 2, and the question must be approved.

Conditions: **C1** one request, no summary; **C2** summary then match; **C3** C2's labels
scored with verification off. C3 and `--tau-sweep` cost no quota, because the request is
identical to C2's and comes from the cache.

Outputs land in `experiments/results/`: `per_answer.csv`, `per_point.csv` (one row per
rubric point, for error analysis), `metrics.json`, and `report.md` with the agreement
table ready to paste.

A run that hits the daily budget stops cleanly and says so. Re-run the same command the
next day: finished answers come from the cache, so only the remaining ones cost quota.

## Scale-up (next step)
Everything model-specific is in `autoexam/llm.py`. Switch Provider to `claude` and set
`ANTHROPIC_API_KEY`; nothing else changes. Then build `experiments/` (batch runner, baseline,
ablations) on top of `evaluate_answer(..., use_summary=, verify_evidence=)`.

`mock` provider is a keyword matcher for testing only. Never report results from it.

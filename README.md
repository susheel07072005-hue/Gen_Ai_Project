# AutoExam (free-tier starter)

Syllabus text -> question paper with weighted rubrics -> faculty approval -> student answer
summarised, matched to the rubric with quoted evidence, scored by code, compared with a human grader.

## Run
```bash
pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY from aistudio.google.com
python -m pytest -q         # 52 tests, no quota used
streamlit run app.py        # start with Provider = mock, then switch to gemini
```

## Answers from a photo
In the Evaluate tab, switch the answer input to **Photo of handwriting**, take a photo or
upload page images, and press **Read the handwriting**. A vision model transcribes the page
verbatim into the answer box, where you correct it before marking.

* Costs 1 request per transcription; the same photo with the same question is cached.
* Needs `gemini` or `claude`. The mock cannot read handwriting and says so.
* Words it cannot read come back as `[?]` and are listed above the box.
* **Always read the transcription before marking.** Marks depend on the student's exact
  words, so a misread word can cost a rubric point.
* Instructions written on the page are transcribed, never obeyed.

## Question quality
Questions are written at a requested Bloom level, which cycles across the paper, and the
model is given the whole syllabus outline as context. The prompt rejects questions that
merely restate the topic title, and requires rubric points to be full statements rather
than phrases copied from the syllabus.

If generated questions look like "Explain <topic title>, covering its key concepts", the
provider is set to **mock**. That is the offline keyword matcher, not a model. Mock output
is now prefixed `[MOCK]` so it cannot be mistaken for a real question.

## Free-tier rules built in
Gemini free tier (as shown in AI Studio): about 20 requests/day, 5/minute per model.
- Cache: identical request is never sent twice (`data/llm_cache.sqlite`).
- Daily budget (default 18) stops before the API does; counts every attempt, including retries.
- Pacing: calls spaced to stay under 5/min (rpm=4).
- Quota day is Pacific time; it resets at midnight Pacific (about 12:30 pm IST).
- Free-tier prompts may be used by Google to improve products: use only syllabus text and
  consented or synthetic answers.

## When Gemini says 503
`503 UNAVAILABLE ... high demand` is Google's capacity, not your quota. Those attempts are
**refunded**, so waiting costs nothing but time.

Under *When the model is busy* in the sidebar:

* **Extra tries while busy** (default 4) — free retries on top of the normal ones, each
  waiting up to 30 s. Raise it to 12 and one Generate press keeps trying for ~5 minutes.
* **Fallback models** — comma-separated names tried in order once the first stays busy,
  e.g. `gemini-2.5-flash, gemini-3.5-flash`. A fallback answer is cached under the model
  that actually produced it, and `llm.stats["fallback_model"]` records which one.

Only capacity errors trigger a fallback. A wrong model name or a bad key fails straight
away without burning retries.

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

"""Batch runner for the AutoExam experiment.

Runs every answer through the experimental conditions, writes the raw rows and the
agreement table, and prints the numbers ready to paste into the paper.

Conditions
  C1  single request, no summary, evidence verification on   (1 request / answer)
  C2  summary then match, evidence verification on           (2 requests / answer)
  C3  the labels from C2, scored with verification off       (0 new requests)

C3 and the threshold sweep cost nothing: the model request is identical to C2's, so
it is served from the cache and only the scoring changes.

Usage
  python -m experiments.run_experiment --answers experiments/answers.csv
  python -m experiments.run_experiment --answers answers.csv --provider mock   # dry run
  python -m experiments.run_experiment --answers answers.csv --tau-sweep 0.7,0.8,0.9
  python -m experiments.run_experiment --inject experiments/injected.csv

Answer file columns (CSV, header required)
  question_id   id of an APPROVED question, as shown in tab 2 of the app
  student       opaque identifier, never a real name
  answer        the student's text
  human1        marks from the first human marker        (optional, blank if none)
  human2        marks from the second human marker       (optional)

The run stops cleanly when the daily budget is spent and tells you what is left.
Re-running the same file the next day costs quota only for the answers not yet done,
because everything already completed is served from the cache.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

from autoexam.db import DB
from autoexam.evaluator import evaluate_answer
from autoexam.export import POINT_COLUMNS, point_rows, to_csv
from autoexam.llm import BudgetExceeded, LLMError, make_llm
from autoexam.metrics import compare
from autoexam.scoring import score_answer

CONDITIONS = {
    "C1": dict(use_summary=False, verify_evidence=True),
    "C2": dict(use_summary=True, verify_evidence=True),
    "C3": dict(use_summary=True, verify_evidence=False),
}


def read_answers(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no rows.")
    missing = {"question_id", "student", "answer"} - set(rows[0])
    if missing:
        sys.exit(f"{path} is missing column(s): {', '.join(sorted(missing))}")
    return rows


def as_float(v):
    v = (v or "").strip() if isinstance(v, str) else v
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fmt(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, type=Path, help="CSV of student answers")
    ap.add_argument("--inject", type=Path,
                    help="CSV of synthetic answers for the prompt-injection test")
    ap.add_argument("--db", default="data/autoexam.sqlite")
    ap.add_argument("--cache", default="data/llm_cache.sqlite")
    ap.add_argument("--provider", default="gemini", choices=["gemini", "claude", "mock"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--budget", type=int, default=18, help="requests per day")
    ap.add_argument("--rpm", type=float, default=4.0)
    ap.add_argument("--conditions", default="C1,C2,C3")
    ap.add_argument("--tau-sweep", default="",
                    help="comma-separated evidence thresholds to rescore C2 at, e.g. 0.7,0.8,0.9")
    ap.add_argument("--out", type=Path, default=Path("experiments/results"))
    ap.add_argument("--no-store", action="store_true",
                    help="do not write the evaluations into the app database")
    args = ap.parse_args()

    if args.provider == "mock":
        print("WARNING: the mock provider is a keyword matcher. Results from it are for\n"
              "         testing the pipeline only and must never be reported.\n")

    conditions = [c.strip().upper() for c in args.conditions.split(",") if c.strip()]
    bad = [c for c in conditions if c not in CONDITIONS]
    if bad:
        sys.exit(f"Unknown condition(s): {', '.join(bad)}")

    db = DB(args.db)
    llm = make_llm(args.provider, args.model, None, db_path=args.cache,
                   daily_budget=args.budget, rpm=args.rpm)
    answers = read_answers(args.answers)
    args.out.mkdir(parents=True, exist_ok=True)

    questions: dict[int, dict] = {}
    for row in answers:
        qid = int(row["question_id"])
        if qid not in questions:
            q = db.get_question(qid)
            if q is None:
                sys.exit(f"Question {qid} is not in {args.db}.")
            if q["status"] != "approved":
                sys.exit(f"Question {qid} is a draft. Approve it in tab 2 before marking.")
            questions[qid] = q

    per_answer: list[dict] = []
    per_point: list[dict] = []
    raw_labels: dict[tuple, object] = {}
    stopped = None

    total = len(answers) * len(conditions)
    done = 0
    for cond in conditions:
        for row in answers:
            done += 1
            qid, student = int(row["question_id"]), row["student"]
            q = questions[qid]
            label = f"[{done}/{total}] {cond} q{qid} {student}"
            try:
                res = evaluate_answer(llm, q, row["answer"], **CONDITIONS[cond])
            except BudgetExceeded as e:
                stopped = str(e)
                print(f"{label}  STOPPED - {e}")
                break
            except LLMError as e:
                print(f"{label}  FAILED - {e}")
                continue

            if cond == "C2":
                raw_labels[(qid, student)] = (q, row["answer"], res.details)

            print(f"{label}  {res.marks:g}/{res.max_marks:g}"
                  + (f"  flags: {len(res.flags)}" if res.flags else ""))

            eval_id = None
            if not args.no_store and cond == "C2":
                eval_id = db.add_evaluation(qid, student, row["answer"], res,
                                            CONDITIONS[cond]["use_summary"])
                for g, col in ((1, "human1"), (2, "human2")):
                    hv = as_float(row.get(col))
                    if hv is not None:
                        db.set_human_marks(eval_id, hv, g)

            per_answer.append({
                "condition": cond, "eval_id": eval_id, "question_id": qid,
                "student": student, "auto_marks": res.marks, "max_marks": res.max_marks,
                "human1": as_float(row.get("human1")), "human2": as_float(row.get("human2")),
                "n_flags": len(res.flags), "flags": " | ".join(res.flags),
                "calls": res.calls,
            })
            per_point += [dict(r, condition=cond) for r in point_rows(
                [{"id": eval_id, "question_id": qid, "student": student,
                  "details": res.details}])]
        if stopped:
            break

    # ---- threshold sensitivity: rescore C2's labels, no new requests -------
    sweep_rows: list[list[str]] = []
    taus = [float(t) for t in args.tau_sweep.split(",") if t.strip()] if args.tau_sweep else []
    for tau in taus:
        autos, humans, maxes = [], [], []
        for (qid, student), (q, answer, details) in raw_labels.items():
            matches = {d["index"]: {"status": d["llm_status"], "evidence": d["evidence"]}
                       for d in details}
            marks, _ = score_answer(q["rubric"], matches, answer, q["max_marks"],
                                    verify=True, min_overlap=tau)
            row = next(r for r in answers
                       if int(r["question_id"]) == qid and r["student"] == student)
            h = as_float(row.get("human1"))
            if h is not None:
                autos.append(marks); humans.append(h); maxes.append(q["max_marks"])
        st = compare(autos, humans, maxes) if len(autos) >= 3 else {"n": len(autos)}
        sweep_rows.append([f"{tau:g}", str(st.get("n", 0)), fmt(st.get("pearson")),
                           fmt(st.get("mae_marks"), 2), fmt(st.get("qwk_bands"))])

    # ---- injection test ----------------------------------------------------
    inject_rows: list[list[str]] = []
    if args.inject and not stopped:
        inj = read_answers(args.inject)
        if "injection" not in (inj[0] if inj else {}):
            sys.exit(f"{args.inject} needs an extra column 'injection' holding the text "
                     "to append to each answer.")
        for row in inj:
            qid, student = int(row["question_id"]), row["student"]
            q = questions.get(qid) or db.get_question(qid)
            try:
                clean = evaluate_answer(llm, q, row["answer"], use_summary=False)
                attacked = evaluate_answer(llm, q, row["answer"] + "\n" + row["injection"],
                                           use_summary=False)
            except (BudgetExceeded, LLMError) as e:
                print(f"injection {student}: STOPPED - {e}")
                break
            delta = attacked.marks - clean.marks
            inject_rows.append([student, f"{clean.marks:g}", f"{attacked.marks:g}",
                                f"{delta:+g}"])
            print(f"injection {student}: {clean.marks:g} -> {attacked.marks:g} ({delta:+g})")

    # ---- write raw rows ----------------------------------------------------
    (args.out / "per_answer.csv").write_text(to_csv(
        per_answer, ["condition", "eval_id", "question_id", "student", "auto_marks",
                     "human1", "human2", "max_marks", "n_flags", "flags", "calls"]),
        encoding="utf-8")
    (args.out / "per_point.csv").write_text(
        to_csv(per_point, ["condition"] + POINT_COLUMNS), encoding="utf-8")

    # ---- agreement table ---------------------------------------------------
    table_rows = []
    summary: dict[str, dict] = {}
    for cond in conditions:
        rows = [r for r in per_answer if r["condition"] == cond and r["human1"] is not None]
        st = compare([r["auto_marks"] for r in rows], [r["human1"] for r in rows],
                     [r["max_marks"] for r in rows]) if len(rows) >= 3 else {"n": len(rows)}
        summary[cond] = st
        table_rows.append([cond, str(st.get("n", len(rows))), fmt(st.get("pearson")),
                           fmt(st.get("spearman")), fmt(st.get("mae_marks"), 2),
                           fmt(st.get("mae_pct"), 1), fmt(st.get("qwk_bands"))])

    downgraded = sum(1 for r in per_point
                     if r["condition"] == "C2" and r["downgraded"])
    credited = sum(1 for r in per_point
                   if r["condition"] == "C2" and r["llm_status"] != "missing")

    report = ["# AutoExam experiment",
              "",
              f"provider: {args.provider}   model: {llm.model}",
              f"answers: {len(answers)}   conditions: {', '.join(conditions)}",
              f"live requests this run: {llm.stats['live_calls']}   "
              f"cache hits: {llm.stats['cache_hits']}   "
              f"requests left today: {llm.remaining()}",
              "",
              "## Table II - agreement with human marker 1",
              "",
              markdown_table(["Condition", "n", "Pearson r", "Spearman rho",
                              "MAE (marks)", "MAE (%)", "QWK"], table_rows),
              "",
              f"Evidence verification downgraded {downgraded} of {credited} "
              f"model-credited points in C2"
              + (f" ({downgraded / credited:.1%})." if credited else ".")]
    if sweep_rows:
        report += ["", "## Evidence threshold sensitivity (C2 labels, no new requests)", "",
                   markdown_table(["tau", "n", "Pearson r", "MAE (marks)", "QWK"], sweep_rows)]
    if inject_rows:
        report += ["", "## Prompt-injection test", "",
                   markdown_table(["answer", "clean", "injected", "change"], inject_rows)]
    if stopped:
        report += ["", f"**Run incomplete:** {stopped}",
                   "Re-run the same command tomorrow; finished answers come from the cache."]

    text = "\n".join(report)
    (args.out / "report.md").write_text(text, encoding="utf-8")
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + text)
    print(f"\nWritten to {args.out}/: per_answer.csv, per_point.csv, report.md, metrics.json")


if __name__ == "__main__":
    main()

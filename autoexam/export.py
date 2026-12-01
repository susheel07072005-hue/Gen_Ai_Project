"""Turn stored evaluations into flat rows for analysis.

Two shapes are produced:
  * answer rows  - one per evaluation, the marks and flags
  * point rows   - one per rubric point, with the label, the evidence and whether
                   verification kept it. This is what an error analysis needs:
                   per-answer marks say *that* the system disagreed with a human,
                   per-point rows say *where*.
"""
from __future__ import annotations

from typing import Any, Iterable

ANSWER_COLUMNS = ["eval_id", "question_id", "student", "question", "auto_marks",
                  "human1", "human2", "max_marks", "used_summary", "n_flags",
                  "flags", "created"]

POINT_COLUMNS = ["eval_id", "question_id", "student", "index", "point", "weight",
                 "llm_status", "status", "downgraded", "credit", "evidence"]


def answer_rows(evaluations: Iterable[dict]) -> list[dict[str, Any]]:
    """One row per evaluation."""
    out = []
    for e in evaluations:
        flags = e.get("flags") or []
        out.append({
            "eval_id": e.get("id"),
            "question_id": e.get("question_id"),
            "student": e.get("student"),
            "question": e.get("question"),
            "auto_marks": e.get("auto_marks"),
            "human1": e.get("human1"),
            "human2": e.get("human2"),
            "max_marks": e.get("max_marks"),
            "used_summary": bool(e.get("used_summary")),
            "n_flags": len(flags),
            "flags": " | ".join(flags),
            "created": e.get("created"),
        })
    return out


def point_rows(evaluations: Iterable[dict]) -> list[dict[str, Any]]:
    """One row per rubric point of every evaluation.

    `downgraded` marks a point the model judged covered or partial but whose
    evidence quote could not be verified in the answer, so it scored zero. The
    share of downgraded points is the headline number for the verification step.
    """
    out = []
    for e in evaluations:
        for d in e.get("details") or []:
            out.append({
                "eval_id": e.get("id"),
                "question_id": e.get("question_id"),
                "student": e.get("student"),
                "index": d.get("index"),
                "point": d.get("point"),
                "weight": d.get("weight"),
                "llm_status": d.get("llm_status"),
                "status": d.get("status"),
                "downgraded": d.get("llm_status") != d.get("status"),
                "credit": d.get("credit"),
                "evidence": d.get("evidence"),
            })
    return out


def downgrade_rate(evaluations: Iterable[dict]) -> dict[str, float | int]:
    """How often evidence verification removed credit."""
    rows = point_rows(evaluations)
    positive = [r for r in rows if r["llm_status"] != "missing"]
    dropped = [r for r in positive if r["downgraded"]]
    return {
        "points": len(rows),
        "model_credited": len(positive),
        "downgraded": len(dropped),
        "downgrade_rate": (len(dropped) / len(positive)) if positive else 0.0,
    }


def to_csv(rows: list[dict[str, Any]], columns: list[str]) -> str:
    """CSV text with a fixed column order, safe for empty input."""
    import csv
    import io

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()

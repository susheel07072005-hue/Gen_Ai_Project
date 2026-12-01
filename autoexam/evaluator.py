"""Answer evaluation: (optional) summarise -> match against rubric -> code scores it.

Calls per answer: 2 with summarisation, 1 without (the baseline for the ablation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import prompts
from .llm import LLM
from .schemas import Evaluation, Summary
from .scoring import MIN_EVIDENCE_WORDS, score_answer


@dataclass
class EvalResult:
    marks: float
    max_marks: float
    details: list[dict]
    feedback: str
    summary: list[str] | None = None
    calls: int = 0
    flags: list[str] = field(default_factory=list)


def evaluate_answer(
    llm: LLM,
    question: dict,
    answer: str,
    use_summary: bool = True,
    verify_evidence: bool = True,
    min_overlap: float = 0.8,
    min_words: int = MIN_EVIDENCE_WORDS,
) -> EvalResult:
    """Evaluate one answer. `min_overlap` and `min_words` set how strict evidence
    verification is; both are passed straight to the scorer so the same labels can
    be rescored at other thresholds from cache, costing no further requests."""
    flags: list[str] = []
    if not answer.strip():
        rub = question["rubric"]
        marks, details = score_answer(rub, {}, "", question["max_marks"], verify_evidence,
                                      min_overlap, min_words)
        return EvalResult(marks, question["max_marks"], details, "No answer was written.",
                          None, 0, ["empty answer"])

    calls = 0
    key_points = None
    if use_summary:
        s: Summary = llm.call(prompts.SUMMARY_SYSTEM,
                              prompts.summary_prompt(question["question"], answer), Summary)
        key_points = s.key_points
        calls += 1

    ev: Evaluation = llm.call(
        prompts.MATCH_SYSTEM,
        prompts.match_prompt(question["question"], question["max_marks"],
                             question["rubric"], answer, key_points),
        Evaluation,
    )
    calls += 1

    n_points = len(question["rubric"])
    seen = [m.index for m in ev.matches]
    matches = {m.index: {"status": m.status, "evidence": m.evidence} for m in ev.matches}

    repeated = sorted({i for i in seen if seen.count(i) > 1})
    if repeated:
        flags.append(f"model judged point(s) {repeated} more than once; "
                     "only its last judgement was used")
    unknown = sorted({i for i in seen if not 1 <= i <= n_points})
    if unknown:
        flags.append(f"model returned point number(s) {unknown} that are not in the rubric; ignored")

    marks, details = score_answer(question["rubric"], matches, answer,
                                  question["max_marks"], verify_evidence,
                                  min_overlap, min_words)

    dropped = [d["index"] for d in details if d["llm_status"] != d["status"]]
    if dropped:
        flags.append(f"evidence not found in answer for point(s) {dropped}; counted as missing")
    unmatched = [i for i in range(1, len(question["rubric"]) + 1) if i not in matches]
    if unmatched:
        flags.append(f"model skipped point(s) {unmatched}; counted as missing")
    if len(answer.split()) > 400:
        flags.append("very long answer; check for padding")

    return EvalResult(marks, question["max_marks"], details, ev.feedback,
                      key_points, calls, flags)

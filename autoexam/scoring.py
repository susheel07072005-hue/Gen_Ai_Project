"""Deterministic scoring. The LLM never produces marks; code does.

marks = max_marks * sum(weight * credit) / sum(weight)
A point judged covered/partial but with no verifiable evidence quote is treated as missing.
"""
from __future__ import annotations

import re

CREDIT = {"covered": 1.0, "partial": 0.5, "missing": 0.0}

MIN_EVIDENCE_WORDS = 3  # a shorter quote cannot show that a rubric point was really made


def _tokens(s: str) -> list[str]:
    """Lower-cased whole words; punctuation and case are ignored."""
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def _ordered_overlap(ev: list[str], ans: list[str]) -> int:
    """How many of `ev`'s words occur in `ans` in the same order (longest run)."""
    prev = [0] * (len(ans) + 1)
    for e in ev:
        cur = [0]
        for j, a in enumerate(ans):
            cur.append(prev[j] + 1 if e == a else max(cur[j], prev[j + 1]))
        prev = cur
    return prev[-1]


def evidence_ok(answer: str, evidence: str, min_overlap: float = 0.8,
                min_words: int = MIN_EVIDENCE_WORDS) -> bool:
    """True if the quoted evidence really appears in the student's answer.

    Whole words only, order preserved: the quote needs at least `min_words`
    words, and at least `min_overlap` of them must occur in the answer in the
    same order. An exact run of words scores 1.0 and always passes; the margin
    below 1.0 tolerates a small copy error. Matching whole words in order
    rejects a stray short word, a fragment of a longer word ("ion" inside
    "regression"), and a quote that reuses the answer's vocabulary in a
    different order.
    """
    ev = _tokens(evidence)
    if len(ev) < min_words:
        return False
    ans = _tokens(answer)
    if not ans:
        return False
    return _ordered_overlap(ev, ans) / len(ev) >= min_overlap


def round_half(x: float) -> float:
    import math

    return math.floor(x * 2 + 0.5) / 2  # nearest 0.5, ties round up (no banker's rounding)


def score_answer(
    rubric: list[dict],
    matches: dict[int, dict],
    answer: str,
    max_marks: float,
    verify: bool = True,
    min_overlap: float = 0.8,
    min_words: int = MIN_EVIDENCE_WORDS,
) -> tuple[float, list[dict]]:
    """Return (marks, per-point details).

    rubric: [{"point": str, "weight": int}, ...]
    matches: {1-based index: {"status": str, "evidence": str}}
    min_overlap / min_words: how strict evidence verification is. Exposed so the
    same model labels can be rescored at several thresholds without new requests.
    """
    total_w = sum(p["weight"] for p in rubric)
    if total_w <= 0:
        return 0.0, []
    earned = 0.0
    details = []
    for i, p in enumerate(rubric, start=1):
        m = matches.get(i, {"status": "missing", "evidence": ""})
        llm_status = m["status"]
        status = llm_status
        if verify and status != "missing" and not evidence_ok(
                answer, m.get("evidence", ""), min_overlap, min_words):
            status = "missing"
        credit = CREDIT[status]
        earned += p["weight"] * credit
        details.append(
            {
                "index": i,
                "point": p["point"],
                "weight": p["weight"],
                "llm_status": llm_status,
                "status": status,
                "evidence": m.get("evidence", ""),
                "credit": credit,
            }
        )
    marks = round_half(max_marks * earned / total_w)
    return min(marks, max_marks), details

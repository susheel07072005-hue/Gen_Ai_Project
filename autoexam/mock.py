"""Offline stand-in for an LLM so the whole app and test suite run with zero quota.

It is a keyword matcher, not a language model: good enough to exercise every code path,
not to judge quality. Never report results from it.
"""
from __future__ import annotations

import re

from .llm import Provider
from .schemas import (Evaluation, GeneratedQuestion, PointMatch, RubricPoint,
                      Summary, Transcription)

STOP = set(
    "a an the of and or to in on for is are was were be by with as at that this it its from "
    "which can into their these those also used use using".split()
)


def toks(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2}


def sentences(s: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", s.strip())
    return [p.strip() for p in parts if p.strip()]


def _between(prompt: str, start: str, end: str | None = None) -> str:
    i = prompt.find(start)
    if i < 0:
        return ""
    i += len(start)
    j = prompt.find(end, i) if end else -1
    return prompt[i:j if j >= 0 else len(prompt)].strip()


class MockProvider(Provider):
    name = "mock"
    metered = False

    def generate(self, model, system, prompt, schema, temperature, images=None):
        if schema.__name__ == "Transcription":
            return self._transcription(images)
        handler = {
            "GeneratedQuestion": self._question,
            "Summary": self._summary,
            "Evaluation": self._evaluation,
        }[schema.__name__]
        return handler(prompt)

    @staticmethod
    def _transcription(images) -> Transcription:
        n = len(images or [])
        return Transcription(
            text=f"[MOCK TRANSCRIPTION of {n} image(s)] The mock provider cannot read "
                 "handwriting. Switch Provider to gemini or claude to transcribe a real photo.",
            unclear=[])

    def _question(self, prompt: str) -> GeneratedQuestion:
        title = _between(prompt, "TOPIC:", "\n")
        text = _between(prompt, "TEXT:")
        phrases = [p.strip(" -•\t") for p in re.split(r"[.;\n,]", text)]
        phrases = [p for p in phrases if len(p.split()) >= 2][:5]
        if len(phrases) < 2:
            phrases = (phrases + [title, f"{title} basics"])[:2]
        weights = [3, 2, 2, 1, 1]
        return GeneratedQuestion(
            question=f"[MOCK - not a real exam question] Explain {title}, "
                     "covering its key concepts.",
            bloom_level="Understand",
            rubric=[RubricPoint(point=p, weight=weights[i]) for i, p in enumerate(phrases)],
        )

    def _summary(self, prompt: str) -> Summary:
        ans = _between(prompt, "STUDENT_ANSWER:")
        pts = sentences(ans)[:8] or ["(no content)"]
        return Summary(key_points=pts)

    def _evaluation(self, prompt: str) -> Evaluation:
        rubric_txt = _between(prompt, "RUBRIC:", "STUDENT_")
        answer = _between(prompt, "STUDENT_ANSWER:")
        sents = sentences(answer)
        matches = []
        for line in rubric_txt.splitlines():
            m = re.match(r"(\d+)\. \[w=\d+\] (.+)", line.strip())
            if not m:
                continue
            idx, point = int(m.group(1)), m.group(2)
            pt = toks(point)
            best, best_s = 0.0, ""
            for s in sents:
                ov = len(pt & toks(s)) / len(pt) if pt else 0.0
                if ov > best:
                    best, best_s = ov, s
            if best >= 0.6:
                matches.append(PointMatch(index=idx, status="covered", evidence=best_s))
            elif best >= 0.3:
                matches.append(PointMatch(index=idx, status="partial", evidence=best_s))
            else:
                matches.append(PointMatch(index=idx, status="missing", evidence=""))
        got = sum(1 for m in matches if m.status != "missing")
        fb = (f"You addressed {got} of {len(matches)} expected points. "
              "Add the missing ideas with a short explanation for each.")
        return Evaluation(matches=matches, feedback=fb)

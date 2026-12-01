"""Question + rubric generation: one LLM call per question."""
from __future__ import annotations

from typing import Callable

from . import prompts
from .llm import LLM
from .schemas import GeneratedQuestion
from .syllabus import Topic


def pick_topics(topics: list[Topic], n: int) -> list[Topic]:
    """Evenly spaced selection so a small n still spans the whole syllabus."""
    if n >= len(topics):
        return list(topics)
    step = len(topics) / n
    return [topics[int(i * step)] for i in range(n)]


def generate_questions(
    llm: LLM,
    course: str,
    topics: list[Topic],
    n: int,
    max_marks: int = 10,
    on_progress: Callable[[int, int, str], None] | None = None,
    force: bool = False,
) -> list[dict]:
    """Generate `n` questions. `force=True` bypasses the cache, so asking again for
    the same topic gives a different draft instead of the stored one."""
    chosen = pick_topics(topics, n)
    out = []
    for i, t in enumerate(chosen, 1):
        if on_progress:
            on_progress(i, len(chosen), t.title)
        gq: GeneratedQuestion = llm.call(
            prompts.GEN_SYSTEM, prompts.gen_prompt(course, t.title, t.text, max_marks),
            GeneratedQuestion, temperature=0.4, force=force,
        )
        out.append({
            "topic": t.title,
            "question": gq.question,
            "bloom": gq.bloom_level,
            "max_marks": max_marks,
            "rubric": [r.model_dump() for r in gq.rubric],
        })
    return out

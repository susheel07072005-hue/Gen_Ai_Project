"""Question + rubric generation: one LLM call per question."""
from __future__ import annotations

from typing import Callable

from . import prompts
from .llm import LLM
from .prompts import BLOOM_LEVELS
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
    blooms: list[str] | None = None,
) -> list[dict]:
    """Generate `n` questions. `force=True` bypasses the cache, so asking again for
    the same topic gives a different draft instead of the stored one."""
    chosen = pick_topics(topics, n)
    # Cycle the requested cognitive levels across the paper so it is not all recall.
    levels = [b for b in (blooms or ["Understand", "Apply", "Analyze"]) if b in BLOOM_LEVELS] \
        or ["Understand"]
    outline = [t.title for t in topics]
    out = []
    for i, t in enumerate(chosen, 1):
        if on_progress:
            on_progress(i, len(chosen), t.title)
        bloom = levels[(i - 1) % len(levels)]
        gq: GeneratedQuestion = llm.call(
            prompts.GEN_SYSTEM,
            prompts.gen_prompt(course, t.title, t.text, max_marks, bloom, outline),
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

"""Syllabus text -> topic chunks. Plain code, no LLM call."""
from __future__ import annotations

import re
from dataclasses import dataclass

KEYWORD = r"(?:unit|module|chapter|topic|section)"

# "Unit 2: Trees", "Module II - Trees", "Chapter 3 Trees", "Unit 4"
HEADING_NUMBERED = re.compile(
    rf"^\s*{KEYWORD}\s*[-–:.]?\s*(\d{{1,3}}|[ivxlcdm]{{1,7}})\b[\s\-–:.)]*(.*)$",
    re.IGNORECASE,
)
# "Unit: Trees" — no number, but a separator straight after the keyword
HEADING_PLAIN = re.compile(rf"^\s*{KEYWORD}\s*[-–:]\s*(\S.*)$", re.IGNORECASE)


def _heading(line: str) -> tuple[str, str] | None:
    """Return (number, title) if the line is a unit heading, else None.

    A heading carries a unit number ("Unit 2: Trees", "Module II - Trees") or a
    separator straight after the keyword ("Unit: Trees"). A sentence that merely
    begins with one of the keywords ("Unit vectors have length one.",
    "Section headers are numbered.") is not a heading, so its text stays with
    the current topic instead of starting an empty one that is later dropped.
    """
    m = HEADING_NUMBERED.match(line)
    if m:
        return m.group(1).strip(), (m.group(2) or "").strip()
    m = HEADING_PLAIN.match(line)
    if m:
        return "", m.group(1).strip()
    return None


@dataclass
class Topic:
    id: int
    title: str
    text: str


def parse_syllabus(raw: str, max_chars: int = 1500) -> list[Topic]:
    """Split on 'Unit/Module/Chapter N: Title' headings; else on blank-line blocks."""
    lines = [l.rstrip() for l in raw.replace("\r", "").split("\n")]
    blocks: list[tuple[str, list[str]]] = []
    cur_title, cur = None, []
    for line in lines:
        h = _heading(line) if line.strip() else None
        if h and (h[0] or h[1]):
            if cur_title is not None or cur:
                blocks.append((cur_title or "Untitled", cur))
            num, rest = h
            cur_title = f"Unit {num}: {rest}" if num and rest else (rest or f"Unit {num}")
            cur = []
        else:
            cur.append(line)
    if cur_title is not None or cur:
        blocks.append((cur_title or "Untitled", cur))

    # No headings found: use blank-line separated paragraphs.
    if len(blocks) == 1 and blocks[0][0] == "Untitled":
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        blocks = [(p.split("\n")[0][:60], p.split("\n")[1:] or [p]) for p in paras]

    topics: list[Topic] = []
    for title, body in blocks:
        text = " ".join(l.strip(" -•\t") for l in body if l.strip()).strip()
        if len(text) < 20:
            continue
        # Oversized unit: split into parts so each prompt stays small.
        if len(text) > max_chars:
            chunks = _split(text, max_chars)
            for k, c in enumerate(chunks, 1):
                topics.append(Topic(len(topics) + 1, f"{title} (part {k})", c))
        else:
            topics.append(Topic(len(topics) + 1, title, text))
    return topics


def _split(text: str, size: int) -> list[str]:
    out, cur = [], ""
    for s in re.split(r"(?<=[.;])\s+", text):
        if cur and len(cur) + len(s) > size:
            out.append(cur.strip())
            cur = ""
        cur += s + " "
    if cur.strip():
        out.append(cur.strip())
    return out

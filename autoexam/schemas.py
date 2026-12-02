"""Pydantic schemas for every structured LLM output."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RubricPoint(BaseModel):
    point: str = Field(description="One specific idea a correct answer must contain")
    weight: int = Field(ge=1, le=5, description="Importance, 1 (minor) to 5 (essential)")


class GeneratedQuestion(BaseModel):
    question: str
    bloom_level: Literal["Remember", "Understand", "Apply", "Analyze"]
    rubric: list[RubricPoint] = Field(min_length=2, max_length=8)


class Summary(BaseModel):
    key_points: list[str] = Field(min_length=1, max_length=12)


class PointMatch(BaseModel):
    index: int = Field(description="1-based index of the rubric point")
    status: Literal["covered", "partial", "missing"]
    evidence: str = Field(
        description="Exact quote copied from the student answer; empty string if missing"
    )


class Evaluation(BaseModel):
    matches: list[PointMatch]
    feedback: str = Field(description="2-3 sentences of feedback addressed to the student")


class Transcription(BaseModel):
    text: str = Field(description="The handwriting copied out verbatim, mistakes and all")
    unclear: list[str] = Field(
        default_factory=list,
        description="Best guesses for words written as [?] in the text",
    )

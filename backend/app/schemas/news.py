"""Normalized news item schema."""

from pydantic import BaseModel, Field


class NewsImpact(BaseModel):
    team: str
    summary: str
    tags: list[str] = Field(default_factory=list)
    impact_score: float
    confidence: float


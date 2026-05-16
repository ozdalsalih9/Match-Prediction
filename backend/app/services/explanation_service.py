"""Explanation service that prefers local LLM and falls back to templates."""

from __future__ import annotations

from app.llm.client import generate_llm_explanation
from app.llm.fallback import template_explanation


async def explain_prediction(
    home_name: str,
    away_name: str,
    probabilities: dict[str, float],
    model_available: bool,
    payload: dict[str, object],
) -> str:
    llm_text = await generate_llm_explanation(payload)
    if llm_text:
        return llm_text
    return template_explanation(home_name, away_name, probabilities, model_available)


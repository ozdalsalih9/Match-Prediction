"""Ollama-compatible local LLM client."""

from __future__ import annotations

import httpx

from app.core.config import settings
from app.llm.prompts import build_explanation_prompt


async def generate_llm_explanation(payload: dict[str, object]) -> str | None:
    if not settings.enable_llm:
        return None
    prompt = build_explanation_prompt(payload)
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            response = await client.post(
                f"{settings.ollama_base_url.rstrip('/')}/api/generate",
                json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            )
            response.raise_for_status()
            data = response.json()
            text = str(data.get("response", "")).strip()
            return text or None
    except httpx.HTTPError:
        return None


"""News provider protocol."""

from __future__ import annotations

from typing import Protocol

from app.schemas.news import NewsImpact


class NewsProvider(Protocol):
    def impacts_for_team(self, team_name: str) -> list[NewsImpact]:
        ...


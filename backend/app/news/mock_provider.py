"""Mock news provider used until RSS/API integrations are added."""

from __future__ import annotations

from app.schemas.news import NewsImpact


class MockNewsProvider:
    def impacts_for_team(self, team_name: str) -> list[NewsImpact]:
        return [
            NewsImpact(
                team=team_name,
                summary="MVP mock haber verisi: gercek haber kaynagi bagli degil.",
                tags=[],
                impact_score=0.0,
                confidence=0.0,
            )
        ]


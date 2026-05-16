"""Score prediction rating interfaces."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OffensiveDefensiveRatings:
    offensive: float
    defensive: float


def berrar_style_ratings(goals_for: float, goals_against: float, matches: int, league_goals_avg: float) -> OffensiveDefensiveRatings:
    """Baseline offensive/defensive interface inspired by goal-rate ratings.

    TODO: replace this with a fuller Berrar-style rating implementation once the
    project has a richer exact-score training loop. Poisson remains the MVP
    score predictor.
    """
    if matches <= 0:
        return OffensiveDefensiveRatings(offensive=1.0, defensive=1.0)
    baseline = max(league_goals_avg, 0.05)
    return OffensiveDefensiveRatings(
        offensive=max(goals_for / matches / baseline, 0.05),
        defensive=max(goals_against / matches / baseline, 0.05),
    )

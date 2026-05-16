"""Placeholder pi-rating style interface.

This is intentionally simple for the MVP. It exposes home/away dynamic ratings
behind an interface that can later be replaced with a fuller pi-rating
implementation without changing feature engineering callers.
"""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_PI_RATING = 0.0


@dataclass(frozen=True)
class PiTeamRating:
    home: float = DEFAULT_PI_RATING
    away: float = DEFAULT_PI_RATING


def update_pi_rating(
    home_rating: PiTeamRating,
    away_rating: PiTeamRating,
    home_goals: int,
    away_goals: int,
    learning_rate: float = 0.08,
) -> tuple[PiTeamRating, PiTeamRating]:
    goal_diff = float(home_goals - away_goals)
    expected_diff = home_rating.home - away_rating.away
    error = goal_diff - expected_diff
    home_next = PiTeamRating(
        home=home_rating.home + learning_rate * error,
        away=home_rating.away + learning_rate * error * 0.35,
    )
    away_next = PiTeamRating(
        home=away_rating.home - learning_rate * error * 0.35,
        away=away_rating.away - learning_rate * error,
    )
    return home_next, away_next

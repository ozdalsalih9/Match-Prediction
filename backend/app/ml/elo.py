"""Simple ELO rating implementation for football match outcomes."""

from __future__ import annotations

DEFAULT_ELO = 1500.0
DEFAULT_K_FACTOR = 20.0


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def actual_scores(result: str) -> tuple[float, float]:
    if result == "H":
        return 1.0, 0.0
    if result == "A":
        return 0.0, 1.0
    if result == "D":
        return 0.5, 0.5
    raise ValueError(f"Unsupported result: {result}")


def update_elo(
    home_elo: float,
    away_elo: float,
    result: str,
    k_factor: float = DEFAULT_K_FACTOR,
) -> tuple[float, float]:
    home_actual, away_actual = actual_scores(result)
    home_expected = expected_score(home_elo, away_elo)
    away_expected = expected_score(away_elo, home_elo)
    return (
        home_elo + k_factor * (home_actual - home_expected),
        away_elo + k_factor * (away_actual - away_expected),
    )


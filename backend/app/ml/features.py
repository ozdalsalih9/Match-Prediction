"""Feature engineering for match result classification."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.ml.elo import DEFAULT_ELO, update_elo
from app.ml.pi_rating import PiTeamRating, update_pi_rating
from app.ml.poisson import result_probabilities_from_expected_goals
from app.models.advanced_metrics import TeamInjurySnapshot
from app.models.external_rating import ExternalTeamRating
from app.models.match import Match
from app.models.team import Team

BASE_FEATURE_COLUMNS = [
    "home_last5_points",
    "away_last5_points",
    "home_last5_goals_for",
    "away_last5_goals_for",
    "home_last5_goals_against",
    "away_last5_goals_against",
    "home_win_rate_last5",
    "away_win_rate_last5",
    "home_last10_points",
    "away_last10_points",
    "home_last10_goals_for",
    "away_last10_goals_for",
    "home_last10_goals_against",
    "away_last10_goals_against",
    "home_win_rate_last10",
    "away_win_rate_last10",
    "home_current_season_points",
    "away_current_season_points",
    "home_current_season_goals_for",
    "away_current_season_goals_for",
    "home_current_season_goals_against",
    "away_current_season_goals_against",
    "home_current_season_win_rate",
    "away_current_season_win_rate",
    "home_advantage",
    "elo_home",
    "elo_away",
    "elo_diff",
    "h2h_home_win_rate",
    "h2h_draw_rate",
    "h2h_away_win_rate",
    "league_position_diff",
    "rest_days_home",
    "rest_days_away",
    "optional_news_impact_home",
    "optional_news_impact_away",
]

POISSON_FEATURE_COLUMNS = [
    "poisson_home_win_prob",
    "poisson_draw_prob",
    "poisson_away_win_prob",
    "poisson_expected_home_goals",
    "poisson_expected_away_goals",
    "poisson_expected_total_goals",
    "poisson_goal_diff",
]

DRAW_FEATURE_COLUMNS = [
    "elo_abs_diff",
    "form_abs_diff",
    "points_abs_diff",
    "goals_for_abs_diff",
    "goals_against_abs_diff",
    "recent_goal_diff_abs",
    "expected_goal_diff_abs",
    "expected_total_goals",
]

RECENCY_FEATURE_COLUMNS = [
    f"{side}_last{window}_{metric}"
    for side in ("home", "away")
    for window in (5, 6, 9)
    for metric in ("points", "goals_for", "goals_against", "goal_difference", "win_pct", "draw_pct", "loss_pct")
]

SEASON_FEATURE_COLUMNS = [
    "point_per_match_home",
    "point_per_match_away",
    "home_previous_season_points",
    "away_previous_season_points",
    "home_previous_season_goals_for",
    "away_previous_season_goals_for",
    "home_previous_season_goals_against",
    "away_previous_season_goals_against",
    "home_previous_season_goal_difference",
    "away_previous_season_goal_difference",
]

VENUE_FEATURE_COLUMNS = [
    "home_venue_win_pct",
    "home_venue_draw_pct",
    "home_venue_goals_for_avg",
    "home_venue_goals_against_avg",
    "away_venue_win_pct",
    "away_venue_draw_pct",
    "away_venue_goals_for_avg",
    "away_venue_goals_against_avg",
]

RATING_FEATURE_COLUMNS = [
    "home_attack_rating",
    "home_defense_rating",
    "away_attack_rating",
    "away_defense_rating",
    "home_specific_rating",
    "away_specific_rating",
]

CLUBELO_FEATURE_COLUMNS = [
    "home_clubelo_rating",
    "away_clubelo_rating",
    "clubelo_rating_diff",
    "clubelo_rating_abs_diff",
    "home_clubelo_power_score",
    "away_clubelo_power_score",
    "clubelo_power_diff",
    "clubelo_power_abs_diff",
]

CLUBELO_DERIVED_FEATURE_COLUMNS = [
    "clubelo_expected_home_prob",
    "clubelo_expected_away_prob",
    "clubelo_expected_draw_prob",
    "clubelo_rating_gap_bucket",
    "clubelo_power_gap_bucket",
    "clubelo_elo_consensus_diff",
]

ADDITIONAL_DRAW_FEATURE_COLUMNS = [
    "home_draw_pct_last5",
    "away_draw_pct_last5",
    "home_draw_pct_last9",
    "away_draw_pct_last9",
    "league_draw_pct",
    "poisson_draw_probability",
]

INJURY_FEATURE_COLUMNS = [
    "home_injury_penalty",
    "away_injury_penalty",
    "injury_impact_diff",
    "home_missing_players_count",
    "away_missing_players_count",
    "missing_players_diff",
]

FEATURE_COLUMNS = list(
    dict.fromkeys(
        BASE_FEATURE_COLUMNS
        + POISSON_FEATURE_COLUMNS
        + DRAW_FEATURE_COLUMNS
        + RECENCY_FEATURE_COLUMNS
        + SEASON_FEATURE_COLUMNS
        + VENUE_FEATURE_COLUMNS
        + RATING_FEATURE_COLUMNS
        + CLUBELO_FEATURE_COLUMNS
        + CLUBELO_DERIVED_FEATURE_COLUMNS
        + ADDITIONAL_DRAW_FEATURE_COLUMNS
        + INJURY_FEATURE_COLUMNS
    )
)


def with_clubelo(columns: list[str]) -> list[str]:
    return list(dict.fromkeys(columns + CLUBELO_FEATURE_COLUMNS + CLUBELO_DERIVED_FEATURE_COLUMNS))


FEATURE_SETS = {
    "baseline_current": with_clubelo(BASE_FEATURE_COLUMNS),
    "current_plus_recency": with_clubelo(BASE_FEATURE_COLUMNS + RECENCY_FEATURE_COLUMNS + SEASON_FEATURE_COLUMNS),
    "current_plus_venue": with_clubelo(BASE_FEATURE_COLUMNS + VENUE_FEATURE_COLUMNS),
    "current_plus_draw": with_clubelo(
        BASE_FEATURE_COLUMNS + POISSON_FEATURE_COLUMNS + DRAW_FEATURE_COLUMNS + ADDITIONAL_DRAW_FEATURE_COLUMNS
    ),
    "current_plus_rating": with_clubelo(BASE_FEATURE_COLUMNS + RATING_FEATURE_COLUMNS),
    "current_plus_clubelo": with_clubelo(BASE_FEATURE_COLUMNS),
    "current_plus_injuries": with_clubelo(BASE_FEATURE_COLUMNS + INJURY_FEATURE_COLUMNS),
    "all_features": FEATURE_COLUMNS,
}


@dataclass(frozen=True)
class TeamMatchSnapshot:
    points: int
    goals_for: int
    goals_against: int
    won: bool
    played_at: date
    result: str = "D"


@dataclass
class FeatureState:
    form5: dict[int, deque[TeamMatchSnapshot]]
    form6: dict[int, deque[TeamMatchSnapshot]]
    form9: dict[int, deque[TeamMatchSnapshot]]
    form10: dict[int, deque[TeamMatchSnapshot]]
    season_form: dict[int, list[TeamMatchSnapshot]]
    previous_season_form: dict[int, list[TeamMatchSnapshot]]
    elos: dict[int, float]
    pi_ratings: dict[int, PiTeamRating]
    h2h: dict[tuple[int, int], list[str]]
    table_points: dict[int, int]
    table_goal_diff: dict[int, int]
    last_played: dict[int, date]
    league_seasons: dict[str, str]
    league_teams: dict[str, set[int]]
    global_match_count: int
    global_home_goals: int
    global_away_goals: int
    team_home_matches: dict[int, int]
    team_away_matches: dict[int, int]
    team_home_goals_for: dict[int, int]
    team_home_goals_against: dict[int, int]
    team_away_goals_for: dict[int, int]
    team_away_goals_against: dict[int, int]
    team_home_wins: dict[int, int]
    team_home_draws: dict[int, int]
    team_away_wins: dict[int, int]
    team_away_draws: dict[int, int]
    league_match_count: dict[str, int]
    league_draw_count: dict[str, int]


def initial_state() -> FeatureState:
    return FeatureState(
        form5=defaultdict(lambda: deque(maxlen=5)),
        form6=defaultdict(lambda: deque(maxlen=6)),
        form9=defaultdict(lambda: deque(maxlen=9)),
        form10=defaultdict(lambda: deque(maxlen=10)),
        season_form=defaultdict(list),
        previous_season_form=defaultdict(list),
        elos=defaultdict(lambda: DEFAULT_ELO),
        pi_ratings=defaultdict(PiTeamRating),
        h2h=defaultdict(list),
        table_points=defaultdict(int),
        table_goal_diff=defaultdict(int),
        last_played={},
        league_seasons={},
        league_teams=defaultdict(set),
        global_match_count=0,
        global_home_goals=0,
        global_away_goals=0,
        team_home_matches=defaultdict(int),
        team_away_matches=defaultdict(int),
        team_home_goals_for=defaultdict(int),
        team_home_goals_against=defaultdict(int),
        team_away_goals_for=defaultdict(int),
        team_away_goals_against=defaultdict(int),
        team_home_wins=defaultdict(int),
        team_home_draws=defaultdict(int),
        team_away_wins=defaultdict(int),
        team_away_draws=defaultdict(int),
        league_match_count=defaultdict(int),
        league_draw_count=defaultdict(int),
    )


def points_for(result: str, is_home: bool) -> int:
    if result == "D":
        return 1
    return 3 if (result == "H" and is_home) or (result == "A" and not is_home) else 0


def summarize_form(history: deque[TeamMatchSnapshot]) -> tuple[float, float, float, float]:
    if not history:
        return 0.0, 0.0, 0.0, 0.0
    played = len(history)
    return (
        float(sum(item.points for item in history)),
        float(sum(item.goals_for for item in history)),
        float(sum(item.goals_against for item in history)),
        float(sum(1 for item in history if item.won) / played),
    )


def summarize_window(history: deque[TeamMatchSnapshot]) -> dict[str, float]:
    if not history:
        return {
            "points": 0.0,
            "goals_for": 0.0,
            "goals_against": 0.0,
            "goal_difference": 0.0,
            "win_pct": 0.0,
            "draw_pct": 0.0,
            "loss_pct": 0.0,
        }
    played = len(history)
    wins = sum(1 for item in history if item.points == 3)
    draws = sum(1 for item in history if item.points == 1)
    losses = played - wins - draws
    goals_for = sum(item.goals_for for item in history)
    goals_against = sum(item.goals_against for item in history)
    return {
        "points": float(sum(item.points for item in history)),
        "goals_for": float(goals_for),
        "goals_against": float(goals_against),
        "goal_difference": float(goals_for - goals_against),
        "win_pct": float(wins / played),
        "draw_pct": float(draws / played),
        "loss_pct": float(losses / played),
    }


def summarize_season(history: list[TeamMatchSnapshot]) -> tuple[float, float, float, float]:
    if not history:
        return 0.0, 0.0, 0.0, 0.0
    played = len(history)
    return (
        float(sum(item.points for item in history)),
        float(sum(item.goals_for for item in history)),
        float(sum(item.goals_against for item in history)),
        float(sum(1 for item in history if item.won) / played),
    )


def season_totals(history: list[TeamMatchSnapshot]) -> dict[str, float]:
    if not history:
        return {
            "points": 0.0,
            "goals_for": 0.0,
            "goals_against": 0.0,
            "goal_difference": 0.0,
            "points_per_match": 0.0,
        }
    points = sum(item.points for item in history)
    goals_for = sum(item.goals_for for item in history)
    goals_against = sum(item.goals_against for item in history)
    return {
        "points": float(points),
        "goals_for": float(goals_for),
        "goals_against": float(goals_against),
        "goal_difference": float(goals_for - goals_against),
        "points_per_match": float(points / len(history)),
    }


def ensure_match_season(state: FeatureState, match: Match) -> None:
    current = state.league_seasons.get(match.league)
    if current == match.season:
        return

    previous_teams = state.league_teams[match.league]
    if previous_teams:
        league_average_elo = sum(state.elos[team_id] for team_id in previous_teams) / len(previous_teams)
        for team_id in previous_teams:
            state.elos[team_id] = state.elos[team_id] * 0.75 + league_average_elo * 0.25
            state.previous_season_form[team_id] = list(state.season_form[team_id])
            state.table_points[team_id] = 0
            state.table_goal_diff[team_id] = 0
            state.season_form[team_id] = []

    state.league_seasons[match.league] = match.season
    state.league_teams[match.league].update({match.home_team_id, match.away_team_id})


def h2h_rates(state: FeatureState, home_team_id: int, away_team_id: int) -> tuple[float, float, float]:
    key = tuple(sorted((home_team_id, away_team_id)))
    results = state.h2h[key]
    if not results:
        return 0.0, 0.0, 0.0
    home_wins = 0
    draws = 0
    away_wins = 0
    for encoded in results:
        historical_home, result = encoded.split(":")
        historical_home_id = int(historical_home)
        if result == "D":
            draws += 1
        elif (result == "H" and historical_home_id == home_team_id) or (
            result == "A" and historical_home_id == away_team_id
        ):
            home_wins += 1
        else:
            away_wins += 1
    total = len(results)
    return home_wins / total, draws / total, away_wins / total


def league_position(state: FeatureState, team_id: int) -> int:
    teams = set(state.table_points) | {team_id}
    ordered = sorted(
        teams,
        key=lambda item: (state.table_points[item], state.table_goal_diff[item]),
        reverse=True,
    )
    return ordered.index(team_id) + 1


def rest_days(state: FeatureState, team_id: int, match_date: date) -> int:
    previous = state.last_played.get(team_id)
    if not previous:
        return 7
    return max((match_date - previous).days, 0)


def poisson_expected_goals_from_state(
    state: FeatureState,
    home_team_id: int,
    away_team_id: int,
) -> tuple[float, float]:
    league_home_average = state.global_home_goals / state.global_match_count if state.global_match_count else 1.35
    league_away_average = state.global_away_goals / state.global_match_count if state.global_match_count else 1.10

    home_home_matches = state.team_home_matches[home_team_id]
    away_away_matches = state.team_away_matches[away_team_id]

    home_attack = (
        state.team_home_goals_for[home_team_id] / home_home_matches if home_home_matches else league_home_average
    )
    home_defense_allowed = (
        state.team_home_goals_against[home_team_id] / home_home_matches
        if home_home_matches
        else league_away_average
    )
    away_attack = (
        state.team_away_goals_for[away_team_id] / away_away_matches if away_away_matches else league_away_average
    )
    away_defense_allowed = (
        state.team_away_goals_against[away_team_id] / away_away_matches
        if away_away_matches
        else league_home_average
    )

    home_expected = (home_attack + away_defense_allowed + league_home_average) / 3.0
    away_expected = (away_attack + home_defense_allowed + league_away_average) / 3.0
    return max(float(home_expected), 0.05), max(float(away_expected), 0.05)


def safe_rate(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def venue_features(state: FeatureState, home_team_id: int, away_team_id: int) -> dict[str, float]:
    home_matches = state.team_home_matches[home_team_id]
    away_matches = state.team_away_matches[away_team_id]
    return {
        "home_venue_win_pct": safe_rate(state.team_home_wins[home_team_id], home_matches),
        "home_venue_draw_pct": safe_rate(state.team_home_draws[home_team_id], home_matches),
        "home_venue_goals_for_avg": safe_rate(state.team_home_goals_for[home_team_id], home_matches),
        "home_venue_goals_against_avg": safe_rate(state.team_home_goals_against[home_team_id], home_matches),
        "away_venue_win_pct": safe_rate(state.team_away_wins[away_team_id], away_matches),
        "away_venue_draw_pct": safe_rate(state.team_away_draws[away_team_id], away_matches),
        "away_venue_goals_for_avg": safe_rate(state.team_away_goals_for[away_team_id], away_matches),
        "away_venue_goals_against_avg": safe_rate(state.team_away_goals_against[away_team_id], away_matches),
    }


def rating_features(
    state: FeatureState,
    home_team_id: int,
    away_team_id: int,
    expected_home_goals: float,
    expected_away_goals: float,
) -> dict[str, float]:
    league_home_average = state.global_home_goals / state.global_match_count if state.global_match_count else 1.35
    league_away_average = state.global_away_goals / state.global_match_count if state.global_match_count else 1.10
    home_matches = state.team_home_matches[home_team_id]
    away_matches = state.team_away_matches[away_team_id]
    home_attack = safe_rate(state.team_home_goals_for[home_team_id], home_matches) or league_home_average
    home_defense_allowed = safe_rate(state.team_home_goals_against[home_team_id], home_matches) or league_away_average
    away_attack = safe_rate(state.team_away_goals_for[away_team_id], away_matches) or league_away_average
    away_defense_allowed = safe_rate(state.team_away_goals_against[away_team_id], away_matches) or league_home_average
    home_pi = state.pi_ratings[home_team_id]
    away_pi = state.pi_ratings[away_team_id]
    return {
        "home_attack_rating": float(home_attack / max(league_home_average, 0.05)),
        "home_defense_rating": float(home_defense_allowed / max(league_away_average, 0.05)),
        "away_attack_rating": float(away_attack / max(league_away_average, 0.05)),
        "away_defense_rating": float(away_defense_allowed / max(league_home_average, 0.05)),
        "home_specific_rating": float(home_pi.home + expected_home_goals),
        "away_specific_rating": float(away_pi.away + expected_away_goals),
    }


def feature_dict_for_match(
    state: FeatureState,
    home_team_id: int,
    away_team_id: int,
    match_date: date,
    league: str | None = None,
    optional_news_impact_home: float = 0.0,
    optional_news_impact_away: float = 0.0,
    home_injury_penalty: float = 0.0,
    away_injury_penalty: float = 0.0,
    home_missing_players_count: int = 0,
    away_missing_players_count: int = 0,
) -> dict[str, float]:
    home_points, home_for, home_against, home_win_rate = summarize_form(state.form5[home_team_id])
    away_points, away_for, away_against, away_win_rate = summarize_form(state.form5[away_team_id])
    home10_points, home10_for, home10_against, home10_win_rate = summarize_form(state.form10[home_team_id])
    away10_points, away10_for, away10_against, away10_win_rate = summarize_form(state.form10[away_team_id])
    home_season_points, home_season_for, home_season_against, home_season_win_rate = summarize_season(
        state.season_form[home_team_id]
    )
    away_season_points, away_season_for, away_season_against, away_season_win_rate = summarize_season(
        state.season_form[away_team_id]
    )
    home_elo = state.elos[home_team_id]
    away_elo = state.elos[away_team_id]
    h_home, h_draw, h_away = h2h_rates(state, home_team_id, away_team_id)
    expected_home_goals, expected_away_goals = poisson_expected_goals_from_state(state, home_team_id, away_team_id)
    poisson_home, poisson_draw, poisson_away = result_probabilities_from_expected_goals(
        expected_home_goals,
        expected_away_goals,
    )
    expected_goal_diff = expected_home_goals - expected_away_goals
    home_recent_goal_diff = home_for - home_against
    away_recent_goal_diff = away_for - away_against
    home_previous = season_totals(state.previous_season_form[home_team_id])
    away_previous = season_totals(state.previous_season_form[away_team_id])
    home_current = season_totals(state.season_form[home_team_id])
    away_current = season_totals(state.season_form[away_team_id])
    league_key = league or next(
        (league_name for league_name, teams in state.league_teams.items() if home_team_id in teams or away_team_id in teams),
        "",
    )
    league_draw_pct = safe_rate(state.league_draw_count[league_key], state.league_match_count[league_key]) if league_key else 0.0
    row = {
        "home_last5_points": home_points,
        "away_last5_points": away_points,
        "home_last5_goals_for": home_for,
        "away_last5_goals_for": away_for,
        "home_last5_goals_against": home_against,
        "away_last5_goals_against": away_against,
        "home_win_rate_last5": home_win_rate,
        "away_win_rate_last5": away_win_rate,
        "home_last10_points": home10_points,
        "away_last10_points": away10_points,
        "home_last10_goals_for": home10_for,
        "away_last10_goals_for": away10_for,
        "home_last10_goals_against": home10_against,
        "away_last10_goals_against": away10_against,
        "home_win_rate_last10": home10_win_rate,
        "away_win_rate_last10": away10_win_rate,
        "home_current_season_points": home_season_points,
        "away_current_season_points": away_season_points,
        "home_current_season_goals_for": home_season_for,
        "away_current_season_goals_for": away_season_for,
        "home_current_season_goals_against": home_season_against,
        "away_current_season_goals_against": away_season_against,
        "home_current_season_win_rate": home_season_win_rate,
        "away_current_season_win_rate": away_season_win_rate,
        "home_advantage": 1.0,
        "elo_home": home_elo,
        "elo_away": away_elo,
        "elo_diff": home_elo - away_elo,
        "h2h_home_win_rate": h_home,
        "h2h_draw_rate": h_draw,
        "h2h_away_win_rate": h_away,
        "league_position_diff": float(league_position(state, home_team_id) - league_position(state, away_team_id)),
        "rest_days_home": float(rest_days(state, home_team_id, match_date)),
        "rest_days_away": float(rest_days(state, away_team_id, match_date)),
        "optional_news_impact_home": optional_news_impact_home,
        "optional_news_impact_away": optional_news_impact_away,
        "home_injury_penalty": float(home_injury_penalty),
        "away_injury_penalty": float(away_injury_penalty),
        "injury_impact_diff": float(away_injury_penalty - home_injury_penalty),
        "home_missing_players_count": float(home_missing_players_count),
        "away_missing_players_count": float(away_missing_players_count),
        "missing_players_diff": float(away_missing_players_count - home_missing_players_count),
        "poisson_home_win_prob": poisson_home,
        "poisson_draw_prob": poisson_draw,
        "poisson_away_win_prob": poisson_away,
        "poisson_expected_home_goals": expected_home_goals,
        "poisson_expected_away_goals": expected_away_goals,
        "poisson_expected_total_goals": expected_home_goals + expected_away_goals,
        "poisson_goal_diff": expected_goal_diff,
        "elo_abs_diff": abs(home_elo - away_elo),
        "form_abs_diff": abs(home_points - away_points),
        "points_abs_diff": abs(home_season_points - away_season_points),
        "goals_for_abs_diff": abs(home_season_for - away_season_for),
        "goals_against_abs_diff": abs(home_season_against - away_season_against),
        "recent_goal_diff_abs": abs(home_recent_goal_diff - away_recent_goal_diff),
        "expected_goal_diff_abs": abs(expected_goal_diff),
        "expected_total_goals": expected_home_goals + expected_away_goals,
        "point_per_match_home": home_current["points_per_match"],
        "point_per_match_away": away_current["points_per_match"],
        "home_previous_season_points": home_previous["points"],
        "away_previous_season_points": away_previous["points"],
        "home_previous_season_goals_for": home_previous["goals_for"],
        "away_previous_season_goals_for": away_previous["goals_for"],
        "home_previous_season_goals_against": home_previous["goals_against"],
        "away_previous_season_goals_against": away_previous["goals_against"],
        "home_previous_season_goal_difference": home_previous["goal_difference"],
        "away_previous_season_goal_difference": away_previous["goal_difference"],
        "home_draw_pct_last5": summarize_window(state.form5[home_team_id])["draw_pct"],
        "away_draw_pct_last5": summarize_window(state.form5[away_team_id])["draw_pct"],
        "home_draw_pct_last9": summarize_window(state.form9[home_team_id])["draw_pct"],
        "away_draw_pct_last9": summarize_window(state.form9[away_team_id])["draw_pct"],
        "league_draw_pct": league_draw_pct,
        "poisson_draw_probability": poisson_draw,
        "home_clubelo_rating": 0.0,
        "away_clubelo_rating": 0.0,
        "clubelo_rating_diff": 0.0,
        "clubelo_rating_abs_diff": 0.0,
        "home_clubelo_power_score": 0.0,
        "away_clubelo_power_score": 0.0,
        "clubelo_power_diff": 0.0,
        "clubelo_power_abs_diff": 0.0,
        "clubelo_expected_home_prob": 0.0,
        "clubelo_expected_away_prob": 0.0,
        "clubelo_expected_draw_prob": 0.0,
        "clubelo_rating_gap_bucket": 0.0,
        "clubelo_power_gap_bucket": 0.0,
        "clubelo_elo_consensus_diff": 0.0,
    }
    for side, team_id in (("home", home_team_id), ("away", away_team_id)):
        for window, source in ((5, state.form5), (6, state.form6), (9, state.form9)):
            summary = summarize_window(source[team_id])
            for metric, value in summary.items():
                row[f"{side}_last{window}_{metric}"] = value
    row.update(venue_features(state, home_team_id, away_team_id))
    row.update(rating_features(state, home_team_id, away_team_id, expected_home_goals, expected_away_goals))
    return row


def enrich_clubelo_derived_features(row: dict[str, float]) -> dict[str, float]:
    rating_diff = float(row.get("clubelo_rating_diff") or 0.0)
    power_diff = float(row.get("clubelo_power_diff") or 0.0)
    elo_diff = float(row.get("elo_diff") or 0.0)
    if rating_diff == 0.0 and power_diff == 0.0:
        row.update(
            {
                "clubelo_expected_home_prob": 0.0,
                "clubelo_expected_away_prob": 0.0,
                "clubelo_expected_draw_prob": 0.0,
                "clubelo_rating_gap_bucket": 0.0,
                "clubelo_power_gap_bucket": 0.0,
                "clubelo_elo_consensus_diff": 0.0,
            }
        )
        return row

    expected_home = 1.0 / (1.0 + 10.0 ** (-rating_diff / 400.0))
    gap_strength = min(max(abs(rating_diff) / 500.0, abs(power_diff) / 45.0), 1.0)
    expected_draw = max(0.16, 0.29 - 0.11 * gap_strength)
    non_draw = 1.0 - expected_draw
    row.update(
        {
            "clubelo_expected_home_prob": float(non_draw * expected_home),
            "clubelo_expected_away_prob": float(non_draw * (1.0 - expected_home)),
            "clubelo_expected_draw_prob": float(expected_draw),
            "clubelo_rating_gap_bucket": float(min(abs(rating_diff) / 100.0, 6.0)),
            "clubelo_power_gap_bucket": float(min(abs(power_diff) / 10.0, 6.0)),
            "clubelo_elo_consensus_diff": float((0.65 * rating_diff) + (0.35 * elo_diff)),
        }
    )
    return row


def apply_match_to_state(state: FeatureState, match: Match) -> None:
    ensure_match_season(state, match)
    home_points = points_for(match.result, is_home=True)
    away_points = points_for(match.result, is_home=False)
    home_snapshot = TeamMatchSnapshot(
        points=home_points,
        goals_for=match.home_goals,
        goals_against=match.away_goals,
        won=match.result == "H",
        played_at=match.date,
        result=match.result,
    )
    away_snapshot = TeamMatchSnapshot(
        points=away_points,
        goals_for=match.away_goals,
        goals_against=match.home_goals,
        won=match.result == "A",
        played_at=match.date,
        result=match.result,
    )
    state.form5[match.home_team_id].append(home_snapshot)
    state.form5[match.away_team_id].append(away_snapshot)
    state.form6[match.home_team_id].append(home_snapshot)
    state.form6[match.away_team_id].append(away_snapshot)
    state.form9[match.home_team_id].append(home_snapshot)
    state.form9[match.away_team_id].append(away_snapshot)
    state.form10[match.home_team_id].append(home_snapshot)
    state.form10[match.away_team_id].append(away_snapshot)
    state.season_form[match.home_team_id].append(home_snapshot)
    state.season_form[match.away_team_id].append(away_snapshot)
    state.league_teams[match.league].update({match.home_team_id, match.away_team_id})
    state.table_points[match.home_team_id] += home_points
    state.table_points[match.away_team_id] += away_points
    state.table_goal_diff[match.home_team_id] += match.home_goals - match.away_goals
    state.table_goal_diff[match.away_team_id] += match.away_goals - match.home_goals
    state.last_played[match.home_team_id] = match.date
    state.last_played[match.away_team_id] = match.date
    state.h2h[tuple(sorted((match.home_team_id, match.away_team_id)))].append(f"{match.home_team_id}:{match.result}")
    state.elos[match.home_team_id], state.elos[match.away_team_id] = update_elo(
        state.elos[match.home_team_id],
        state.elos[match.away_team_id],
        match.result,
    )
    state.global_match_count += 1
    state.global_home_goals += match.home_goals
    state.global_away_goals += match.away_goals
    state.team_home_matches[match.home_team_id] += 1
    state.team_away_matches[match.away_team_id] += 1
    state.team_home_goals_for[match.home_team_id] += match.home_goals
    state.team_home_goals_against[match.home_team_id] += match.away_goals
    state.team_away_goals_for[match.away_team_id] += match.away_goals
    state.team_away_goals_against[match.away_team_id] += match.home_goals
    state.team_home_wins[match.home_team_id] += int(match.result == "H")
    state.team_home_draws[match.home_team_id] += int(match.result == "D")
    state.team_away_wins[match.away_team_id] += int(match.result == "A")
    state.team_away_draws[match.away_team_id] += int(match.result == "D")
    state.league_match_count[match.league] += 1
    state.league_draw_count[match.league] += int(match.result == "D")
    state.pi_ratings[match.home_team_id], state.pi_ratings[match.away_team_id] = update_pi_rating(
        state.pi_ratings[match.home_team_id],
        state.pi_ratings[match.away_team_id],
        match.home_goals,
        match.away_goals,
    )


def ordered_matches(db: Session, before: date | None = None) -> list[Match]:
    query = select(Match).order_by(Match.date.asc(), Match.id.asc())
    if before:
        query = query.where(Match.date < before)
    return list(db.scalars(query))


def load_training_injury_snapshots(db: Session) -> dict[tuple[int, date], TeamInjurySnapshot]:
    snapshots = db.scalars(select(TeamInjurySnapshot).where(TeamInjurySnapshot.source == "api-football"))
    return {(snapshot.team_id, snapshot.snapshot_date): snapshot for snapshot in snapshots}


def injury_values(
    snapshots: dict[tuple[int, date], TeamInjurySnapshot],
    team_id: int,
    target_date: date,
) -> tuple[float, int]:
    snapshot = snapshots.get((team_id, target_date))
    if snapshot is None:
        return 0.0, 0
    return float(snapshot.injury_penalty), int(snapshot.missing_players_count)


def latest_team_injury_snapshot(db: Session, team_id: int, target_date: date) -> TeamInjurySnapshot | None:
    return db.scalar(
        select(TeamInjurySnapshot)
        .where(
            TeamInjurySnapshot.source == "api-football",
            TeamInjurySnapshot.team_id == team_id,
            TeamInjurySnapshot.snapshot_date <= target_date,
        )
        .order_by(TeamInjurySnapshot.snapshot_date.desc(), TeamInjurySnapshot.id.desc())
        .limit(1)
    )


def build_training_rows(db: Session) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    state = initial_state()
    features: list[list[float]] = []
    targets: list[str] = []
    raw_rows: list[dict[str, Any]] = []
    has_clubelo = db.scalar(select(ExternalTeamRating.id).where(ExternalTeamRating.source == "clubelo").limit(1)) is not None
    team_names = {team.id: team.name for team in db.scalars(select(Team))}
    injury_snapshots = load_training_injury_snapshots(db)
    for match in ordered_matches(db):
        ensure_match_season(state, match)
        home_injury_penalty, home_missing_count = injury_values(injury_snapshots, match.home_team_id, match.date)
        away_injury_penalty, away_missing_count = injury_values(injury_snapshots, match.away_team_id, match.date)
        row = feature_dict_for_match(
            state,
            match.home_team_id,
            match.away_team_id,
            match.date,
            league=match.league,
            optional_news_impact_home=-home_injury_penalty,
            optional_news_impact_away=-away_injury_penalty,
            home_injury_penalty=home_injury_penalty,
            away_injury_penalty=away_injury_penalty,
            home_missing_players_count=home_missing_count,
            away_missing_players_count=away_missing_count,
        )
        if has_clubelo:
            from app.services.rating_service import clubelo_feature_values

            clubelo_features = clubelo_feature_values(
                db,
                team_names.get(match.home_team_id, ""),
                team_names.get(match.away_team_id, ""),
                match.date,
            )
            row.update({key: float(value) if value is not None else 0.0 for key, value in clubelo_features.items()})
            enrich_clubelo_derived_features(row)
        features.append([row[column] for column in FEATURE_COLUMNS])
        targets.append(match.result)
        raw_rows.append(
            row
            | {
                "target": match.result,
                "match_id": match.id,
                "match_date": match.date,
                "season": match.season,
                "league": match.league,
                "home_goals": match.home_goals,
                "away_goals": match.away_goals,
            }
        )
        apply_match_to_state(state, match)
    return np.asarray(features, dtype=float), np.asarray(targets), raw_rows


def rows_to_matrix(rows: list[dict[str, Any]], feature_columns: list[str]) -> np.ndarray:
    return np.asarray([[float(row.get(column, 0.0)) for column in feature_columns] for row in rows], dtype=float)


def build_state_until(db: Session, before: date | None = None) -> FeatureState:
    state = initial_state()
    for match in ordered_matches(db, before=before):
        apply_match_to_state(state, match)
    return state


def build_matchup_features(
    db: Session,
    home_team_id: int,
    away_team_id: int,
    match_date: date | None = None,
) -> dict[str, float]:
    target_date = match_date or date.today()
    state = build_state_until(db, before=target_date)
    home_injury = latest_team_injury_snapshot(db, home_team_id, target_date)
    away_injury = latest_team_injury_snapshot(db, away_team_id, target_date)
    if home_injury and (target_date - home_injury.snapshot_date).days > 10:
        home_injury = None
    if away_injury and (target_date - away_injury.snapshot_date).days > 10:
        away_injury = None
    home_injury_penalty = float(home_injury.injury_penalty) if home_injury else 0.0
    away_injury_penalty = float(away_injury.injury_penalty) if away_injury else 0.0
    row = feature_dict_for_match(
        state,
        home_team_id,
        away_team_id,
        target_date,
        optional_news_impact_home=-home_injury_penalty,
        optional_news_impact_away=-away_injury_penalty,
        home_injury_penalty=home_injury_penalty,
        away_injury_penalty=away_injury_penalty,
        home_missing_players_count=int(home_injury.missing_players_count) if home_injury else 0,
        away_missing_players_count=int(away_injury.missing_players_count) if away_injury else 0,
    )
    home = db.get(Team, home_team_id)
    away = db.get(Team, away_team_id)
    if home and away:
        from app.services.rating_service import clubelo_feature_values

        clubelo_features = clubelo_feature_values(db, home.name, away.name, target_date)
        row.update({key: float(value) if value is not None else 0.0 for key, value in clubelo_features.items()})
        enrich_clubelo_derived_features(row)
    return row


def recent_team_matches(db: Session, team_id: int, limit: int = 5) -> list[Match]:
    return list(
        db.scalars(
            select(Match)
            .where(or_(Match.home_team_id == team_id, Match.away_team_id == team_id))
            .order_by(Match.date.desc(), Match.id.desc())
            .limit(limit)
        )
    )

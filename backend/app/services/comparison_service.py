"""Comparison service for two selected teams."""

from __future__ import annotations

from datetime import date

from sqlalchemy.orm import Session

from app.ml.features import build_state_until, feature_dict_for_match
from app.models.team import Team
from app.schemas.compare import CompareResponse, H2HSummary, TeamFormSummary
from app.services.rating_service import clubelo_feature_values


def compare_teams(db: Session, home: Team, away: Team) -> CompareResponse:
    state = build_state_until(db)
    features = feature_dict_for_match(state, home.id, away.id, date.today())
    clubelo = clubelo_feature_values(db, home.name, away.name, date.today())
    return CompareResponse(
        home=TeamFormSummary(
            team_id=home.id,
            team_name=home.name,
            last5_points=features["home_last5_points"],
            last5_goals_for=features["home_last5_goals_for"],
            last5_goals_against=features["home_last5_goals_against"],
            win_rate_last5=features["home_win_rate_last5"],
            elo=features["elo_home"],
            clubelo_rating=clubelo["home_clubelo_rating"],
            clubelo_power_score=clubelo["home_clubelo_power_score"],
            rest_days=int(features["rest_days_home"]),
        ),
        away=TeamFormSummary(
            team_id=away.id,
            team_name=away.name,
            last5_points=features["away_last5_points"],
            last5_goals_for=features["away_last5_goals_for"],
            last5_goals_against=features["away_last5_goals_against"],
            win_rate_last5=features["away_win_rate_last5"],
            elo=features["elo_away"],
            clubelo_rating=clubelo["away_clubelo_rating"],
            clubelo_power_score=clubelo["away_clubelo_power_score"],
            rest_days=int(features["rest_days_away"]),
        ),
        h2h=H2HSummary(
            home_win_rate=features["h2h_home_win_rate"],
            draw_rate=features["h2h_draw_rate"],
            away_win_rate=features["h2h_away_win_rate"],
            matches=len(state.h2h[tuple(sorted((home.id, away.id)))]),
        ),
        league_position_diff=int(features["league_position_diff"]),
        clubelo_rating_diff=clubelo["clubelo_rating_diff"],
        clubelo_power_diff=clubelo["clubelo_power_diff"],
    )

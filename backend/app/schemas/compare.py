"""Team comparison schemas."""

from pydantic import BaseModel


class TeamFormSummary(BaseModel):
    team_id: int
    team_name: str
    last5_points: float
    last5_goals_for: float
    last5_goals_against: float
    win_rate_last5: float
    elo: float
    clubelo_rating: float | None = None
    clubelo_power_score: float | None = None
    rest_days: int | None


class H2HSummary(BaseModel):
    home_win_rate: float
    draw_rate: float
    away_win_rate: float
    matches: int


class CompareResponse(BaseModel):
    home: TeamFormSummary
    away: TeamFormSummary
    h2h: H2HSummary
    league_position_diff: int
    clubelo_rating_diff: float | None = None
    clubelo_power_diff: float | None = None

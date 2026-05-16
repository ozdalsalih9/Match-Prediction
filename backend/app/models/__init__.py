"""SQLAlchemy model registry."""

from app.models.advanced_metrics import (
    InjuryFetchLog,
    TeamAdvancedMatchMetric,
    TeamInjurySnapshot,
    TeamLineupSnapshot,
    TeamMarketValueSnapshot,
)
from app.models.match import Match, Standing, TeamForm
from app.models.model_run import ModelRun
from app.models.news import News
from app.models.prediction import Prediction
from app.models.team import Team
from app.models.external_rating import ExternalTeamRating

__all__ = [
    "Match",
    "ExternalTeamRating",
    "ModelRun",
    "News",
    "Prediction",
    "Standing",
    "InjuryFetchLog",
    "Team",
    "TeamAdvancedMatchMetric",
    "TeamForm",
    "TeamInjurySnapshot",
    "TeamLineupSnapshot",
    "TeamMarketValueSnapshot",
]

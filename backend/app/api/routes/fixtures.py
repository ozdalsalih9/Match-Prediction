"""External upcoming fixture endpoints."""

from datetime import date, timedelta

import httpx
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.errors import service_unavailable
from app.ml.features import build_state_until, enrich_clubelo_derived_features, feature_dict_for_match, latest_team_injury_snapshot
from app.models.team import Team
from app.schemas.fixture import FixtureListResponse, FixturePredictionItem, FixturePredictionListResponse
from app.services.fixture_service import upcoming_fixtures
from app.services.prediction_service import predict_match_summary_from_features
from app.services.rating_service import clubelo_feature_values

router = APIRouter(prefix="/fixtures", tags=["fixtures"])


@router.get("/upcoming", response_model=FixtureListResponse)
async def upcoming(
    date_from: date | None = None,
    days: int = Query(default=7, ge=1, le=14),
    competitions: str | None = None,
    db: Session = Depends(get_db),
) -> FixtureListResponse:
    try:
        return await upcoming_fixtures(db, date_from=date_from, days=days, competitions=competitions)
    except httpx.HTTPStatusError as exc:
        raise service_unavailable(f"Fixture provider yanit vermedi: HTTP {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise service_unavailable("Fixture provider baglantisi kurulamadi.") from exc


@router.get("/predictions", response_model=FixturePredictionListResponse)
async def upcoming_predictions(
    date_from: date | None = None,
    days: int = Query(default=7, ge=1, le=14),
    lookback_days: int = Query(default=3, ge=0, le=7),
    competitions: str | None = None,
    db: Session = Depends(get_db),
) -> FixturePredictionListResponse:
    effective_date_from = date_from or (date.today() - timedelta(days=lookback_days))
    effective_days = days + (0 if date_from else lookback_days)
    try:
        fixture_response = await upcoming_fixtures(
            db,
            date_from=effective_date_from,
            days=effective_days,
            competitions=competitions,
            statuses=("SCHEDULED", "FINISHED", "IN_PLAY", "PAUSED", "TIMED"),
        )
    except httpx.HTTPStatusError as exc:
        raise service_unavailable(f"Fixture provider yanit vermedi: HTTP {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise service_unavailable("Fixture provider baglantisi kurulamadi.") from exc

    feature_states_by_date = {}
    predictions: list[FixturePredictionItem] = []
    skipped = 0
    for fixture in fixture_response.fixtures:
        if not fixture.home.local_team_id or not fixture.away.local_team_id:
            skipped += 1
            predictions.append(FixturePredictionItem(fixture=fixture))
            continue

        home = db.get(Team, fixture.home.local_team_id)
        away = db.get(Team, fixture.away.local_team_id)
        if not home or not away:
            skipped += 1
            predictions.append(FixturePredictionItem(fixture=fixture))
            continue

        fixture_date = fixture.utc_date.date()
        feature_state = feature_states_by_date.setdefault(fixture_date, build_state_until(db, before=fixture_date))
        home_injury = latest_team_injury_snapshot(db, home.id, fixture_date)
        away_injury = latest_team_injury_snapshot(db, away.id, fixture_date)
        if home_injury and (fixture_date - home_injury.snapshot_date).days > 10:
            home_injury = None
        if away_injury and (fixture_date - away_injury.snapshot_date).days > 10:
            away_injury = None
        home_injury_penalty = float(home_injury.injury_penalty) if home_injury else 0.0
        away_injury_penalty = float(away_injury.injury_penalty) if away_injury else 0.0
        features = feature_dict_for_match(
            feature_state,
            home.id,
            away.id,
            fixture_date,
            league=fixture.competition,
            optional_news_impact_home=-home_injury_penalty,
            optional_news_impact_away=-away_injury_penalty,
            home_injury_penalty=home_injury_penalty,
            away_injury_penalty=away_injury_penalty,
            home_missing_players_count=int(home_injury.missing_players_count) if home_injury else 0,
            away_missing_players_count=int(away_injury.missing_players_count) if away_injury else 0,
        )
        features.update(
            {
                key: float(value) if value is not None else 0.0
                for key, value in clubelo_feature_values(db, home.name, away.name, fixture_date).items()
            }
        )
        enrich_clubelo_derived_features(features)
        prediction = predict_match_summary_from_features(db, home, away, features, match_date=fixture.utc_date.date())
        prediction_correct = (
            prediction.predicted_result == fixture.actual_result
            if fixture.actual_result in {"H", "D", "A"}
            else None
        )
        predictions.append(
            FixturePredictionItem(
                fixture=fixture,
                prediction=prediction,
                actual_result=fixture.actual_result,
                prediction_correct=prediction_correct,
            )
        )

    return FixturePredictionListResponse(
        provider=fixture_response.provider,
        token_configured=fixture_response.token_configured,
        message=fixture_response.message,
        predictions=predictions,
        skipped_fixtures=skipped,
    )

"""External ratings endpoints."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.services.rating_service import import_clubelo_by_date

router = APIRouter(prefix="/ratings", tags=["ratings"])


@router.get("/clubelo")
def clubelo_ratings(
    date_: date = Query(alias="date"),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    rows = import_clubelo_by_date(db, date_)
    return {
        "source": "clubelo",
        "date": date_.isoformat(),
        "count": len(rows),
        "ratings": [
            {
                "team_name": row.team_name,
                "normalized_team_name": row.normalized_team_name,
                "rating_date": row.rating_date.isoformat(),
                "raw_rating": row.raw_rating,
                "power_score_0_100": row.power_score_0_100,
                "rank": row.rank,
                "country": row.country,
            }
            for row in rows
        ],
    }

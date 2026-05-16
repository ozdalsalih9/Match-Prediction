from datetime import timezone

from app.services.fixture_service import _parse_football_data_match


def test_parse_finished_football_data_match_includes_actual_result() -> None:
    fixture = _parse_football_data_match(
        {
            "id": 42,
            "utcDate": "2026-05-16T18:00:00Z",
            "status": "FINISHED",
            "competition": {"name": "Premier League"},
            "homeTeam": {"name": "Home FC"},
            "awayTeam": {"name": "Away FC"},
            "score": {"fullTime": {"home": 2, "away": 1}},
        },
        {},
    )

    assert fixture.source_id == 42
    assert fixture.utc_date.tzinfo == timezone.utc
    assert fixture.home_score == 2
    assert fixture.away_score == 1
    assert fixture.actual_result == "H"

from pathlib import Path

from app.data.football_data_parser import parse_football_data_csv


def test_parse_football_data_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "matches.csv"
    csv_path.write_text(
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"
        "12/08/2023,Arsenal,Forest,2,1,H\n",
        encoding="utf-8",
    )

    rows = parse_football_data_csv(csv_path)

    assert len(rows) == 1
    assert rows[0].home_team == "Arsenal"
    assert rows[0].result == "H"


import pandas as pd

from app.ratings.clubelo import normalize_clubelo_to_power_score


def test_normalize_clubelo_to_power_score_adds_0_100_score() -> None:
    frame = pd.DataFrame({"Club": ["A", "B"], "Elo": [1500, 1700]})

    output = normalize_clubelo_to_power_score(frame)

    assert output.loc[0, "power_score_0_100"] == 0.0
    assert output.loc[1, "power_score_0_100"] == 100.0

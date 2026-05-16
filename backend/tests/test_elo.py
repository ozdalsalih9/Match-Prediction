from app.ml.elo import update_elo


def test_home_win_increases_home_elo() -> None:
    home, away = update_elo(1500.0, 1500.0, "H")

    assert home > 1500.0
    assert away < 1500.0


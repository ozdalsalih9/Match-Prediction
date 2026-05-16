"""Optional ClubElo integration.

ClubElo is used as a free external club power rating source. The app continues
to work when ClubElo is unavailable by falling back to local ratings/features.
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from urllib.parse import quote

import httpx
import pandas as pd

CLUBELO_BASE_URL = "http://api.clubelo.com"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "clubelo"


def _cache_path(cache_key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_key = cache_key.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"{safe_key}.csv"


def _read_csv_text(text: str) -> pd.DataFrame:
    return pd.read_csv(StringIO(text))


def _fetch_csv(url: str, cache_key: str) -> pd.DataFrame:
    path = _cache_path(cache_key)
    if path.exists():
        return pd.read_csv(path)
    try:
        response = httpx.get(url, timeout=12.0, follow_redirects=True)
        response.raise_for_status()
        path.write_text(response.text, encoding="utf-8")
        return _read_csv_text(response.text)
    except Exception:
        if path.exists():
            return pd.read_csv(path)
        raise


def fetch_clubelo_by_date(date: str) -> pd.DataFrame:
    """Fetch full ClubElo ranking for YYYY-MM-DD, using local cache when present."""
    return _fetch_csv(f"{CLUBELO_BASE_URL}/{date}", f"ranking_{date}")


def fetch_clubelo_team_history(team_name: str) -> pd.DataFrame:
    """Fetch one team's ClubElo history, using local cache when present."""
    encoded = quote(team_name.replace(" ", ""))
    return _fetch_csv(f"{CLUBELO_BASE_URL}/{encoded}", f"team_{encoded}")


def normalize_clubelo_to_power_score(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 0-100 power score normalized from ClubElo Elo values."""
    output = df.copy()
    elo_column = "Elo" if "Elo" in output.columns else "From"
    if elo_column not in output.columns:
        output["power_score_0_100"] = 0.0
        return output
    values = pd.to_numeric(output[elo_column], errors="coerce")
    minimum = values.min()
    maximum = values.max()
    if pd.isna(minimum) or pd.isna(maximum) or maximum == minimum:
        output["power_score_0_100"] = 50.0
    else:
        output["power_score_0_100"] = ((values - minimum) / (maximum - minimum) * 100.0).clip(0.0, 100.0)
    return output

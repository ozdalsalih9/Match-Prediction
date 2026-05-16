"""Team name normalization helpers."""

from __future__ import annotations

import re
import unicodedata


CANONICAL_TEAM_ALIASES = {
    "1 fc kaiserslautern": "Kaiserslautern",
    "1 fc nurnberg": "Nurnberg",
    "1 fc union berlin": "Union Berlin",
    "adana demirspor": "Ad. Demirspor",
    "afc bournemouth": "Bournemouth",
    "arsenal fc": "Arsenal",
    "atalanta bc": "Atalanta",
    "bayer 04 leverkusen": "Leverkusen",
    "bayern munchen": "Bayern Munich",
    "bayern munich": "Bayern Munich",
    "borussia dortmund": "Dortmund",
    "brighton hove albion fc": "Brighton & Hove Albion",
    "club atletico de madrid": "Ath Madrid",
    "crystal palace fc": "Crystal Palace",
    "fc bayern munchen": "Bayern Munich",
    "fc barcelona": "Barcelona",
    "fc internazionale milano": "Inter",
    "fc red bull salzburg": "Salzburg",
    "galatasaray sk": "Galatasaray",
    "hamburger sv": "Hamburg",
    "hull city afc": "Hull City",
    "istanbulspor as": "Istanbulspor",
    "juventus fc": "Juventus",
    "mke ankaragucu": "Ankaragucu",
    "olympique de marseille": "Olympique Marseille",
    "paris saint germain": "Paris SG",
    "paris saint germain fc": "Paris SG",
    "psv": "PSV Eindhoven",
    "real madrid cf": "Real Madrid",
    "sport lisboa e benfica": "Benfica",
    "tottenham hotspur fc": "Tottenham Hotspur",
    "villareal": "Villarreal",
    "villarreal cf": "Villarreal",
    "west ham united fc": "West Ham United",
}

PREFIXES_TO_DROP = (
    "AC ",
    "AFC ",
    "AS ",
    "CA ",
    "CD ",
    "EA ",
    "FC ",
    "FK ",
    "RC ",
    "SC ",
    "SD ",
    "SK ",
    "SS ",
    "SSC ",
    "SV ",
    "UC ",
    "UD ",
    "US ",
)

SUFFIXES_TO_DROP = (
    " AFC",
    " BC",
    " Calcio",
    " CF",
    " FC",
    " FK",
    " HSC",
    " SK",
)


def normalize_team_name(name: str) -> str:
    cleaned = unicodedata.normalize("NFKD", name.strip())
    ascii_name = cleaned.encode("ascii", "ignore").decode("ascii")
    ascii_name = ascii_name.lower()
    ascii_name = re.sub(r"[^a-z0-9]+", " ", ascii_name)
    return re.sub(r"\s+", " ", ascii_name).strip()


def canonical_team_name(name: str) -> str:
    """Map source-specific club aliases to the project's display name."""
    cleaned = re.sub(r"\s+\([A-Z]{2,4}\)$", "", name).strip()
    normalized = normalize_team_name(cleaned)
    if normalized in CANONICAL_TEAM_ALIASES:
        return CANONICAL_TEAM_ALIASES[normalized]

    canonical = cleaned
    if normalize_team_name(canonical) == "afc wimbledon":
        return "AFC Wimbledon"
    for prefix in PREFIXES_TO_DROP:
        if canonical.startswith(prefix) and len(canonical) > len(prefix) + 1:
            canonical = canonical[len(prefix) :]
            break
    for suffix in SUFFIXES_TO_DROP:
        if canonical.endswith(suffix) and len(canonical) > len(suffix) + 1:
            canonical = canonical[: -len(suffix)]
            break
    return canonical.strip()

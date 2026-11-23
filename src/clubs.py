"""Clean display names for the 12 clubs, and alphabetical sorting for names.

StatsBomb's team names are inconsistent ("VfL Wolfsburg WFC", "Köln",
"Duisburg WFC"). The app and the scouting reports (their fact sheets and
text) show these display names instead; only the database keeps the
StatsBomb names.
"""

import unicodedata

CLUB_NAMES = {
    "Bayern München W": "FC Bayern München",
    "Duisburg WFC": "MSV Duisburg",
    "Eintracht Frankfurt W": "Eintracht Frankfurt",
    "Hoffenheim W": "TSG Hoffenheim",
    "Köln": "1. FC Köln",
    "Nürnberg W": "1. FC Nürnberg",
    "RB Leipzig W": "RB Leipzig",
    "SC Freiburg": "SC Freiburg",
    "SGS Essen 19/68": "SGS Essen",
    "SV Werder Bremen": "SV Werder Bremen",
    "TSV Bayer 04 Leverkusen": "Bayer 04 Leverkusen",
    "VfL Wolfsburg WFC": "VfL Wolfsburg",
}


def club_name(team: str) -> str:
    """Return a club's display name (the StatsBomb name if it is not in the mapping).

    Arguments: team is a StatsBomb team name; spaces around it are ignored.
    """
    return CLUB_NAMES.get(team.strip(), team.strip())


def team_list(teams: str) -> list[str]:
    """Return the StatsBomb team names in a player's "A,B" teams string."""
    return [team.strip() for team in teams.split(",") if team.strip()]


def display_teams(teams: str) -> str:
    """Return a teams string for display: "VfL Wolfsburg WFC,Köln" becomes "VfL Wolfsburg / 1. FC Köln"."""
    return " / ".join(club_name(team) for team in team_list(teams))


def alphabetical_key(text: str) -> tuple[str, str]:
    """Return a sort key that ignores accents and case, so Ü sorts with U and č with c.

    ß counts as "ss" (via casefold). The original text breaks ties, so the
    order is stable.
    """
    plain = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    return plain.casefold(), text

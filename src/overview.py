"""Overview page logic: the meta line, the player search options and the compact watchlist table.

No Streamlit here; app/views/overview.py only lays these out.
"""

import sqlite3
from html import escape

import pandas as pd

from src.fit import DEFAULT_MIN_MINUTES

LEAGUE = "Frauen-Bundesliga"
SEASON = "2023/24"
DATA_SOURCE = "StatsBomb open data"
WATCHLIST_ROWS = 5  # the Overview shows the most recently added players; "See all (n)" opens the Watchlist page

# Columns of the compact watchlist table. "Watch" reuses the shortlist's star cell style (.tf-shortlist).
WATCHLIST_LAYOUT = ("Pos", "Player", "Club", "Minutes", "Watch")
WATCHLIST_WIDTHS = {"Pos": 10, "Player": 37, "Club": 33, "Minutes": 12, "Watch": 8}
assert set(WATCHLIST_WIDTHS) == set(WATCHLIST_LAYOUT) and sum(WATCHLIST_WIDTHS.values()) == 100


def scope_counts(conn: sqlite3.Connection, min_minutes: int = DEFAULT_MIN_MINUTES) -> dict[str, int]:
    """Return the number of players (at least min_minutes), clubs and matches in scouting.db."""
    return {
        "players": conn.execute("SELECT COUNT(*) FROM player_season_p90 WHERE minutes >= ?",
                                (min_minutes,)).fetchone()[0],
        "clubs": conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0],
        "matches": conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0],
    }


def meta_line(counts: dict[str, int]) -> str:
    """Return the one line under the title, e.g.
    "Frauen-Bundesliga · 2023/24 · 168 players · 12 clubs · 132 matches · StatsBomb open data"."""
    return " · ".join((LEAGUE, SEASON, f"{counts['players']} players", f"{counts['clubs']} clubs",
                       f"{counts['matches']} matches", DATA_SOURCE))


def search_options(players: pd.DataFrame) -> dict[int, str]:
    """Return {player_id: "Name (Club)"} for the search box, A-Z as in players (player_options), so
    typing matches both her name and her club."""
    return {int(pid): label for pid, label in zip(players["player_id"], players["label"])}


def recent_watched(entries: list[dict], count: int = WATCHLIST_ROWS) -> list[dict]:
    """Return the most recently added watched players first (entries are in the order added)."""
    return list(reversed(entries))[:count]


def watchlist_table_html(entries: list[dict], profile_href: str) -> str:
    """Return the compact watchlist table (styles: .tf-shortlist and .tf-chip.is-small in src/theme.py).

    One row per entry (card data from app/shared.watchlist_entries): the position chip (group code,
    full name as its tooltip), her name as a link to her profile (same tab), club, minutes and a
    filled ★ button (data-watch) that app/shared.shortlist_component turns into a toggle. Each row
    carries data-player-id and each cell data-col, so checks can read the table back.
    """
    from src.fit_finder import star_button_html
    from src.player_profile import POSITION_CODES

    widths = "".join(f'<col style="width:{WATCHLIST_WIDTHS[c]}%">' for c in WATCHLIST_LAYOUT)
    head = "".join(
        f'<th data-col="{c}"' + (' aria-label="Watchlist"' if c == "Watch" else "")
        + (' class="tf-num"' if c == "Minutes" else "") + f">{'' if c == 'Watch' else c}</th>"
        for c in WATCHLIST_LAYOUT
    )
    rows = []
    for entry in entries:
        player_id, group = entry["player_id"], entry["group"]
        name, club = escape(entry["name"]), escape(entry["clubs"])
        cells = {
            "Pos": (f'<span class="tf-chip is-small" title="{escape(group)}" aria-label="{escape(group)}">'
                    f"{POSITION_CODES[group]}</span>"),
            "Player": f'<a href="{escape(profile_href)}{player_id}" target="_self" title="{name}">{name}</a>',
            "Club": f'<span title="{club}">{club}</span>',
            "Minutes": f"{int(float(entry['minutes'])):,}",
            "Watch": star_button_html(player_id, entry["name"], True),
        }
        rows.append(f'<tr data-player-id="{player_id}">'
                    + "".join(f'<td data-col="{c}"' + (' class="tf-num"' if c == "Minutes" else "")
                              + f">{cells[c]}</td>" for c in WATCHLIST_LAYOUT)
                    + "</tr>")
    return (f'<div class="tf-table-wrap"><table class="tf-shortlist"><colgroup>{widths}</colgroup>'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")

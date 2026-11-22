"""Overview page logic: the band, the scouting briefs, the season leaders, "Did you know?", the player
search options and the compact watchlist.

No Streamlit here; app/views/overview.py only lays these out.
"""

import sqlite3
from html import escape

import numpy as np
import pandas as pd

from src.fit import DEFAULT_MIN_MINUTES

LEAGUE = "Frauen-Bundesliga"
SEASON = "2023/24"
DATA_SOURCE = "StatsBomb open data"
WATCHLIST_ROWS = 5  # the Overview shows the most recently added players; "See all (n)" opens the Watchlist page

# --- Band ---------------------------------------------------------------------------------
BAND_LABEL = f"{LEAGUE} · {SEASON}".upper()
HEADING = "Find the player who fits your system"
REQUEST_PLACEHOLDER = "Describe the player you need…"
EMPTY_REQUEST = "Type a short description of the player you need."
OFFLINE_LABEL = "Offline mode"
# "How it works": (Material icon, one line)
STEPS = (
    ("edit_note", "Describe the player"),
    ("leaderboard", "Code ranks every player in that position"),
    ("fact_check", "AI writes a fact-checked report"),
)


def scope_counts(conn: sqlite3.Connection, min_minutes: int = DEFAULT_MIN_MINUTES) -> dict[str, int]:
    """Return the number of players (at least min_minutes), clubs and matches in scouting.db.

    Arguments: conn is an open connection to data/scouting.db; min_minutes is the least season
    minutes a player needs to be included. Returns a dict with players, clubs and matches.
    """
    return {
        "players": conn.execute("SELECT COUNT(*) FROM player_season_p90 WHERE minutes >= ?",
                                (min_minutes,)).fetchone()[0],
        "clubs": conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0],
        "matches": conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0],
    }


def meta_line(counts: dict[str, int]) -> str:
    """Return the line under the heading, e.g. "168 players · 12 clubs · 132 matches · StatsBomb open data"
    (league and season are in the band's label above it).

    Arguments: counts is the dict from scope_counts.
    """
    return " · ".join((f"{counts['players']} players", f"{counts['clubs']} clubs", f"{counts['matches']} matches",
                       DATA_SOURCE))


def model_badge_text(has_key: bool, label: str) -> str:
    """Return the band's model status: "AI online · <model>" (model_status() label "provider · model"),
    or "Offline mode".

    Arguments: has_key is True when an API key is configured, and label the "provider · model" text
    from model_status().
    """
    return f"AI online · {label.split(' · ', 1)[-1]}" if has_key else OFFLINE_LABEL


def band_top_html(model_text: str, online: bool) -> str:
    """Return the band's first row: the league label on the left, the model status on the right.

    Arguments: model_text is the status text (from model_badge_text) and online whether the model is
    available. Returns the row as HTML.
    """
    return (f'<div class="tf-band-top"><span class="tf-band-label">{escape(BAND_LABEL)}</span>'
            f'<span class="tf-band-status{" is-online" if online else ""}">{escape(model_text)}</span></div>')


# --- Scouting briefs ------------------------------------------------------------------------
# Hand-built Fit finder profiles: a position group and Relative importance slider values (1-5), as if
# set by hand. Keys are ALLOWED_METRICS names; the order is the order shown on the card.
BRIEFS = (
    {"key": "pressing_striker", "title": "Pressing striker", "group": "Striker",
     "weights": {"npxg": 5, "pressures": 4, "np_shots": 3}},
    {"key": "ball_playing_cb", "title": "Ball-playing center back", "group": "Center Back",
     "weights": {"progressive_passes": 5, "pass_completion_pct": 4, "aerial_duels_won": 3}},
    {"key": "creative_winger", "title": "Creative winger", "group": "Attacking Midfield/Winger",
     "weights": {"xa": 5, "key_passes": 4, "successful_dribbles": 3}},
    {"key": "ball_winning_mid", "title": "Ball-winning midfielder", "group": "Defensive/Central Midfield",
     "weights": {"ball_recoveries": 5, "tackles_interceptions": 5, "pressures": 3}},
)


def brief(key: str) -> dict | None:
    """Return the brief with this key, or None.

    Arguments: key is a brief's key, such as "pressing_striker".
    """
    return next((b for b in BRIEFS if b["key"] == key), None)


def metric_dot(metric: str) -> str:
    """Return a metric's group-colour dot (.tf-dot), the pizza's colour for its metric group.

    Arguments: metric is a metric name. Returns the dot as HTML.
    """
    from src.fit_finder import METRIC_CATEGORIES
    from src.theme import METRIC_GROUP_COLORS

    category = next(c for c, metrics in METRIC_CATEGORIES.items() if metric in metrics)
    return f'<span class="tf-dot" style="background:{METRIC_GROUP_COLORS[category]["color"]}"></span>'


def brief_cards_html() -> str:
    """Return the four brief cards as a 2x2 grid of buttons (styles: .tf-brief in src/theme.py).

    Each card: the small position chip and the title, the weighted metrics (short names, group-colour
    dots), and a mini tactics board with the group's zone. data-brief carries the brief's key; the
    Overview's component turns a click into the Fit finder hand-off.
    """
    from src.fit_finder import SHORT_METRIC_NAMES
    from src.pitch import mini_pitch_svg
    from src.player_profile import POSITION_CODES

    cards = []
    for item in BRIEFS:
        group = escape(item["group"])
        metrics = "".join(f"<li>{metric_dot(m)}{escape(SHORT_METRIC_NAMES[m])}</li>" for m in item["weights"])
        cards.append(
            f'<button type="button" class="tf-brief" data-brief="{item["key"]}" '
            f'aria-label="Open the Fit finder with the {escape(item["title"])} brief">'
            f'<span class="tf-brief-text"><span class="tf-brief-head">'
            f'<span class="tf-chip is-small" title="{group}">{POSITION_CODES[item["group"]]}</span>'
            f'<span class="tf-brief-title">{escape(item["title"])}</span></span>'
            f'<ul class="tf-brief-metrics">{metrics}</ul></span>'
            f'{mini_pitch_svg(item["group"])}</button>'
        )
    return f'<div class="tf-briefs">{"".join(cards)}</div>'


# --- Season leaders ---------------------------------------------------------------------------
# One existing column each (no combined score), among the players with at least 600 minutes:
# (label, unit, player_season_p90 column, allowed metric for the group-colour dot or None, value format).
# No rank pill: a leader is #1 of the whole pool by definition.
LEADERS = (
    ("Goals", "season total", "goals", None, "{:.0f}"),
    ("Assists", "season total", "assists", None, "{:.0f}"),
    ("Pass accuracy", "season", "pass_completion_pct", "pass_completion_pct", "{:.1f}%"),
)


def season_leaders(conn: sqlite3.Connection, min_minutes: int = DEFAULT_MIN_MINUTES) -> list[dict]:
    """Return one leader per LEADERS entry: label, unit, metric (for the dot, or None), value (text),
    player_id, name, clubs and tied (another player shares the top value; the first of them by name is
    shown).

    Arguments: conn is an open connection to data/scouting.db; min_minutes is the least season
    minutes a player needs to be included.
    """
    from src.clubs import alphabetical_key, display_teams

    leaders = []
    for label, unit, column, metric, value_format in LEADERS:
        rows = conn.execute(f"SELECT player_id, player_name, teams, {column} "
                            "FROM player_season_p90 WHERE minutes >= ?", (min_minutes,)).fetchall()
        top = max(row[3] for row in rows)
        best = sorted((row for row in rows if row[3] == top), key=lambda row: alphabetical_key(row[1]))
        pid, name, teams, value = best[0]
        leaders.append({
            "label": label, "unit": unit, "metric": metric, "value": value_format.format(value),
            "player_id": int(pid), "name": name, "clubs": display_teams(teams), "tied": len(best) > 1,
        })
    return leaders


def leader_tiles_html(leaders: list[dict], profile_href: str) -> str:
    """Return the season leader tiles (styles: .tf-leader in src/theme.py): label and unit (a ranked metric
    with its group-colour dot), the value, "tied" when another player shares it, her name as a link to her
    profile and her club. No rank pill: the value is the top of the whole pool.

    Arguments: leaders is the list from season_leaders, and profile_href the link to the Player
    profile page (the player id is added to it).
    """
    tiles = []
    for leader in leaders:
        dot = metric_dot(leader["metric"]) if leader["metric"] else ""
        tied = '<span class="tf-leader-tied">tied</span>' if leader["tied"] else ""
        tiles.append(
            f'<div class="tf-leader" data-leader="{escape(leader["label"])}">'
            f'<div class="tf-leader-label">{dot}{escape(leader["label"])} · {escape(leader["unit"])}</div>'
            f'<div class="tf-leader-value">{leader["value"]}{tied}</div>'
            f'<a class="tf-leader-name" href="{escape(profile_href)}{leader["player_id"]}" target="_self">'
            f'{escape(leader["name"])}</a>'
            f'<div class="tf-leader-club">{escape(leader["clubs"])}</div></div>'
        )
    return f'<div class="tf-leaders">{"".join(tiles)}</div>'


# --- Did you know? ----------------------------------------------------------------------------
# Findings from docs/eda_findings.md; the numbers come from the same src/eda.py functions as
# eda_insights (and scripts/run_eda.py checks those).
FINDING_IDS = ("confounding", "pooling_hides_links", "threshold", "team_level")
FINDING_GROUP_NAMES = {"Attacking Midfield/Winger": "attacking midfielders", "Center Back": "center backs",
                       "Defensive/Central Midfield": "central midfielders", "Full Back/Wing Back": "full backs",
                       "Striker": "strikers"}


def _r(value: float) -> str:
    """Return a correlation with two decimals and a real minus sign."""
    return f"{value:.2f}".replace("-", "−")


def finding(conn: sqlite3.Connection, finding_id: str, min_minutes: int = DEFAULT_MIN_MINUTES) -> str:
    """Return one "Did you know?" finding (one or two sentences) with its numbers computed live.

    Arguments: conn is an open connection to data/scouting.db; finding_id is the finding to show
    ("confounding" or "pooling_hides_links"); min_minutes is the least season minutes a player needs
    to be included.
    """
    from src import eda

    if finding_id == "confounding":
        pooled, within = eda._pair_correlations(conn, "np_shots", "passes_completed", min_minutes)
        return (f"Across all players, those who shoot more complete fewer passes (r = {_r(pooled)}). Within each "
                f"position the link turns positive (r = {_r(within)}): strikers shoot more and pass less than "
                "center backs.")
    if finding_id == "pooling_hides_links":
        pooled, within = eda._pair_correlations(conn, "key_passes", "passes_into_final_third", min_minutes)
        stats = eda.descriptive_stats(conn, min_minutes=min_minutes)

        def leader(metric: str) -> str:
            rows = stats[stats["metric"] == metric]
            return FINDING_GROUP_NAMES[rows.loc[rows["median"].idxmax(), "position_group"]]

        return (f"Key passes and passes into the final third look unrelated across all players (r = {_r(pooled)}), "
                f"but go together within a position (r = {_r(within)}): {leader('passes_into_final_third')} "
                f"lead one, {leader('key_passes')} the other.")
    if finding_id == "threshold":
        cutoff = eda.COMPARISON_CUTOFF
        at_minimum = eda.reliability_at_minutes(conn, min_minutes)["mean_r_full"].iloc[0]
        at_cutoff = eda.reliability_at_minutes(conn, cutoff)["mean_r_full"].iloc[0]
        table = eda.minutes_threshold_table(conn, (min_minutes, cutoff))
        current, stricter = table.iloc[0], table.iloc[1]
        return (f"Metrics keep getting more dependable with more minutes: reliability is {at_minimum:.2f} at "
                f"{min_minutes} minutes and {at_cutoff:.2f} at {cutoff}. A {cutoff}-minute cutoff would drop "
                f"{current['total'] - stricter['total']} of {current['total']} players, including "
                f"{current[eda.STRIKER] - stricter[eda.STRIKER]} of {current[eda.STRIKER]} strikers, so the app "
                f"keeps {min_minutes} and marks the less dependable metrics.")
    if finding_id == "team_level":
        points = eda.team_level_correlations(conn).set_index("relationship").loc["npxg_difference vs points"]
        table = eda.team_season_table(conn).sort_values("npxg_difference", ignore_index=True)
        middle = table.iloc[eda.TEAM_EXTREMES:-eda.TEAM_EXTREMES]
        middle_r = float(np.corrcoef(middle["npxg_difference"], middle["points"])[0, 1])
        return (f"Across the {len(table)} clubs, npxG difference tracks points closely "
                f"(r = {_r(points['pearson_r'])}), but the extremes drive it: without the top two and bottom two "
                f"clubs, r falls to {_r(middle_r)}.")
    raise ValueError(f"unknown finding: {finding_id}")


# --- Player search and watchlist --------------------------------------------------------------
def search_options(players: pd.DataFrame) -> dict[int, str]:
    """Return {player_id: "Name (Club)"} for the search box, A-Z as in players (player_options), so
    typing matches both her name and her club."""
    return {int(pid): label for pid, label in zip(players["player_id"], players["label"])}


def recent_watched(entries: list[dict], count: int = WATCHLIST_ROWS) -> list[dict]:
    """Return the most recently added watched players first (entries are in the order added).

    Arguments: entries are the watched players' card data, and count how many to return.
    """
    return list(reversed(entries))[:count]


# Columns of the compact watchlist. "Watch" reuses the shortlist's star cell style (.tf-shortlist).
WATCHLIST_LAYOUT = ("Pos", "Player", "Watch")
# The chip and the star get fixed widths (the chip is 34 px plus cell padding), so they never clip in the
# narrow right column; the Player cell (name, club on a second line) takes the rest and wraps.
WATCHLIST_WIDTHS = {"Pos": "56px", "Player": "auto", "Watch": "36px"}
assert set(WATCHLIST_WIDTHS) == set(WATCHLIST_LAYOUT)


def watchlist_table_html(entries: list[dict], profile_href: str) -> str:
    """Return the compact watchlist (styles: .tf-shortlist and .tf-chip.is-small in src/theme.py).

    One row per entry (card data from app/shared.watchlist_entries): the position chip (group code,
    full name as its tooltip), her name as a link to her profile (same tab) with her club on a smaller
    second line (.tf-stack: the cell wraps, so neither is cut off), and a filled ★ button (data-watch)
    that app/shared.shortlist_component turns into a toggle. Each row carries data-player-id and each
    cell data-col, so checks can read the table back.

    Arguments: entries are the players to list (card data), and profile_href the link to the Player
    profile page (the player id is added to it).
    """
    from src.fit_finder import star_button_html
    from src.player_profile import POSITION_CODES

    widths = "".join(f'<col style="width:{WATCHLIST_WIDTHS[c]}">' for c in WATCHLIST_LAYOUT)
    head = "".join(f'<th data-col="{c}"' + (' aria-label="Watchlist"' if c == "Watch" else "")
                   + f">{'' if c == 'Watch' else c}</th>" for c in WATCHLIST_LAYOUT)
    rows = []
    for entry in entries:
        player_id, group = entry["player_id"], entry["group"]
        name, club = escape(entry["name"]), escape(entry["clubs"])
        cells = {
            "Pos": (f'<span class="tf-chip is-small" title="{escape(group)}" aria-label="{escape(group)}">'
                    f"{POSITION_CODES[group]}</span>"),
            "Player": (f'<a href="{escape(profile_href)}{player_id}" target="_self">{name}</a>'
                       f'<span class="tf-stack-sub">{club}</span>'),
            "Watch": star_button_html(player_id, entry["name"], True),
        }
        rows.append(f'<tr data-player-id="{player_id}">'
                    + "".join(f'<td data-col="{c}"' + (' class="tf-stack"' if c == "Player" else "")
                              + f">{cells[c]}</td>" for c in WATCHLIST_LAYOUT) + "</tr>")
    return (f'<div class="tf-table-wrap"><table class="tf-shortlist"><colgroup>{widths}</colgroup>'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")

"""Logic behind the Player Profile page, kept free of Streamlit.

One player's 14 metrics within her position group: the pizza chart, the
table under it, and an optional comparison with a second player from the
same group (radar and side-by-side table). Values, ranks, levels and
wording come from the same code as the Fit Finder and the reports:
percentiles from player_percentiles, ranks from src.report.rank_texts,
levels and texts from src.wording, metric groups from the explainer tabs.
"""

import html
import re
from urllib.parse import quote
import sqlite3

import pandas as pd
import plotly.graph_objects as go

from src.clubs import alphabetical_key, club_name, display_teams, team_list
from src.fit import ALLOWED_METRICS, GROUP_LABELS, METRIC_NAMES, OUTFIELD_GROUPS, SEASON_COLUMNS, strongest_first, weakest_first
from src.fit_finder import METRIC_CATEGORIES, SHORT_METRIC_NAMES
from src.report import SMALL_POOL, rank_texts
from src.wording import (
    LESS_DEPENDABLE_BADGE,
    LEVEL_BOUNDARIES,
    LEVELS,
    PROFILE_LESS_DEPENDABLE_CAPTION,
    format_value,
    level,
    small_group_caveat,
    two_clubs_caveat,
)

# The pizza's slice order: grouped like the explainer tabs, in tab order.
PIZZA_ORDER = tuple(metric for metrics in METRIC_CATEGORIES.values() for metric in metrics)
CATEGORY_OF = {metric: category for category, metrics in METRIC_CATEGORIES.items() for metric in metrics}
assert sorted(PIZZA_ORDER) == sorted(ALLOWED_METRICS), "the pizza shows every allowed metric once"
# Colours from the design system (src/theme.py METRIC_GROUP_COLORS and CHART; not
# imported, so this module stays free of Streamlit). One muted colour per metric
# group, and a lighter version of it for less dependable metrics.
CATEGORY_COLORS = {
    "Shooting": "#3D6280",
    "Creating chances": "#C0704A",
    "Passing": "#12808A",
    "Carrying": "#B7902F",
    "Defending": "#7A4E7E",
}
LESS_DEPENDABLE_COLORS = {
    "Shooting": "#A8B8C6",
    "Creating chances": "#E3BFAE",
    "Passing": "#94C6CA",
    "Carrying": "#DFCDA1",
    "Defending": "#C3AFC5",
}
assert tuple(CATEGORY_COLORS) == tuple(LESS_DEPENDABLE_COLORS) == tuple(METRIC_CATEGORIES)
# The two players in a comparison (and two clubs on the timeline): teal, then terracotta.
COMPARISON_COLORS = ("#12808A", "#C0704A")
RING_COLOR = "#5F6B6D"
RING_TEXT_COLOR = "#5F6B6D"
RELIABILITY_WORDS = {"high": "high", "moderate": "moderate", "low": LESS_DEPENDABLE_BADGE}
LESS_DEPENDABLE_CHART_CAPTION = PROFILE_LESS_DEPENDABLE_CAPTION
# The pizza has no labels on its rings (they would sit on the slices), so the caption names the levels.
PIZZA_CAPTION = (
    "Each slice shows the share of her position group she ranks above (longer is better). "
    f"The dotted rings split the group into thirds: inside the inner ring is {LEVELS[0]}, "
    f"between the rings {LEVELS[1]}, outside the outer ring {LEVELS[2]}."
)
RADAR_CAPTION = (
    "The shape depends on the order of the axes, so compare the two players axis by axis, not by area."
)
TABLE_COLUMNS = ("Metric", "Per 90 minutes", "Rank", "Level", "Reliability")
TABLE_START = ("Player", "Club", "Minutes", "Matches", "Goals", "Assists")
ORDINAL = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)


STEPS_HINT = "Type a player's name, or choose a position group to browse the list."
COMPARE_NOTE = "All clubs: the comparison is not limited by the club filter above."


def player_options(conn: sqlite3.Connection, group: str | None = None) -> pd.DataFrame:
    """Return the players with at least 600 minutes (optionally one group), A-Z by first name.

    Sorting ignores accents and case (Ü with U, č with c). Columns:
    player_id, name, teams (StatsBomb names, both after a mid-season move),
    clubs (display names, "A / B"), label ("First Last (Club)"),
    position_group, minutes, matches, goals, assists (the same season totals as the cards).
    """
    query = ("SELECT player_id, player_name, teams, position_group, minutes, matches, goals, assists "
             "FROM player_season_p90")
    params: tuple = ()
    if group is not None:
        query += " WHERE position_group = ?"
        params = (group,)
    table = pd.read_sql_query(query, conn, params=params)
    table = table.iloc[sorted(range(len(table)), key=lambda i: alphabetical_key(table["player_name"].iloc[i]))]
    table = table.reset_index(drop=True).rename(columns={"player_name": "name"})
    table["clubs"] = [display_teams(teams) for teams in table["teams"]]
    table["teams"] = [team_list(teams) for teams in table["teams"]]
    table["label"] = [f"{name} ({clubs})" for name, clubs in zip(table["name"], table["clubs"])]
    return table[["player_id", "name", "teams", "clubs", "label", "position_group", "minutes", "matches",
                  "goals", "assists"]]


def club_choices(conn: sqlite3.Connection) -> list[str]:
    """Return the StatsBomb names of all clubs, sorted A-Z by display name."""
    teams = [row[0] for row in conn.execute("SELECT team_name FROM teams")]
    return sorted(teams, key=lambda team: alphabetical_key(club_name(team)))


def selected_clubs(all_clubs: bool, clubs: list[str] | None) -> list[str] | None:
    """Return the clubs to filter by, or None for all clubs (all ticked, or no chip chosen)."""
    return None if all_clubs or not clubs else list(clubs)


def clubs_label(all_clubs: bool, clubs: list[str] | None) -> str:
    """Return the club filter's state: "All clubs", the club's name, or "3 clubs"."""
    chosen = selected_clubs(all_clubs, clubs)
    if chosen is None:
        return "All clubs"
    return club_name(chosen[0]) if len(chosen) == 1 else f"{len(chosen)} clubs"


def filter_players(options: pd.DataFrame, group: str, clubs: list[str] | None) -> pd.DataFrame:
    """Return the players in a group who played for any of the clubs (all clubs if None).

    A mid-season transfer matches if either of her clubs is selected.
    """
    rows = options[options["position_group"] == group]
    if clubs is not None:
        wanted = set(clubs)
        rows = rows[[bool(wanted & set(teams)) for teams in rows["teams"]]]
    return rows.reset_index(drop=True)


def clicked_player(table_ids: list[int], rows: list[int]) -> int | None:
    """Return the player in the clicked row of the start table, or None if nothing valid was clicked."""
    return table_ids[rows[0]] if rows and 0 <= rows[0] < len(table_ids) else None


def start_table(players: pd.DataFrame) -> pd.DataFrame:
    """Return the start-state table: Player, Club, Minutes, Matches, Goals, Assists, in the list's order.

    Goals and assists are whole numbers from player_season_p90, the same as on the cards, so the table
    can be sorted by them.
    """
    table = pd.DataFrame({
        "Player": list(players["name"]),
        "Club": list(players["clubs"]),
        "Minutes": [int(round(m)) for m in players["minutes"]],
        "Matches": [int(m) for m in players["matches"]],
        "Goals": [int(g) for g in players["goals"]],
        "Assists": [int(a) for a in players["assists"]],
    })
    return table[list(TABLE_START)]


def start_caption(count: int, group: str, all_clubs: bool, clubs: list[str] | None) -> str:
    """Return the line above the cards, e.g. "23 strikers · all clubs · click a card to open her profile"."""
    where = clubs_label(all_clubs, clubs)
    where = where[:1].lower() + where[1:] if where == "All clubs" else where
    return f"{count} {GROUP_LABELS[group]} · {where} · click a card to open her profile"


def no_players_message(group: str, all_clubs: bool, clubs: list[str] | None) -> str:
    """Return the message for a club filter that leaves no players in the group."""
    return (
        f"No {GROUP_LABELS[group]} with at least 600 minutes played for {clubs_label(all_clubs, clubs)}. "
        "Choose other clubs or tick \"Show players from all clubs\"."
    )


def comparison_options(options: pd.DataFrame, group: str, player_id: int) -> pd.DataFrame:
    """Return the players a comparison may use: same group, never the player herself."""
    same = options[(options["position_group"] == group) & (options["player_id"] != player_id)]
    return same.reset_index(drop=True)


def valid_choice(choice: int | None, options: pd.DataFrame) -> int | None:
    """Return the choice if it is still among the options, else None (so the page resets it)."""
    return choice if choice is not None and choice in set(options["player_id"]) else None


def load_profile(conn: sqlite3.Connection, player_id: int, tiers: dict[str, str]) -> dict | None:
    """Return one player's header and her 14 metrics in pizza order, or None if she is not in the pool.

    Each metric row: metric, name, short, category, percentile (0-1, the
    same value the fit score uses), value, unit, rank, level, reliability.
    """
    cursor = conn.execute("SELECT * FROM player_season_p90 WHERE player_id = ?", (player_id,))
    row = cursor.fetchone()
    if row is None:
        return None
    season = dict(zip((d[0] for d in cursor.description), row))
    cursor = conn.execute("SELECT * FROM player_percentiles WHERE player_id = ?", (player_id,))
    percentiles = dict(zip((d[0] for d in cursor.description), cursor.fetchone()))
    group = season["position_group"]
    pool = conn.execute(
        "SELECT COUNT(*) FROM player_season_p90 WHERE position_group = ?", (group,)
    ).fetchone()[0]
    ranks = rank_texts(conn, group)[player_id]
    metrics = []
    for metric in PIZZA_ORDER:
        column = SEASON_COLUMNS[metric]
        percentile = percentiles[f"{column}_pctl"]
        value, unit = format_value(metric, season[column])
        metrics.append({
            "metric": metric,
            "name": METRIC_NAMES[metric],
            "short": SHORT_METRIC_NAMES[metric],
            "category": CATEGORY_OF[metric],
            "percentile": percentile,
            "value": value,
            "unit": unit,
            "rank": ranks[metric],
            "level": level(percentile, pool),
            "reliability": tiers.get(metric, "moderate"),
        })
    teams = team_list(season["teams"])
    return {
        "player_id": player_id,
        "name": season["player_name"],
        "teams": teams,
        "clubs": [club_name(team) for team in teams],
        "position_group": group,
        "group_label": GROUP_LABELS[group],
        "pool_size": pool,
        "minutes": f"{season['minutes']:.0f}",
        "matches": f"{season['matches']}",
        "metrics": metrics,
        # Display-only season totals (not used by fit scores or reports).
        "totals": {
            "minutes": float(season["minutes"]),
            "goals": int(season["goals"]),
            "penalty_goals": int(season["penalty_goals"]),
            "assists": int(season["assists"]),
            "npxg": float(season["npxg"]),
        },
    }


GOALS_VS_NPXG_HELP = ("Non-penalty goals minus non-penalty expected goals. "
                      "Over one season this difference is largely luck.")


def goals_vs_npxg(totals: dict) -> float:
    """Return non-penalty goals minus npxG for the season (positive = more goals than expected)."""
    return totals["goals"] - totals["penalty_goals"] - totals["npxg"]


def season_numbers(profile: dict) -> list[tuple[str, str, str | None]]:
    """Return the stats row above the pizza as (label, value, help) tuples.

    Goals with penalty goals in brackets, assists, minutes per goal ("–"
    without a goal), goals per 90 and assists per 90 (two decimals) and non-penalty
    goals vs npxG (signed with a real minus sign, one decimal).
    """
    t = profile["totals"]
    per_goal = f"{t['minutes'] / t['goals']:.0f}" if t["goals"] else "–"
    difference = round(goals_vs_npxg(t), 1) + 0.0  # + 0.0 turns -0.0 into 0.0
    return [
        ("Goals (penalties)", f"{t['goals']} ({t['penalty_goals']})", None),
        ("Assists", f"{t['assists']}", None),
        ("Minutes per goal", per_goal, None),
        ("Goals per 90", f"{t['goals'] * 90 / t['minutes']:.2f}", None),
        ("Assists per 90", f"{t['assists'] * 90 / t['minutes']:.2f}", None),
        ("Goals vs npxG", f"{difference:+.1f}".replace("-", "\u2212"), GOALS_VS_NPXG_HELP),
    ]


def header_captions(profile: dict) -> list[str]:
    """Return the plain-language notes under the header: two clubs, small comparison group."""
    captions = []
    if len(profile["clubs"]) > 1:
        captions.append(two_clubs_caveat(profile["clubs"]))
    if profile["pool_size"] < SMALL_POOL:
        captions.append(small_group_caveat(profile["pool_size"], profile["group_label"]))
    return captions


def _shown_value(row: dict) -> str:
    return f"{row['value']} {row['unit']}"


def hover_text(row: dict) -> str:
    """Return the hover text for one metric: name, value, rank, level and reliability (no percentiles)."""
    return (
        f"<b>{row['name']}</b><br>{_shown_value(row)}<br>{row['rank']}<br>"
        f"{row['level'][:1].upper()}{row['level'][1:]}<br>Reliability: {RELIABILITY_WORDS[row['reliability']]}"
    )


RANK_POOL = re.compile(r" of \d+ .+$")


def table_rank(rank: str) -> str:
    """Return a rank for a table cell without its pool: "#1 of 23 strikers" -> "#1", "tied #3 of ..." -> "tied #3".

    Display only; the full rank (rank_texts) stays as it is for hovers and reports.
    """
    return RANK_POOL.sub("", rank)


def rank_caption(profile: dict) -> str:
    """Return the line above a rank table, e.g. "Ranks are out of 23 strikers"."""
    return f"Ranks are out of {profile['pool_size']} {profile['group_label']}"


def profile_table(profile: dict) -> pd.DataFrame:
    """Return the table under the pizza, in pizza order (ranks without their pool; see rank_caption)."""
    rows = [
        {
            "Metric": row["name"],
            "Per 90 minutes": row["value"],
            "Rank": table_rank(row["rank"]),
            "Level": row["level"],
            "Reliability": RELIABILITY_WORDS[row["reliability"]],
        }
        for row in profile["metrics"]
    ]
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


def comparison_table(first: dict, second: dict) -> pd.DataFrame:
    """Return the side-by-side table: metric, then per-90 value and rank for each player (ranks without their pool)."""
    rows = []
    for a, b in zip(first["metrics"], second["metrics"]):
        rows.append({
            "Metric": a["name"],
            f"{first['name']}: per 90 minutes": a["value"],
            f"{first['name']}: rank": table_rank(a["rank"]),
            f"{second['name']}: per 90 minutes": b["value"],
            f"{second['name']}: rank": table_rank(b["rank"]),
        })
    return pd.DataFrame(rows)


def _ring_traces(theta: list[str], labels: bool = True) -> list[go.Scatterpolar]:
    """Return the level boundary rings, with the level words between them if labels is True."""
    closed = theta + theta[:1]
    traces = [
        go.Scatterpolar(
            r=[boundary] * len(closed), theta=closed, mode="lines", hoverinfo="skip", showlegend=False,
            line={"color": RING_COLOR, "width": 1, "dash": "dot"},
        )
        for boundary in LEVEL_BOUNDARIES
    ]
    if not labels:
        return traces
    lower, upper = LEVEL_BOUNDARIES
    traces.append(
        go.Scatterpolar(
            r=[lower / 2, (lower + upper) / 2, (upper + 1) / 2], theta=[theta[0]] * 3, mode="text",
            text=list(LEVELS), textfont={"size": 10, "color": RING_TEXT_COLOR}, hoverinfo="skip", showlegend=False,
        )
    )
    return traces


def _polar_layout(figure: go.Figure, theta: list[str]) -> None:
    figure.update_layout(
        polar={
            "radialaxis": {"range": [0, 1], "showticklabels": False, "ticks": "", "showgrid": False,
                           "showline": False},
            "angularaxis": {"direction": "clockwise", "rotation": 90, "tickfont": {"size": 11},
                            "categoryorder": "array", "categoryarray": theta},
            "bgcolor": "rgba(0,0,0,0)",
        },
        legend={"orientation": "h", "y": -0.08, "x": 0.5, "xanchor": "center", "title": None},
        margin={"l": 40, "r": 40, "t": 30, "b": 30},
        height=520,
        paper_bgcolor="rgba(0,0,0,0)",
    )


def pizza_figure(profile: dict) -> go.Figure:
    """Return the pizza: one slice per metric, length = share of the group she ranks above."""
    rows = profile["metrics"]
    theta = [row["short"] for row in rows]
    figure = go.Figure()
    for category, color in CATEGORY_COLORS.items():
        members = [row for row in rows if row["category"] == category]
        figure.add_trace(
            go.Barpolar(
                r=[row["percentile"] for row in members],
                theta=[row["short"] for row in members],
                name=category,
                marker={
                    "color": [LESS_DEPENDABLE_COLORS[category] if row["reliability"] == "low" else color
                              for row in members],
                    "line": {"color": "white", "width": 2},
                },
                customdata=[hover_text(row) for row in members],
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
    for trace in _ring_traces(theta, labels=False):
        figure.add_trace(trace)
    _polar_layout(figure, theta)
    return figure


def radar_figure(first: dict, second: dict) -> go.Figure:
    """Return the comparison radar: two outlined, closed shapes on the pizza's axes and rings."""
    theta = [row["short"] for row in first["metrics"]]
    figure = go.Figure()
    for profile, color in zip((first, second), COMPARISON_COLORS):
        rows = profile["metrics"] + profile["metrics"][:1]
        figure.add_trace(
            go.Scatterpolar(
                r=[row["percentile"] for row in rows],
                theta=[row["short"] for row in rows],
                name=profile["name"],
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"color": color, "size": 6},
                fill="none",
                customdata=[hover_text(row) for row in rows],
                hovertemplate=f"<b>{profile['name']}</b><br>%{{customdata}}<extra></extra>",
            )
        )
    for trace in _ring_traces(theta):
        figure.add_trace(trace)
    _polar_layout(figure, theta)
    return figure


def text_problems(texts: list[str], allow_percent: bool) -> list[str]:
    """Return wording problems in texts shown to users: "%", "percentile" or an ordinal."""
    problems = []
    for text in texts:
        if "percentile" in text.lower():
            problems.append(f"mentions percentile: {text!r}")
        if ORDINAL.search(text):
            problems.append(f"ordinal: {text!r}")
        if "%" in text and not allow_percent:
            problems.append(f"'%' outside pass completion: {text!r}")
    return problems


# --- Landing cards ------------------------------------------------------------------
# Card rows in this order, each with its own accent (palette slots 1-5).
CARD_GROUPS = ("Striker", "Attacking Midfield/Winger", "Defensive/Central Midfield", "Full Back/Wing Back",
               "Center Back")
assert sorted(CARD_GROUPS) == sorted(OUTFIELD_GROUPS)
# Short, bracket-free skill names for the cards' strongest and weakest area.
CARD_METRIC_LABELS = {
    "npxg": "Expected goals",
    "np_shots": "Shots",
    "xa": "Expected assists",
    "key_passes": "Key passes",
    "passes_completed": "Passes completed",
    "pass_completion_pct": "Pass accuracy",
    "progressive_passes": "Progressive passes",
    "passes_into_final_third": "Passes into final third",
    "progressive_carries": "Progressive carries",
    "successful_dribbles": "Dribbles",
    "pressures": "Pressures",
    "ball_recoveries": "Ball recoveries",
    "tackles_interceptions": "Tackles + interceptions",
    "aerial_duels_won": "Aerial duels won",
}
assert set(CARD_METRIC_LABELS) == set(ALLOWED_METRICS), "every metric needs a card label"
def _flag(code: str) -> str:
    """Return the flag emoji for an ISO 3166 two-letter code (regional indicator letters)."""
    return "".join(chr(0x1F1E6 + ord(letter) - ord("A")) for letter in code.upper())


# Flag emoji per country name as stored in players.country. England, Scotland and
# Wales use their own subdivision flags; a country missing here is shown without a flag.
COUNTRY_FLAGS = {
    "Austria": _flag("AT"),
    "Belgium": _flag("BE"),
    "Denmark": _flag("DK"),
    "England": "\U0001F3F4\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F",
    "Germany": _flag("DE"),
    "Hungary": _flag("HU"),
    "Iceland": _flag("IS"),
    "Israel": _flag("IL"),
    "Kosovo": _flag("XK"),
    "Montenegro": _flag("ME"),
    "Netherlands": _flag("NL"),
    "Norway": _flag("NO"),
    "Poland": _flag("PL"),
    "Scotland": "\U0001F3F4\U000E0067\U000E0062\U000E0073\U000E0063\U000E0074\U000E007F",
    "Serbia": _flag("RS"),
    "Slovenia": _flag("SI"),
    "Spain": _flag("ES"),
    "Sweden": _flag("SE"),
    "Switzerland": _flag("CH"),
    "Turkey": _flag("TR"),
    "United States of America": _flag("US"),
    "Wales": "\U0001F3F4\U000E0067\U000E0062\U000E0077\U000E006C\U000E0073\U000E007F",
}


# Shorter display names for countries whose stored name is long.
COUNTRY_NAMES = {"United States of America": "USA"}


def nationality_text(country: str) -> str:
    """Return the nationality with its flag, e.g. "🇩🇪 Germany" or "🇺🇸 USA" (just the name if no flag)."""
    flag = COUNTRY_FLAGS.get(country)
    name = COUNTRY_NAMES.get(country, country)
    return f"{flag} {name}" if flag and name else name


GROUP_HEADINGS = {
    "Striker": "Strikers",
    "Attacking Midfield/Winger": "Attacking midfielders and wingers",
    "Defensive/Central Midfield": "Defensive and central midfielders",
    "Full Back/Wing Back": "Full backs and wing backs",
    "Center Back": "Center backs",
}


def season_matches_per_club(conn: sqlite3.Connection) -> int:
    """Return how many league matches a club plays in the season (22 in the Frauen-Bundesliga 2023/24),
    from the matches table: the most matches any club played."""
    row = conn.execute(
        """
        SELECT MAX(n) FROM (
            SELECT team, COUNT(*) AS n FROM (
                SELECT home_team_id AS team FROM matches UNION ALL SELECT away_team_id FROM matches
            ) GROUP BY team
        )
        """
    ).fetchone()
    return int(row[0] or 0)


def minutes_share(minutes: float, club_matches: int) -> float:
    """Return her minutes as a share of one club's full season (club_matches x 90), capped at 1."""
    possible = club_matches * 90
    return min(1.0, max(0.0, float(minutes) / possible)) if possible else 0.0


def card_rows(conn: sqlite3.Connection, players: pd.DataFrame) -> dict[str, list[dict]]:
    """Return the landing cards per group (in CARD_GROUPS order, A-Z as in players).

    Each card: player_id, name, initials, clubs, group, minutes, matches,
    nationality, goals and assists (player_season_p90), minutes_share (her
    minutes over one club's full season, for the card's bar), and the card
    labels of her strongest and weakest areas, chosen with the same rule as
    the reports' first strongest and weakest area (src.fit.strongest_first /
    weakest_first).
    """
    countries = dict(conn.execute("SELECT player_id, country FROM players").fetchall())
    counts = {int(pid): (int(goals), int(assists)) for pid, goals, assists in
              conn.execute("SELECT player_id, goals, assists FROM player_season_p90").fetchall()}
    club_matches = season_matches_per_club(conn)
    percentiles = pd.read_sql_query("SELECT * FROM player_percentiles", conn).set_index("player_id")
    rows: dict[str, list[dict]] = {group: [] for group in CARD_GROUPS}
    for player in players.itertuples(index=False):
        pid, group = int(player.player_id), player.position_group
        percentile_of = {m: percentiles.at[pid, f"{SEASON_COLUMNS[m]}_pctl"] for m in ALLOWED_METRICS}

        parts = player.name.split()
        rows[group].append({
            "player_id": pid,
            "name": player.name,
            "initials": (parts[0][:1] + (parts[-1][:1] if len(parts) > 1 else "")).upper(),
            "clubs": player.clubs,
            "group": group,
            "minutes": f"{player.minutes:.0f}",
            "matches": f"{int(player.matches)}",
            "nationality": nationality_text(countries.get(pid) or ""),
            "country": COUNTRY_NAMES.get(countries.get(pid) or "", countries.get(pid) or ""),
            "goals": counts.get(pid, (0, 0))[0],
            "assists": counts.get(pid, (0, 0))[1],
            "minutes_share": minutes_share(player.minutes, club_matches),
            "strongest": CARD_METRIC_LABELS[strongest_first(percentile_of)[0]],
            "weakest": CARD_METRIC_LABELS[weakest_first(percentile_of)[0]],
        })
    return {group: cards for group, cards in rows.items() if cards}


CARD_GAP = 14
# Card colours from the design system (src/theme.py; not imported at module level, so this module stays
# free of Streamlit). The pills use theme.level_badge, imported where the card is built.
CARD_HEAD = "#0E3B43"      # deep teal header
CARD_HEAD_TEXT = "#9FCFD3"  # light teal: club, nationality and the star on the header
CARD_CSS = """
<style>
.pp-row-title { margin: 1.2rem 0 0.2rem; font-weight: 600; font-size: 1.05rem; }
.pp-row-title span { font-weight: 400; opacity: 0.65; margin-left: 0.45rem; font-size: 0.92rem; }
/* The row scrolls sideways (no fade-out at the edge: the cut-off last card shows there is more);
   the padding leaves room for the hover shadow. */
.pp-row { display: flex; align-items: stretch; gap: 14px; overflow-x: auto; overflow-y: hidden;
          scroll-snap-type: x proximity; padding: 10px 6px 14px 4px;
          scrollbar-width: thin; scrollbar-color: rgba(128, 128, 128, 0.55) transparent; }
.pp-row::-webkit-scrollbar { height: 8px; }
.pp-row::-webkit-scrollbar-thumb { background: rgba(128, 128, 128, 0.55); border-radius: 4px; }
.pp-row::-webkit-scrollbar-track { background: rgba(128, 128, 128, 0.12); border-radius: 4px; }
.pp-card { flex: 0 0 calc((100% - 3 * 14px) / 3.5); min-width: 220px; max-width: 320px; box-sizing: border-box;
           position: relative; scroll-snap-align: start; display: flex; flex-direction: column; overflow: hidden;
           border-radius: 12px; border: 1px solid #DCE3E1; background: #FFFFFF;
           text-decoration: none !important; color: inherit !important; cursor: pointer;
           transition: transform 120ms ease, box-shadow 120ms ease, border-color 120ms ease; }
.pp-card:last-child { margin-right: 48px; }
/* Wrapping grid (Watchlist page): same cards, no sideways scrolling. */
.pp-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; padding: 6px 0 14px; }
.pp-grid .pp-card { flex: none; min-width: 0; max-width: none; }
.pp-grid .pp-card:last-child { margin-right: 0; }
/* A single card in a column (Similar players): no link over it, so it does not react to hover. */
.pp-card.is-static { flex: none; min-width: 0; max-width: none; cursor: default; }
.pp-card.is-static:last-child { margin-right: 0; }
.pp-card:not(.is-static):hover { transform: translateY(-3px); border-color: #12808A;
                                 box-shadow: 0 5px 14px rgba(14, 59, 67, 0.12); }
/* The whole card opens the profile: a link stretched over it. The star sits above that link. */
.pp-open { position: absolute; inset: 0; z-index: 1; border-radius: 12px; }
/* Header: deep teal block with the name, "club · nationality" and the star */
/* min-height fits the name on one line plus two lines of "club · nationality" (padding + 15px x 1.3 +
   gap + 2 x 12px x 1.35), or a long name on two lines plus one club line, whichever is taller; so
   single-club cards get the same header height as cards with a wrapped club line or a wrapped name,
   and the bodies (and the Similar players buttons) line up. */
.pp-head { background: CARD_HEAD; padding: 12px 14px 11px; display: flex; flex-direction: column; gap: 3px;
           box-sizing: border-box;
           min-height: max(calc(12px + 11px + 15px * 1.3 + 3px + 2 * 12px * 1.35),
                           calc(12px + 11px + 2 * 15px * 1.3 + 3px + 12px * 1.35)); }
/* Similar players: three lines reserved for "Closest on: …", so the buttons under the cards line up. */
[class*="st-key-similar_"] [data-testid="stCaptionContainer"] p { min-height: 3lh; }
.pp-card.has-star .pp-head { padding-right: 44px; }
.pp-name { color: #FFFFFF; font-family: Manrope, Inter, sans-serif; font-weight: 700; font-size: 15px;
           line-height: 1.3; overflow-wrap: anywhere; }
.pp-sub { color: CARD_HEAD_TEXT; font-size: 12px; line-height: 1.35; overflow-wrap: anywhere; }
.pp-nat { white-space: nowrap; }
.pp-watch { position: absolute; top: 8px; right: 8px; z-index: 2; width: 30px; height: 30px; border-radius: 50%;
            display: flex; align-items: center; justify-content: center; font-size: 19px; line-height: 1;
            color: CARD_HEAD_TEXT !important; text-decoration: none !important;
            transition: background 120ms ease, color 120ms ease; }
.pp-watch:hover { background: rgba(255, 255, 255, 0.12); color: #FFFFFF !important; }
/* Body: goals and assists, minutes and matches with the minutes bar, strongest and weakest pills */
.pp-body { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 10px; flex: 1 1 auto; }
.pp-stats { display: flex; gap: 28px; }
.pp-stat { display: flex; flex-direction: column; }
.pp-stat b { font-family: Manrope, Inter, sans-serif; font-weight: 700; font-size: 18px; line-height: 1.15;
             color: #0E3B43; font-variant-numeric: tabular-nums; }
.pp-stat span, .pp-time { font-size: 12px; color: #5F6B6D; }
.pp-time { display: flex; justify-content: space-between; font-variant-numeric: tabular-nums; margin-bottom: 4px; }
.pp-bar { height: 4px; border-radius: 2px; background: #E5ECEA; overflow: hidden; }
.pp-bar span { display: block; height: 100%; background: #12808A; border-radius: 2px; }
.pp-areas { display: flex; flex-direction: column; align-items: flex-start; gap: 6px; }
.pp-areas .tf-badge { max-width: 100%; overflow: hidden; text-overflow: ellipsis; }
</style>
""".replace("CARD_HEAD_TEXT", CARD_HEAD_TEXT).replace("CARD_HEAD", CARD_HEAD)

STAR_ON, STAR_OFF = "★", "☆"  # the same characters as the shortlist (the design system's one emoji exception)
PROFILE_HREF = "player_profile?player="  # the Player Profile page, from any other page


def _card_html(card: dict, watched: bool = False, back_query: str = "", profile_href: str | None = "?player=",
               star: bool = True) -> str:
    """One player card: a deep teal header (name; "club · nationality"; the watchlist star) and a white
    body (goals and assists, minutes and matches with a minutes bar, strongest and weakest area as
    level pills).

    The whole card opens profile_href + <id> (no link when profile_href is None); the star links to
    ?watch=<id> plus back_query (the list's filters, so they survive the reload). star=False leaves it out.
    """
    from src.theme import level_badge

    e = html.escape
    pid, name = card["player_id"], e(card["name"])
    link = (f'<a class="pp-open" href="{profile_href}{pid}" target="_self" '
            f'aria-label="Open the profile of {name}"></a>') if profile_href is not None else ""
    action = "Remove from your watchlist" if watched else "Add to your watchlist"
    watch = (f'<a class="pp-watch{" is-on" if watched else ""}" href="?watch={pid}{e(back_query)}" '
             f'target="_self" title="{action}" aria-label="{action}: {name}">{STAR_ON if watched else STAR_OFF}</a>'
             if star else "")
    # Club names wrap; the flag and the country stay together on one line.
    sub = " · ".join(part for part in (e(card["clubs"]),
                                       f'<span class="pp-nat">{e(card["nationality"])}</span>' if card["nationality"]
                                       else "") if part)
    minutes = int(float(card["minutes"]))
    matches = int(card["matches"])
    classes = "pp-card" + (" has-star" if star else "") + ("" if profile_href is not None else " is-static")
    return (
        f'<div class="{classes}">{link}{watch}'
        f'<div class="pp-head"><div class="pp-name">{name}</div><div class="pp-sub">{sub}</div></div>'
        '<div class="pp-body">'
        f'<div class="pp-stats"><div class="pp-stat"><b>{int(card["goals"])}</b><span>goals</span></div>'
        f'<div class="pp-stat"><b>{int(card["assists"])}</b><span>assists</span></div></div>'
        f'<div><div class="pp-time"><span>{minutes:,} min</span><span>{matches} match{"" if matches == 1 else "es"}</span></div>'
        f'<div class="pp-bar" title="{card["minutes_share"]:.0%} of a full season\'s minutes">'
        f'<span style="width:{card["minutes_share"] * 100:.1f}%"></span></div></div>'
        f'<div class="pp-areas" aria-label="Strongest and weakest area">'
        f'{level_badge("above", card["strongest"], icon="up")}{level_badge("below", card["weakest"], icon="down")}'
        "</div></div></div>"
    )


def similar_card_html(card: dict) -> str:
    """One card for Similar players: the same card without the stretched link and the star (the
    "Open profile" and "Compare" buttons under it do that job, in the same session)."""
    return CARD_CSS + _card_html(card, profile_href=None, star=False)


def cards_html(rows: dict[str, list[dict]], watched: frozenset[int] = frozenset(), back_query: str = "") -> str:
    """Return the landing card rows as HTML: one horizontally scrolling row per group.

    Every card has a star in its corner (filled when she is watched) that links to ?watch=<id>;
    back_query (e.g. "&group=Striker") is added to that link so the list's filters come back after it.
    """
    parts = [CARD_CSS]
    for group, cards in rows.items():
        parts.append(f'<div class="pp-row-title">{html.escape(GROUP_HEADINGS[group])}'
                     f'<span>{len(cards)} player{"s" if len(cards) != 1 else ""}</span></div>')
        parts.append('<div class="pp-row">' + "".join(_card_html(card, card["player_id"] in watched, back_query)
                                                      for card in cards) + "</div>")
    return "".join(parts)


def cards_grid_html(cards: list[dict], watched: frozenset[int] = frozenset()) -> str:
    """Return cards as a wrapping grid (the Watchlist page), in the given order.

    Same card as the Player Profile landing view; each card opens her Player Profile page and the
    star links to ?watch=<id> on the current page.
    """
    return (CARD_CSS + '<div class="pp-grid">'
            + "".join(_card_html(card, card["player_id"] in watched, profile_href=PROFILE_HREF) for card in cards)
            + "</div>")


def player_from_query(value, players: pd.DataFrame) -> int | None:
    """Return the player id from a ?player=<id> link if it is a known player, else None."""
    try:
        player_id = int(str(value))
    except (TypeError, ValueError):
        return None
    return player_id if player_id in set(players["player_id"]) else None


# --- Similar players ------------------------------------------------------------------
SIMILAR_COUNT = 5
SIMILAR_CAPTION = (
    "Similarity is based on how close their ranks are across all 14 metrics within the position group."
)


def similar_players(conn: sqlite3.Connection, player_id: int, count: int = SIMILAR_COUNT) -> list[dict]:
    """Return the players in her position group whose 14-metric profiles are closest to hers.

    Distance = the straight-line (Euclidean) distance between their 14
    percentile values (the same values as the pizza and the fit score), all
    metrics weighted equally; most similar first, ties by name. Each entry:
    player_id, name, clubs, nationality (with flag) and the card labels of
    the two metrics where the two players are closest. No distance is shown.
    """
    group_row = conn.execute("SELECT position_group FROM player_season_p90 WHERE player_id = ?",
                             (player_id,)).fetchone()
    if group_row is None:
        return []
    group = group_row[0]
    columns = [f"{SEASON_COLUMNS[m]}_pctl" for m in ALLOWED_METRICS]
    table = pd.read_sql_query(
        f"SELECT player_id, {', '.join(columns)} FROM player_percentiles WHERE position_group = ?",
        conn, params=(group,)).set_index("player_id")
    hers = table.loc[player_id, columns].to_numpy(dtype=float)
    others = table.drop(index=player_id)
    distance = ((others[columns].to_numpy(dtype=float) - hers) ** 2).sum(axis=1) ** 0.5
    options = player_options(conn, group).set_index("player_id")
    countries = dict(conn.execute("SELECT player_id, country FROM players").fetchall())
    ranked = sorted(zip(others.index, distance), key=lambda item: (item[1], alphabetical_key(options.at[item[0], "name"])))
    result = []
    for other_id, _ in ranked[:count]:
        gaps = sorted(ALLOWED_METRICS, key=lambda m: (abs(table.at[other_id, f"{SEASON_COLUMNS[m]}_pctl"]
                                                          - table.at[player_id, f"{SEASON_COLUMNS[m]}_pctl"]),
                                                      ALLOWED_METRICS.index(m)))
        result.append({
            "player_id": int(other_id),
            "name": options.at[other_id, "name"],
            "clubs": options.at[other_id, "clubs"],
            "nationality": nationality_text(countries.get(int(other_id)) or ""),
            "closest": [CARD_METRIC_LABELS[m] for m in gaps[:2]],
        })
    return result


# --- Availability ---------------------------------------------------------------------
TRANSFER_WINDOW_NOTE = (
    "After a mid-season move, each club counts only its matches from her first to her last appearance "
    "for it, since the data has no transfer dates."
)


def _club_matches(conn: sqlite3.Connection, team_id: int) -> list[tuple]:
    """Return (match_id, date, matchday, home, opponent, match length in minutes) for a club's season, by date."""
    rows = conn.execute(
        """
        SELECT m.match_id, m.match_date, m.match_week, m.match_minutes, m.home_team_id = ?,
               CASE WHEN m.home_team_id = ? THEN away.team_name ELSE home.team_name END
        FROM matches AS m
        JOIN teams AS home ON home.team_id = m.home_team_id
        JOIN teams AS away ON away.team_id = m.away_team_id
        WHERE m.home_team_id = ? OR m.away_team_id = ?
        ORDER BY m.match_date
        """,
        (team_id, team_id, team_id, team_id),
    ).fetchall()
    return [(match_id, date, week, bool(home), club_name(opponent), length)
            for match_id, date, week, length, home, opponent in rows]


def club_spells(conn: sqlite3.Connection, player_id: int) -> list[dict]:
    """Return her season per club, in date order, with the club matches that count for availability.

    With one club, every club match counts. After a mid-season move (two
    clubs), a club's matches count from her first to her last appearance
    for that club. Each spell: team_id, club, matches (list of
    (match_id, date, matchday, opponent, home, minutes or None)),
    appearances, minutes, possible, share and contributions ({match_id:
    (goals, assists)} for the matches where she scored or assisted). Possible minutes are the
    actual length of those matches, stoppage time included, as her minutes
    are; a flat 90 per match would put full-time players above 100%.
    """
    played = conn.execute(
        """
        SELECT pm.team_id, pm.match_id, pm.minutes, m.match_date, pm.goals, pm.assists
        FROM player_match AS pm JOIN matches AS m ON m.match_id = pm.match_id
        WHERE pm.player_id = ?
        """,
        (player_id,),
    ).fetchall()
    names = dict(conn.execute("SELECT team_id, team_name FROM teams").fetchall())
    by_team: dict[int, dict[int, float]] = {}
    dates: dict[int, list[str]] = {}
    contributions: dict[int, tuple[int, int]] = {}
    for team_id, match_id, minutes, date, goals, assists in played:
        by_team.setdefault(team_id, {})[match_id] = minutes
        dates.setdefault(team_id, []).append(date)
        if goals or assists:
            contributions[match_id] = (int(goals), int(assists))
    transfer = len(by_team) > 1
    spells = []
    for team_id in sorted(by_team, key=lambda team: min(dates[team])):
        first, last = min(dates[team_id]), max(dates[team_id])
        counted = [row for row in _club_matches(conn, team_id) if not transfer or first <= row[1] <= last]
        matches = [(match_id, date, week, opponent, home, by_team[team_id].get(match_id))
                   for match_id, date, week, home, opponent, _ in counted]
        minutes = sum(by_team[team_id].values())
        possible = sum(length for *_, length in counted)
        spells.append({
            "team_id": team_id,
            "club": club_name(names[team_id]),
            "matches": matches,
            "appearances": len(by_team[team_id]),
            "minutes": minutes,
            "possible": possible,
            "share": minutes / possible if possible else 0.0,
            "contributions": {mid: contributions[mid] for mid in by_team[team_id] if mid in contributions},
        })
    return spells


def availability_lines(spells: list[dict]) -> list[str]:
    """Return the availability lines for the profile header (appearances only; starts are not stored)."""
    if len(spells) == 1:
        spell = spells[0]
        return [
            f"Played {spell['share']:.0%} of her club's possible minutes · "
            f"{spell['appearances']} appearances of {len(spell['matches'])} club matches"
        ]
    return [
        f"{spell['club']}: played {spell['share']:.0%} of the possible minutes · "
        f"{spell['appearances']} appearances of {len(spell['matches'])} club matches while she was there"
        for spell in spells
    ]


# --- Season timeline --------------------------------------------------------------------
# Colour from the design system (src/theme.py CHART["dark"]): average line and goal/assist dots.
TIMELINE_DARK = "#0E3B43"
MARKER_STEP = 7      # minutes between stacked goal/assist dots (y-axis units)
MARKER_SIZE = 8
SEASON_CAPTION = "Bars are her minutes in each club match; the legend explains the markers."
AVERAGE_LEGEND = "Average minutes (matches played)"


def _match_date(date: str) -> str:
    year, month, day = date.split("-")
    months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    return f"{int(day)} {months[int(month) - 1]} {year}"


def average_minutes(spells: list[dict]) -> float | None:
    """Return her average minutes in the club matches she played (all clubs), or None if she played none."""
    played = [m[5] for spell in spells for m in spell["matches"] if m[5] is not None]
    return sum(played) / len(played) if played else None


def contribution_markers(spells: list[dict]) -> list[dict]:
    """Return one dot per goal and per assist: matchday, height, kind ("goal" or "assist") and match.

    Dots stack upwards from just above the bar, goals first, then assists.
    """
    markers = []
    for spell in spells:
        for match in spell["matches"]:
            goals, assists = spell["contributions"].get(match[0], (0, 0))
            minutes = match[5] or 0
            kinds = ["goal"] * goals + ["assist"] * assists
            for index, kind in enumerate(kinds):
                markers.append({"matchday": match[2], "y": minutes + MARKER_STEP * (index + 1),
                                "kind": kind, "match": match})
    return markers


def timeline_figure(spells: list[dict]) -> go.Figure:
    """Return the season timeline: minutes per club match by matchday, missed matches as empty circles.

    One colour per club; after a mid-season move a dashed line marks the
    change between her last matchday for the first club and her first for
    the second. Uses the same club matches as the availability line. Goals
    (filled) and assists (outlined) are stacked dots above the bars, and a
    dashed line marks her average minutes in the matches she played.
    """
    figure = go.Figure()

    def hover(match, detail: str) -> str:
        _, date, week, opponent, home, _ = match
        return f"<b>Matchday {week}</b> · {_match_date(date)}<br>{'vs' if home else 'at'} {opponent}<br>{detail}"

    moved = len(spells) > 1
    for index, (spell, color) in enumerate(zip(spells, COMPARISON_COLORS)):
        played = [m for m in spell["matches"] if m[5] is not None]
        missed = [m for m in spell["matches"] if m[5] is None]

        def minutes_text(match) -> str:
            goals, assists = spell["contributions"].get(match[0], (0, 0))
            extras = [f"{n} {word}{'s' if n != 1 else ''}" for n, word in ((goals, "goal"), (assists, "assist")) if n]
            return f"{match[5]:.0f} minutes" + (f" · {', '.join(extras)}" if extras else "")

        figure.add_trace(go.Bar(
            x=[m[2] for m in played], y=[m[5] for m in played], name=spell["club"],
            marker={"color": color}, width=0.7, showlegend=moved,
            customdata=[hover(m, minutes_text(m)) for m in played],
            hovertemplate="%{customdata}<extra></extra>",
        ))
        if missed:
            figure.add_trace(go.Scatter(
                x=[m[2] for m in missed], y=[0] * len(missed), mode="markers", name="Did not play",
                marker={"symbol": "circle-open", "size": 11, "color": color, "line": {"width": 2}},
                customdata=[hover(m, "did not play") for m in missed], legendgroup="missed",
                hovertemplate="%{customdata}<extra></extra>",
                showlegend=not any(m[5] is None for s in spells[:index] for m in s["matches"]),
            ))
    markers = contribution_markers(spells)
    for kind, symbol in (("goal", "circle"), ("assist", "circle-open")):
        dots = [d for d in markers if d["kind"] == kind]
        if dots:
            figure.add_trace(go.Scatter(
                x=[d["matchday"] for d in dots], y=[d["y"] for d in dots], mode="markers",
                name="Goal" if kind == "goal" else "Assist", showlegend=True,
                marker={"symbol": symbol, "size": MARKER_SIZE, "color": TIMELINE_DARK, "line": {"width": 1.5}},
                customdata=[hover(d["match"], kind.capitalize()) for d in dots],
                hovertemplate="%{customdata}<extra></extra>",
            ))
    average = average_minutes(spells)
    if average is not None:
        # The line itself is a shape; this empty trace only puts it in the legend.
        figure.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=AVERAGE_LEGEND, hoverinfo="skip",
                                    line={"dash": "dash", "color": TIMELINE_DARK, "width": 1.5}))
        figure.add_hline(y=average, line={"dash": "dash", "color": TIMELINE_DARK, "width": 1.5},
                         annotation_text=f"avg {average:.0f} min", annotation_position="top right",
                         annotation_font={"size": 11, "color": TIMELINE_DARK})
    if len(spells) > 1:
        before = max(m[2] for m in spells[0]["matches"])
        after = min(m[2] for m in spells[1]["matches"])
        figure.add_vline(x=(before + after) / 2, line={"dash": "dash", "color": RING_COLOR, "width": 1.5},
                         annotation_text=f"Move to {spells[1]['club']}", annotation_position="top")
    top = max([106] + [d["y"] + MARKER_STEP for d in markers])
    figure.update_layout(
        barmode="overlay",
        height=380,
        margin={"l": 50, "r": 20, "t": 40, "b": 90},
        xaxis={"title": "Matchday", "dtick": 1, "range": [0.4, 22.6], "showgrid": False},
        yaxis={"title": "Minutes played", "range": [-6, top], "gridcolor": "rgba(128,128,128,0.2)", "zeroline": True,
               "zerolinecolor": "rgba(128,128,128,0.4)"},
        # Below the Matchday axis, so it never meets the "Move to ..." label above the chart.
        legend={"orientation": "h", "y": -0.24, "yanchor": "top", "x": 0, "title": None, "itemclick": False,
                "itemdoubleclick": False},
        showlegend=True,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def watchlist_rows(cards: list[dict]) -> list[dict]:
    """Return watchlist CSV rows (src.watchlist.CSV_COLUMNS) from card data."""
    return [
        {"name": c["name"], "club": c["clubs"], "position group": c["group"], "nationality": c["country"],
         "minutes": c["minutes"], "matches": c["matches"], "strongest area": c["strongest"],
         "weakest area": c["weakest"]}
        for c in cards
    ]

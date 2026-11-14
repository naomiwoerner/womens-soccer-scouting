"""Logic behind the Player Profile page, kept free of Streamlit.

One player's 14 metrics within her position group: the pizza chart, the
table under it, and an optional comparison with a second player from the
same group (radar and side-by-side table). Values, ranks, levels and
wording come from the same code as the Fit Finder and the reports:
percentiles from player_percentiles, ranks from src.report.rank_texts,
levels and texts from src.wording, metric groups from the explainer tabs.
"""

import re
import sqlite3

import pandas as pd
import plotly.graph_objects as go

from src.fit import ALLOWED_METRICS, GROUP_LABELS, METRIC_NAMES, SEASON_COLUMNS
from src.fit_finder import METRIC_CATEGORIES, SHORT_METRIC_NAMES, format_teams
from src.report import SMALL_POOL, rank_texts
from src.wording import (
    LESS_DEPENDABLE_BADGE,
    LEVEL_BOUNDARIES,
    LEVELS,
    PROFILE_LESS_DEPENDABLE_CAPTION,
    PROFILE_LESS_DEPENDABLE_NOTE,
    format_value,
    level,
    small_group_caveat,
    two_clubs_caveat,
)

# The pizza's slice order: grouped like the explainer tabs, in tab order.
PIZZA_ORDER = tuple(metric for metrics in METRIC_CATEGORIES.values() for metric in metrics)
CATEGORY_OF = {metric: category for category, metrics in METRIC_CATEGORIES.items() for metric in metrics}
assert sorted(PIZZA_ORDER) == sorted(ALLOWED_METRICS), "the pizza shows every allowed metric once"
# One colour per group: the first five slots of the validated categorical
# palette (dataviz reference palette; colourblind-safe, checked with its validator).
CATEGORY_COLORS = {
    "Shooting": "#2a78d6",
    "Creating chances": "#eb6834",
    "Passing": "#1baf7a",
    "Carrying": "#eda100",
    "Defending": "#e87ba4",
}
assert tuple(CATEGORY_COLORS) == tuple(METRIC_CATEGORIES)
# The two players in a comparison: palette slots 1 and 2 (blue, orange).
COMPARISON_COLORS = ("#2a78d6", "#eb6834")
DEPENDABLE_OPACITY, LESS_DEPENDABLE_OPACITY = 0.9, 0.35
RING_COLOR = "#9a9993"
RELIABILITY_WORDS = {"high": "high", "moderate": "moderate", "low": LESS_DEPENDABLE_BADGE}
LESS_DEPENDABLE_CHART_CAPTION = PROFILE_LESS_DEPENDABLE_CAPTION
RADAR_CAPTION = (
    "The shape depends on the order of the axes, so compare the two players axis by axis, not by area."
)
TABLE_COLUMNS = ("Metric", "Per 90 minutes", "Rank", "Level", "Reliability")
ORDINAL = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)


def player_options(conn: sqlite3.Connection, group: str | None = None) -> pd.DataFrame:
    """Return the players with at least 600 minutes (optionally one group), sorted by name.

    Columns: player_id, label ("Name (Team)", combined teams after a
    mid-season move), position_group.
    """
    query = "SELECT player_id, player_name, teams, position_group FROM player_season_p90"
    params: tuple = ()
    if group is not None:
        query += " WHERE position_group = ?"
        params = (group,)
    table = pd.read_sql_query(query + " ORDER BY player_name", conn, params=params)
    table["label"] = [f"{name} ({format_teams(teams)})" for name, teams in zip(table["player_name"], table["teams"])]
    return table[["player_id", "label", "position_group"]]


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
    teams = season["teams"].split(",")
    return {
        "player_id": player_id,
        "name": season["player_name"],
        "teams": teams,
        "position_group": group,
        "group_label": GROUP_LABELS[group],
        "pool_size": pool,
        "minutes": f"{season['minutes']:.0f}",
        "matches": f"{season['matches']}",
        "metrics": metrics,
    }


def header_captions(profile: dict) -> list[str]:
    """Return the plain-language notes under the header: two clubs, small comparison group."""
    captions = []
    if len(profile["teams"]) > 1:
        captions.append(two_clubs_caveat(profile["teams"]))
    if profile["pool_size"] < SMALL_POOL:
        captions.append(small_group_caveat(profile["pool_size"], profile["group_label"]))
    return captions


def less_dependable_note(profile: dict) -> str:
    """Return the note above the table naming her less dependable statistics."""
    names = [m["name"] for m in profile["metrics"] if m["reliability"] == "low"]
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return PROFILE_LESS_DEPENDABLE_NOTE.format(names=listed)


def _shown_value(row: dict) -> str:
    return f"{row['value']} {row['unit']}"


def hover_text(row: dict) -> str:
    """Return the hover text for one metric: name, value, rank, level and reliability (no percentiles)."""
    return (
        f"<b>{row['name']}</b><br>{_shown_value(row)}<br>{row['rank']}<br>"
        f"{row['level'][:1].upper()}{row['level'][1:]}<br>Reliability: {RELIABILITY_WORDS[row['reliability']]}"
    )


def profile_table(profile: dict) -> pd.DataFrame:
    """Return the table under the pizza, in pizza order."""
    rows = [
        {
            "Metric": row["name"],
            "Per 90 minutes": row["value"],
            "Rank": row["rank"],
            "Level": row["level"],
            "Reliability": RELIABILITY_WORDS[row["reliability"]],
        }
        for row in profile["metrics"]
    ]
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


def comparison_table(first: dict, second: dict) -> pd.DataFrame:
    """Return the side-by-side table: metric, then per-90 value and rank for each player."""
    rows = []
    for a, b in zip(first["metrics"], second["metrics"]):
        rows.append({
            "Metric": a["name"],
            f"{first['name']}: per 90 minutes": a["value"],
            f"{first['name']}: rank": a["rank"],
            f"{second['name']}: per 90 minutes": b["value"],
            f"{second['name']}: rank": b["rank"],
        })
    return pd.DataFrame(rows)


def _ring_traces(theta: list[str]) -> list[go.Scatterpolar]:
    """Return the level boundary rings and the level words between them."""
    closed = theta + theta[:1]
    traces = [
        go.Scatterpolar(
            r=[boundary] * len(closed), theta=closed, mode="lines", hoverinfo="skip", showlegend=False,
            line={"color": RING_COLOR, "width": 1, "dash": "dot"},
        )
        for boundary in LEVEL_BOUNDARIES
    ]
    lower, upper = LEVEL_BOUNDARIES
    traces.append(
        go.Scatterpolar(
            r=[lower / 2, (lower + upper) / 2, (upper + 1) / 2], theta=[theta[0]] * 3, mode="text",
            text=list(LEVELS), textfont={"size": 10, "color": "#52514e"}, hoverinfo="skip", showlegend=False,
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
                    "color": color,
                    "opacity": [LESS_DEPENDABLE_OPACITY if row["reliability"] == "low" else DEPENDABLE_OPACITY
                                for row in members],
                    "line": {"color": "white", "width": 2},
                },
                customdata=[hover_text(row) for row in members],
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
    for trace in _ring_traces(theta):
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

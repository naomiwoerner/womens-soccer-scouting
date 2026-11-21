"""Explore the data: the EDA findings as short sections with charts (logic for app/views/explore.py).

Every number comes from the src/eda.py functions that docs/eda_findings.md and scripts/run_eda.py use;
nothing here re-runs an analysis. This module only picks values out of their results, writes the
takeaway sentences and draws the charts in the app's theme (src/theme.py, hover boxes from src/hover.py).
Ranks read "#k of N group" (src/report.rank_texts), never percentiles.

No Streamlit here except through src/theme; the page caches the slow calls (app/shared.py).
"""

from __future__ import annotations

import sqlite3
from html import escape
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src import eda
from src.clubs import club_name, display_teams
from src.fit import DEFAULT_MIN_MINUTES, OUTFIELD_GROUPS, SEASON_COLUMNS
from src.fit_finder import METRIC_CATEGORIES, SHORT_METRIC_NAMES
from src.hover import colored, dot, pad_lines
from src.metrics import METRICS
from src.overview import FINDING_GROUP_NAMES
from src.report import rank_texts
from src.theme import CHART, COLORS, METRIC_GROUP_COLORS, style_figure

ALL_POSITIONS = "All positions"
METRIC_ORDER = [metric for metrics in METRIC_CATEGORIES.values() for metric in metrics]  # the pizza's order
CATEGORY_OF = {metric: category for category, metrics in METRIC_CATEGORIES.items() for metric in metrics}

# Page sections in order: (id, heading). The id is the container key (section_<id>) and the
# ?section= value the Overview's "Did you know?" link uses.
SECTIONS = (
    ("players", "Players"),
    ("distributions", "Metric distributions"),
    ("reliability", "Reliability vs minutes"),
    ("correlations", "Correlations"),
    ("teams", "Teams"),
    ("data_quality", "Data quality"),
    ("table", "Full data table"),
)
SECTION_IDS = tuple(section for section, _ in SECTIONS)
# Which section each "Did you know?" finding (src/overview.FINDING_IDS) links to.
FINDING_SECTIONS = {
    "confounding": "correlations",
    "pooling_hides_links": "correlations",
    "threshold": "reliability",
    "team_level": "teams",
}

# Reliability: the slider's steps are thresholds src/eda.py already computes (STABILITY_THRESHOLDS).
RELIABILITY_STEPS = (300, 400, 600, 900, 1200)
assert set(RELIABILITY_STEPS) <= set(eda.STABILITY_THRESHOLDS), "every slider step must be computed by src/eda.py"
# The rule set in advance (docs/eda_findings.md, section 2): keep 600 if mean reliability at 600 is at
# least 0.70 and the gain from 600 to 900 is below 0.05.
RULE_MIN_RELIABILITY = eda.HIGH_RELIABILITY
RULE_MAX_GAIN = 0.05
NOT_IN_APP = ("xg", "shots")  # in the reliability analysis (and its means), not among the app's 14 metrics
NOT_IN_APP_LABELS = {"xg": "xG", "shots": "Shots"}
TIER_WORDS = {"high": "High", "moderate": "Moderate", "low": "Low"}

# Correlations: the pairs docs/eda_findings.md (section 6) discusses. The first two are outlined on the heatmap.
HIGHLIGHT_PAIRS = (("np_shots", "passes_completed"), ("key_passes", "passes_into_final_third"))
PAIR_READINGS = (
    ("np_shots", "passes_completed",
     "The sign flips: strikers shoot more and pass less than center backs."),
    ("key_passes", "passes_into_final_third",
     "Pooling hides the link: different positions lead each metric."),
    ("pressures", "passes_completed",
     "Within positions, players who press more complete fewer passes (team style is not controlled for)."),
    ("progressive_passes", "passes_into_final_third",
     "Strong either way, so these two overlap."),
)
POOLED, WITHIN = "All players (pooled)", "Within positions"

# Team labels that src/eda.py's alternating sides would draw across the trend line: the line rises to the right,
# so a club above it is labelled on the left, or above the dot where the left edge is too close.
TEAM_LABEL_SIDES = {"Eintracht Frankfurt W": "middle left", "Nürnberg W": "top center",
                    "VfL Wolfsburg WFC": "bottom center"}

PAJOR_CAVEAT = ("Each player's group is the one where she played the most minutes in the lineups. Ewa Pajor was "
                "listed mostly on the left wing, so she's compared with attacking midfielders and wingers, "
                "not strikers.")
XG_CAVEAT = ("xG counts penalties, which say little about open play, so the app uses npxG (non-penalty xG) and "
             "non-penalty shots; xG and shots are left out of the rankings and the correlations.")
LOCATION_PREFIX = "Events missing location: "
# data_quality_summary's treatments name database tables and views; the page says the same in plain words.
# Phrases only, so the numbers in the sentences stay those src/eda.py computed.
PLAIN_TREATMENT = (
    ("Left out of player_season_p90 and player_percentiles, but kept in player_match.",
     "Left out of the season rankings, but kept in the match data."),
    ("so not in the season views.", "so not in the season rankings."),
    ("player-match rows stay in player_match so totals", "match rows stay in the match data, so totals"),
    ("Stored as NULL, never 0.", "Stored as empty, never 0."),
    ("Verified against the view's values across", "Verified against the season values across"),
    ("player_percentiles ranks this same column.", "The rankings use this same value."),
    ("the view lists both clubs", "the season data lists both clubs"),
    ("and percentiles are rank-based and robust.", "and the rankings depend only on order, so one extreme value "
                                                   "cannot distort them."),
    ("Season completion % is computed", "Season pass accuracy is computed"),
)
# The same for the Check column, with "pass accuracy" as everywhere else in the app.
PLAIN_CHECK = {
    "Player-match rows with missing position": "Appearances with no position",
    "Player-match rows with zero passes (null completion %)": "Matches with zero passes (pass accuracy left empty)",
    "Season-view players whose completion % differs from completed / attempted":
        "Players whose season pass accuracy differs from completed / attempted",
    "Outlier flags (1.5 x IQR, within position group and metric)":
        "Outlier values (beyond 1.5 × IQR within their position group and metric)",
}


# --- Small formatting helpers ----------------------------------------------------------------
def signed(value: float, decimals: int = 2) -> str:
    """Return a number with a real minus sign ("−0.49")."""
    return f"{value:.{decimals}f}".replace("-", "−")


def metric_label(metric: str) -> str:
    """Return a metric's short name, also for the two the app does not use."""
    return SHORT_METRIC_NAMES.get(metric) or NOT_IN_APP_LABELS[metric]


def metric_color(metric: str) -> str:
    """Return a metric's group colour; xG and shots (not in the app) are muted grey."""
    return CHART["muted"] if metric in NOT_IN_APP else METRIC_GROUP_COLORS[CATEGORY_OF[metric]]["color"]


def axis_title(metric: str) -> str:
    """Return a chart axis title: "Progressive passes per 90", "Pass accuracy (%)"."""
    return SHORT_METRIC_NAMES[metric] if metric == "pass_completion_pct" else f"{SHORT_METRIC_NAMES[metric]} per 90"


def value_text(metric: str, value: float) -> str:
    """Return a metric value for a hover: "91.3%" or "0.25 per 90"."""
    return f"{value:.1f}%" if metric == "pass_completion_pct" else f"{value:.2f} per 90"


def table_html(table: pd.DataFrame, numeric: tuple[str, ...] = (), secondary: tuple[str, ...] = ()) -> str:
    """Return a small HTML table (.tf-explore: sage header, wrapping cells); numeric columns right-aligned,
    secondary columns in the secondary text colour."""
    def cell(tag: str, column: str, value) -> str:
        classes = " ".join(c for c, on in (("tf-num", column in numeric), ("tf-sub", column in secondary)) if on)
        return f'<{tag}{f" class={chr(34)}{classes}{chr(34)}" if classes else ""}>{escape(str(value))}</{tag}>'

    head = "".join(cell("th", column, column) for column in table.columns)
    body = "".join("<tr>" + "".join(cell("td", column, row[column]) for column in table.columns) + "</tr>"
                   for _, row in table.iterrows())
    return f'<table class="tf-explore"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _secondary(text: str) -> str:
    return colored(text, COLORS["text_secondary"])


def _finish(fig: go.Figure, height: int, margin: dict | None = None) -> go.Figure:
    """Drop src/eda.py's own title and colours where a figure comes from there, and apply the theme."""
    fig.update_layout(title=None, height=height, margin=margin or {"l": 8, "r": 16, "t": 16, "b": 8})
    fig.update_xaxes(title_font={"color": CHART["axis_text"]}, tickfont={"color": CHART["axis_text"]})
    fig.update_yaxes(title_font={"color": CHART["axis_text"]}, tickfont={"color": CHART["axis_text"]})
    return style_figure(fig)


# --- Players: any two metrics ---------------------------------------------------------------
def player_points(conn: sqlite3.Connection) -> pd.DataFrame:
    """Return every player in the pool (player_season_p90, at least 600 minutes) with her club, her
    group, the 14 metrics and her rank in her group on each ("#3 of 23 strikers", rank_<metric>)."""
    columns = ", ".join(SEASON_COLUMNS[metric] for metric in METRIC_ORDER)
    season = pd.read_sql_query(
        f"SELECT player_id, player_name, position_group, teams, minutes, {columns} FROM player_season_p90 "
        "ORDER BY player_name", conn)
    season["club"] = season["teams"].map(display_teams)
    ranks: dict[int, dict[str, str]] = {}
    for group in OUTFIELD_GROUPS:
        ranks.update(rank_texts(conn, group))
    for metric in METRIC_ORDER:
        season[f"rank_{metric}"] = [ranks[int(pid)][metric] for pid in season["player_id"]]
    return season


def clicked_player_id(customdata) -> int | None:
    """Return the player id from a clicked point's customdata (Streamlit may send [id], {"0": id} or id)."""
    if isinstance(customdata, dict):
        customdata = list(customdata.values())
    if isinstance(customdata, (list, tuple)):
        customdata = customdata[0] if customdata else None
    try:
        return int(customdata) if customdata is not None else None
    except (TypeError, ValueError):
        return None


def _player_hover(row: pd.Series, metrics: list[str], value_columns: dict[str, str]) -> str:
    lines = [f"<b>{row['player_name']}</b>", _secondary(row["club"])]
    for metric in metrics:
        lines.append(f"{dot(metric_color(metric))} {metric_label(metric)}: "
                     f"{value_text(metric, row[value_columns[metric]])} · {row[f'rank_{metric}']}")
    return pad_lines(lines)


def players_scatter_fig(points: pd.DataFrame, x_metric: str, y_metric: str, group: str) -> go.Figure:
    """Return the scatter of two metrics: the chosen group's players in teal, everyone else muted grey
    (with "All positions", everyone in teal). customdata[0] is the player id, for a click to her profile."""
    if x_metric == y_metric:
        raise ValueError("choose two different metrics")
    columns = {metric: SEASON_COLUMNS[metric] for metric in (x_metric, y_metric)}
    chosen = points["position_group"] == group if group != ALL_POSITIONS else pd.Series(True, index=points.index)
    fig = go.Figure()
    for selected, players in ((False, points[~chosen]), (True, points[chosen])):  # chosen drawn on top
        if players.empty:
            continue
        name = (group if group != ALL_POSITIONS else "All players") if selected else "Other positions"
        fig.add_trace(go.Scatter(
            x=players[columns[x_metric]], y=players[columns[y_metric]], mode="markers", name=name,
            marker={"color": CHART["primary"] if selected else CHART["muted"], "size": 10 if selected else 8,
                    "opacity": 0.9 if selected else 0.8, "line": {"color": "#FFFFFF", "width": 1}},
            customdata=players[["player_id"]].to_numpy(),
            text=[_player_hover(row, [x_metric, y_metric], columns) for _, row in players.iterrows()],
            hovertemplate="%{text}<extra></extra>",
        ))
    fig.update_layout(showlegend=False, xaxis_title=axis_title(x_metric), yaxis_title=axis_title(y_metric),
                      clickmode="event+select", dragmode=False)
    fig.update_xaxes(showgrid=True, zeroline=False)
    fig.update_yaxes(showgrid=True, zeroline=False)
    return _finish(fig, 460, {"l": 8, "r": 16, "t": 16, "b": 8})


# --- Metric distributions -------------------------------------------------------------------
def distribution_fig(conn: sqlite3.Connection, metric: str, group: str, points: pd.DataFrame) -> go.Figure:
    """Return src/eda.metric_distribution_fig for one metric (a box and every player per group), with the
    chosen group in teal and the others muted grey, and hover boxes with her rank in her group."""
    fig = eda.metric_distribution_fig(conn, metric)
    column = SEASON_COLUMNS[metric]
    rates = eda._season_rates(conn, DEFAULT_MIN_MINUTES)  # the same rows the figure was drawn from
    by_id = points.set_index("player_id")
    for trace in fig.data:
        players = rates[rates["position_group"] == trace.name]
        if not np.allclose(players[column].to_numpy(), np.asarray(trace.x, dtype=float)):
            raise ValueError(f"distribution rows out of order for {trace.name}")
        selected = group == ALL_POSITIONS or trace.name == group
        color = CHART["primary"] if selected else CHART["muted"]
        rows = by_id.loc[players["player_id"].astype(int)]
        trace.update(
            marker={"color": color, "size": 7, "opacity": 0.85 if selected else 0.9,
                    "line": {"color": "#FFFFFF", "width": 1}},
            line={"color": color if selected else "#AEBAB8", "width": 1.5},
            fillcolor="rgba(18, 128, 138, 0.10)" if selected else "rgba(201, 211, 209, 0.25)",
            customdata=rows.index.to_numpy().reshape(-1, 1),
            text=[_player_hover(row, [metric], {metric: column}) for _, row in rows.reset_index().iterrows()],
            hovertemplate="%{text}<extra></extra>",
            hoverlabel={"bordercolor": metric_color(metric)},
        )
    fig.update_layout(xaxis_title=axis_title(metric), dragmode=False)
    fig.update_xaxes(gridcolor=CHART["grid"])
    return _finish(fig, 420)


# --- Reliability vs minutes -----------------------------------------------------------------
def reliability_data(conn: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    """Return the reliability results at every computed threshold (src/eda.py, 200 draws):
    "metrics" (threshold, metric, r_full, r_full_p10, r_full_p90, tier), "means" (threshold,
    mean_r_full, p10, p90) and "sampled" (threshold, sampled_minutes = 2 x the median actual minutes per half)."""
    metrics = eda.stability_by_threshold(conn)
    metrics["tier"] = metrics["r_full"].map(eda._reliability_tier)
    sampled = eda.median_minutes_per_half(conn)
    sampled["sampled_minutes"] = 2 * sampled["median_per_half"]
    return {"metrics": metrics, "means": eda.stability_mean_range(conn),
            "sampled": sampled[["threshold", "sampled_minutes"]]}


def sampled_minutes(data: dict[str, pd.DataFrame], threshold: int) -> float:
    """Return the minutes actually sampled at a threshold (whole matches overshoot T)."""
    sampled = data["sampled"].set_index("threshold")["sampled_minutes"]
    return float(sampled.loc[threshold])


def sampled_caption(data: dict[str, pd.DataFrame], threshold: int) -> str:
    return f"about {sampled_minutes(data, threshold):.0f} minutes actually sampled"


def _reliability_hover(row: pd.Series, minutes: float) -> str:
    name = metric_label(row["metric"]) + (" (not used in the app)" if row["metric"] in NOT_IN_APP else "")
    return pad_lines([
        f"{dot(metric_color(row['metric']))} <b>{name}</b>",
        f"Reliability {row['r_full']:.2f} · {TIER_WORDS[row['tier']].lower()}",
        _secondary(f"{row['r_full_p10']:.2f} to {row['r_full_p90']:.2f} across random match draws"),
        _secondary(f"Threshold {row['threshold']:,} (about {minutes:.0f} minutes sampled)"),
    ])


def _tier_lines(fig: go.Figure, axis: str) -> None:
    """Dashed lines at the tier bounds (0.55, 0.70), along x or y."""
    for bound in (eda.MODERATE_RELIABILITY, eda.HIGH_RELIABILITY):
        line = {"color": CHART["axis_text"], "width": 1, "dash": "dot"}
        if axis == "x":
            fig.add_vline(x=bound, line=line, layer="below")
        else:
            fig.add_hline(y=bound, line=line, layer="below")


def _threshold_minutes(threshold: int, minutes: float) -> str:
    """Return a hover line naming both: "Threshold 600 · about 721 minutes"."""
    return f"Threshold {threshold:,} · about {minutes:.0f} minutes"


def reliability_lines_fig(data: dict[str, pd.DataFrame], step: int) -> go.Figure:
    """Return reliability against the minutes of data actually sampled (2 x the median minutes per half; one point
    per threshold): one thin line per metric (group colours, xG and shots grey), the mean of all 16 in deep teal
    with the slider's threshold ringed in teal, and a dashed line at 600 actual minutes, where the mean reads
    reliability_at_minutes(600). The x-axis is actual minutes, so the takeaway's 0.53 at 600 is what the chart
    shows there (reliability_at_minutes interpolates linearly between these same points)."""
    metrics = data["metrics"][data["metrics"]["threshold"].isin(RELIABILITY_STEPS)]
    means = data["means"][data["means"]["threshold"].isin(RELIABILITY_STEPS)].sort_values("threshold")
    sampled = data["sampled"].set_index("threshold")["sampled_minutes"]
    fig = go.Figure()
    _tier_lines(fig, "y")
    for metric, rows in metrics.groupby("metric", sort=False):
        rows = rows.sort_values("threshold")
        fig.add_trace(go.Scatter(
            x=sampled.loc[rows["threshold"]].to_numpy(), y=rows["r_full"], mode="lines", name=metric_label(metric),
            line={"color": metric_color(metric), "width": 1.5}, opacity=0.7,
            text=[pad_lines([
                f"{dot(metric_color(metric))} <b>{metric_label(metric)}"
                f"{' (not used in the app)' if metric in NOT_IN_APP else ''}</b>",
                f"Reliability {row['r_full']:.2f} · {TIER_WORDS[row['tier']].lower()}",
                _secondary(f"{row['r_full_p10']:.2f} to {row['r_full_p90']:.2f} across random match draws"),
                _secondary(_threshold_minutes(row["threshold"], sampled.loc[row["threshold"]])),
            ]) for _, row in rows.iterrows()],
            hovertemplate="%{text}<extra></extra>", hoverlabel={"bordercolor": metric_color(metric)},
        ))
    mean_x = sampled.loc[means["threshold"]].to_numpy()
    fig.add_trace(go.Scatter(
        x=mean_x, y=means["mean_r_full"], mode="lines+markers", name="Mean of all 16 metrics",
        line={"color": CHART["dark"], "width": 3}, marker={"size": 8, "color": CHART["dark"],
                                                          "line": {"color": "#FFFFFF", "width": 2}},
        text=[pad_lines(["<b>Mean of all 16 metrics</b>", f"Reliability {row['mean_r_full']:.3f}",
                         _secondary(f"{row['p10']:.2f} to {row['p90']:.2f} across random match draws"),
                         _secondary(_threshold_minutes(row["threshold"], sampled.loc[row["threshold"]]))])
              for _, row in means.iterrows()],
        hovertemplate="%{text}<extra></extra>",
    ))
    chosen = means[means["threshold"] == step].iloc[0]
    fig.add_trace(go.Scatter(  # the slider's threshold: a teal ring on the mean, no second vertical line
        x=[sampled.loc[step]], y=[chosen["mean_r_full"]], mode="markers", name="Slider threshold",
        marker={"size": 16, "color": "rgba(0,0,0,0)", "line": {"color": CHART["primary"], "width": 2.5}},
        hoverinfo="skip",
    ))
    at_minimum = float(np.interp(DEFAULT_MIN_MINUTES, mean_x, means["mean_r_full"]))
    thresholds = means["threshold"].to_numpy()
    below = int(thresholds[mean_x <= DEFAULT_MIN_MINUTES].max(initial=thresholds[0]))
    above = int(thresholds[mean_x >= DEFAULT_MIN_MINUTES].min(initial=thresholds[-1]))
    fig.add_vline(x=DEFAULT_MIN_MINUTES, line={"color": CHART["dark"], "width": 1.5, "dash": "dash"},
                  annotation={"text": f"{DEFAULT_MIN_MINUTES}: the app's minimum", "font": {"size": 11,
                              "color": CHART["dark"]}, "yanchor": "bottom"}, annotation_position="top right")
    fig.add_trace(go.Scatter(  # where the dashed line meets the mean: the takeaway's value
        x=[DEFAULT_MIN_MINUTES], y=[at_minimum], mode="markers", name="Mean at 600 minutes",
        marker={"size": 7, "color": "#FFFFFF", "line": {"color": CHART["dark"], "width": 2}},
        text=[pad_lines([f"<b>Mean at {DEFAULT_MIN_MINUTES} minutes of data</b>", f"Reliability {at_minimum:.2f}",
                         _secondary(f"Between the thresholds {below:,} and {above:,}")])],
        hovertemplate="%{text}<extra></extra>",
    ))
    first = means.iloc[0]
    fig.add_annotation(x=mean_x[0], y=first["mean_r_full"], text="Mean", showarrow=False, xanchor="right",
                       xshift=-8, font={"size": 12, "color": CHART["dark"]})
    for bound, text in ((eda.HIGH_RELIABILITY, f"high {eda.HIGH_RELIABILITY:.2f}"),
                        (eda.MODERATE_RELIABILITY, f"low below {eda.MODERATE_RELIABILITY:.2f}")):
        fig.add_annotation(x=1, xref="paper", xanchor="left", xshift=6, y=bound, text=text, showarrow=False,
                           font={"size": 10, "color": CHART["axis_text"]})
    fig.update_layout(showlegend=False, xaxis_title="Minutes of data per player", yaxis_title="Reliability",
                      dragmode=False)
    fig.update_xaxes(range=[250, 1350], dtick=200, tickformat=",", showgrid=False)
    fig.update_yaxes(range=[0, 1], dtick=0.2, showgrid=True)
    return _finish(fig, 440, {"l": 8, "r": 84, "t": 32, "b": 8})


def reliability_bars_fig(data: dict[str, pd.DataFrame], step: int) -> go.Figure:
    """Return every metric's reliability at one threshold as bars (best on top) in its group colour (xG and
    shots grey, "not used in the app"), the 10-90% range of draws as whiskers and the three tiers marked."""
    rows = data["metrics"][data["metrics"]["threshold"] == step].sort_values("r_full")
    minutes = sampled_minutes(data, step)
    labels = [f"{metric_label(m)} · not used in the app" if m in NOT_IN_APP else metric_label(m)
              for m in rows["metric"]]
    colors = [metric_color(m) for m in rows["metric"]]
    fig = go.Figure(go.Bar(
        x=rows["r_full"], y=labels, orientation="h", marker={"color": colors, "cornerradius": 3},
        error_x={"type": "data", "symmetric": False, "array": rows["r_full_p90"] - rows["r_full"],
                 "arrayminus": rows["r_full"] - rows["r_full_p10"], "color": CHART["axis_text"],
                 "thickness": 1, "width": 3},
        text=[_reliability_hover(row, minutes) for _, row in rows.iterrows()],
        hovertemplate="%{text}<extra></extra>", textposition="none", hoverlabel={"bordercolor": colors},
    ))
    _tier_lines(fig, "x")
    for x, text in ((eda.MODERATE_RELIABILITY / 2, "Low"),
                    ((eda.MODERATE_RELIABILITY + eda.HIGH_RELIABILITY) / 2, "Moderate"),
                    ((eda.HIGH_RELIABILITY + 1) / 2, "High")):
        fig.add_annotation(x=x, y=1, yref="paper", yanchor="bottom", text=text, showarrow=False,
                           font={"size": 11, "color": CHART["axis_text"]})
    fig.update_layout(showlegend=False, xaxis_title=f"Reliability at the {step:,} threshold", bargap=0.3,
                      dragmode=False)
    fig.update_xaxes(range=[0, 1], dtick=0.2, showgrid=True)
    fig.update_yaxes(showgrid=False, automargin=True)
    return _finish(fig, 440, {"l": 8, "r": 16, "t": 28, "b": 8})


def reliability_rule(data: dict[str, pd.DataFrame]) -> dict[str, float | bool]:
    """Return the rule set in advance and its outcome: mean reliability at 600 and the gain from 600 to 900
    (nominal thresholds, from stability_mean_range)."""
    means = data["means"].set_index("threshold")["mean_r_full"]
    at_600, gain = float(means.loc[600]), float(means.loc[900] - means.loc[600])
    return {"at_600": at_600, "gain": gain,
            "passed": at_600 >= RULE_MIN_RELIABILITY and gain < RULE_MAX_GAIN}


# --- Correlations ---------------------------------------------------------------------------
def correlation_matrices(conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the pooled and the within-group (n-weighted) Spearman matrices of the 14 metrics, in the
    app's metric order (src/eda.metric_correlation and the matrix behind eda's within-group r)."""
    pooled = eda.metric_correlation(conn, None, DEFAULT_MIN_MINUTES)
    within = eda._within_group_correlation(eda._season_rates(conn, DEFAULT_MIN_MINUTES))
    if set(pooled.columns) != set(METRIC_ORDER):
        raise ValueError("the correlation metrics are not the app's 14 metrics")
    return pooled.loc[METRIC_ORDER, METRIC_ORDER], within.loc[METRIC_ORDER, METRIC_ORDER]


def correlation_summary(pooled: pd.DataFrame, within: pd.DataFrame) -> dict[str, float | int]:
    """Return, across all metric pairs, the mean |r| pooled and within group and how many pairs are
    stronger pooled (docs/eda_findings.md, section 6)."""
    pairs = list(combinations(pooled.columns, 2))
    pooled_r = np.array([abs(pooled.loc[a, b]) for a, b in pairs])
    within_r = np.array([abs(within.loc[a, b]) for a, b in pairs])
    return {"pairs": len(pairs), "mean_pooled": float(pooled_r.mean()), "mean_within": float(within_r.mean()),
            "stronger_pooled": int((pooled_r > within_r).sum())}


def pair_table(pooled: pd.DataFrame, within: pd.DataFrame) -> pd.DataFrame:
    """Return the four pairs the findings discuss, with both r values and what they mean."""
    return pd.DataFrame([{
        "Pair": f"{SHORT_METRIC_NAMES[a]} · {SHORT_METRIC_NAMES[b]}",
        POOLED: signed(pooled.loc[a, b]), WITHIN: signed(within.loc[a, b]), "What it means": reading,
    } for a, b, reading in PAIR_READINGS])


def correlation_fig(pooled: pd.DataFrame, within: pd.DataFrame, scope: str) -> go.Figure:
    """Return the heatmap of one scope (amber negative, white 0, teal positive); the hover shows both r values,
    and the pairs whose sign flips or that pooling hides are outlined in deep teal."""
    shown = pooled if scope == POOLED else within
    labels = [SHORT_METRIC_NAMES[m] for m in METRIC_ORDER]
    z = shown.to_numpy(copy=True)
    np.fill_diagonal(z, np.nan)
    hover = [[pad_lines([f"<b>{labels[i]}</b> · <b>{labels[j]}</b>",
                         f"All players: r = {signed(pooled.iloc[i, j])}",
                         f"Within positions: r = {signed(within.iloc[i, j])}"]) if i != j else ""
              for j in range(len(labels))] for i in range(len(labels))]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, zmin=-1, zmax=1, xgap=2, ygap=2, text=hover, hoverongaps=False,
        hovertemplate="%{text}<extra></extra>",
        colorscale=[[0, CHART["diverging_negative"]], [0.5, CHART["diverging_midpoint"]],
                    [1, CHART["diverging_positive"]]],
        colorbar={"title": {"text": "r", "side": "top"}, "outlinewidth": 0, "thickness": 10, "len": 0.6,
                  "tickvals": [-1, -0.5, 0, 0.5, 1], "ticktext": ["−1", "−0.5", "0", "0.5", "1"]},
    ))
    for a, b in HIGHLIGHT_PAIRS:
        i, j = METRIC_ORDER.index(a), METRIC_ORDER.index(b)
        for row, col in ((i, j), (j, i)):
            fig.add_shape(type="rect", x0=col - 0.5, x1=col + 0.5, y0=row - 0.5, y1=row + 0.5,
                          line={"color": CHART["dark"], "width": 2.5})
    fig.update_layout(plot_bgcolor="#FFFFFF", dragmode=False)
    fig.update_xaxes(tickangle=-45, showgrid=False, automargin=True)
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig = _finish(fig, 560, {"l": 8, "r": 8, "t": 8, "b": 8})
    fig.update_layout(plot_bgcolor="#FFFFFF")  # the diagonal and gaps stay white, not page grey
    return fig


# --- Teams ----------------------------------------------------------------------------------
def team_fit(conn: sqlite3.Connection) -> pd.DataFrame:
    """Return the team table sorted by npxG difference with the points expected from npxG difference and the
    gap between them. The line is the chart's drawn one: team_level_correlations' least-squares fit for points
    (the same slope and intercept src/eda.team_npxg_vs_points_fig draws)."""
    table = eda.team_season_table(conn).sort_values("npxg_difference", ignore_index=True)
    line = eda.team_level_correlations(conn).set_index("relationship").loc["npxg_difference vs points"]
    table["expected_points"] = line["slope"] * table["npxg_difference"] + line["intercept"]
    table["gap"] = table["points"] - table["expected_points"]
    return table


def team_fig(conn: sqlite3.Connection) -> go.Figure:
    """Return src/eda.team_npxg_vs_points_fig in the theme: teal dots labelled with the clubs' display
    names, a dashed deep teal least-squares line."""
    fig = eda.team_npxg_vs_points_fig(conn)
    table = eda.team_season_table(conn).sort_values("npxg_difference", ignore_index=True)
    line, teams = fig.data
    if list(teams.text) != table["team"].tolist():
        raise ValueError("team rows out of order")
    names = [club_name(team) for team in table["team"]]
    positions = [TEAM_LABEL_SIDES.get(team, side) for team, side in zip(table["team"], teams.textposition)]
    teams.update(textposition=positions)
    line.update(name="Trend (least squares)", line={"color": CHART["dark"], "width": 1.5, "dash": "dash"})
    teams.update(
        text=names, textfont={"color": CHART["axis_text"], "size": 11},
        marker={"color": CHART["primary"], "size": 12, "line": {"color": "#FFFFFF", "width": 2}},
        hovertext=[pad_lines([f"<b>{name}</b>", f"npxG difference: {signed(row['npxg_difference'], 1)}",
                              f"Points: {row['points']}", _secondary(f"Goal difference: {row['goal_difference']:+d}"
                                                                      .replace("-", "−"))])
                   for name, (_, row) in zip(names, table.iterrows())],
        hovertemplate="%{hovertext}<extra></extra>",
    )
    fig.layout.annotations = ()  # eda's "n = 12, Pearson r = ..." line: the takeaway above gives these numbers
    fig.update_layout(showlegend=False, xaxis_title="npxG difference (for minus against)",
                      yaxis_title="Points", dragmode=False)
    fig.update_xaxes(showgrid=True, zeroline=True, zerolinecolor=CHART["muted"])
    return _finish(fig, 460, {"l": 8, "r": 24, "t": 16, "b": 8})


# --- Data quality ---------------------------------------------------------------------------
def data_quality_table(conn: sqlite3.Connection) -> pd.DataFrame:
    """Return src/eda.data_quality_summary as the table in docs/eda_findings.md: the location rows with a
    non-zero count (administrative event types) in one row, passes and carries (count 0) in another."""
    summary = eda.data_quality_summary(conn)
    location = summary["check"].str.startswith(LOCATION_PREFIX)
    kinds = summary.loc[location, "check"].str.removeprefix(LOCATION_PREFIX)
    with_missing = summary[location & (summary["count"] > 0)]
    play = summary[location & kinds.isin(["Pass", "Carry"]).reindex(summary.index, fill_value=False)]
    other = summary[location & (summary["count"] == 0) & ~summary.index.isin(play.index)]
    rows = [
        {"check": f"Events with no location ({len(with_missing)} administrative types, such as substitutions "
                  "and half markers)", "count": int(with_missing["count"].sum()),
         "treatment": "No metric reads their location, so no action."},
        {"check": "Passes and carries with no location", "count": int(play["count"].sum()),
         "treatment": play["treatment"].iloc[0]},
        *other.to_dict("records"),
        *summary[~location].to_dict("records"),
    ]
    table = pd.DataFrame(rows).rename(columns={"check": "Check", "count": "Count", "treatment": "Treatment"})
    table["Check"] = table["Check"].map(lambda check: PLAIN_CHECK.get(check, check))
    table["Treatment"] = table["Treatment"].map(plain_treatment)
    return table


def plain_treatment(text: str) -> str:
    """Return a treatment without database table or view names (PLAIN_TREATMENT). Anything left over is
    shown as it is; scripts/run_app_check.py catches it."""
    for technical, plain in PLAIN_TREATMENT:
        text = text.replace(technical, plain)
    return text


def data_quality_html(table: pd.DataFrame) -> str:
    """Return the data-quality table as HTML, counts with a thousands comma (4,187)."""
    shown = table.assign(Count=[f"{int(count):,}" for count in table["Count"]])
    return table_html(shown, numeric=("Count",), secondary=("Treatment",))


def pair_table_html(pooled: pd.DataFrame, within: pd.DataFrame) -> str:
    """Return the four pairs as HTML: the pair with what it means on a second line, then both r values."""
    rows = "".join(
        f'<tr><td>{escape(row["Pair"])}<span class="tf-sub tf-block">{escape(row["What it means"])}</span></td>'
        f'<td class="tf-num">{row[POOLED]}</td><td class="tf-num">{row[WITHIN]}</td></tr>'
        for _, row in pair_table(pooled, within).iterrows())
    return ('<table class="tf-explore"><thead><tr><th>Pair</th><th class="tf-num">All players</th>'
            f'<th class="tf-num">Within positions</th></tr></thead><tbody>{rows}</tbody></table>')


def caveats(conn: sqlite3.Connection) -> list[str]:
    """Return the three short caveats: transfers, Pajor as a winger, xG and penalties."""
    transfers = eda._transfer_check_row(conn)
    return [
        f"{transfers['count']} players moved clubs during the season. Each has one season row, with minutes and "
        "counts summed across both clubs.",
        PAJOR_CAVEAT,
        XG_CAVEAT,
    ]


# --- Takeaways (one sentence above each chart) -----------------------------------------------
def takeaways(conn: sqlite3.Connection, data: dict[str, pd.DataFrame] | None = None) -> dict[str, str]:
    """Return each section's one-sentence takeaway (and the reliability section's "why 600" line), worded
    from docs/eda_findings.md and eda_insights, with every number computed by the src/eda.py functions."""
    data = data or reliability_data(conn)
    stats = eda.descriptive_stats(conn, min_minutes=DEFAULT_MIN_MINUTES)
    progressive = stats[stats["metric"] == "progressive_passes"].nlargest(2, "median")
    first, second = progressive.iloc[0], progressive.iloc[1]

    _, outliers = eda.outlier_table(conn)
    overall = outliers[outliers["metric"] == "ALL"].iloc[0]

    at_600 = eda.reliability_at_minutes(conn, DEFAULT_MIN_MINUTES)["mean_r_full"].iloc[0]
    at_900 = eda.reliability_at_minutes(conn, eda.COMPARISON_CUTOFF)["mean_r_full"].iloc[0]
    rule = reliability_rule(data)
    counts = eda.minutes_threshold_table(conn, (DEFAULT_MIN_MINUTES, eda.COMPARISON_CUTOFF))
    current, stricter = counts.iloc[0], counts.iloc[1]

    pooled, within = correlation_matrices(conn)
    summary = correlation_summary(pooled, within)

    points = eda.team_level_correlations(conn).set_index("relationship").loc["npxg_difference vs points"]
    teams = team_fit(conn)
    middle = teams.iloc[eda.TEAM_EXTREMES:-eda.TEAM_EXTREMES]
    middle_r = float(np.corrcoef(middle["npxg_difference"], middle["points"])[0, 1])
    under, over = teams.loc[teams["gap"].idxmin()], teams.loc[teams["gap"].idxmax()]

    # "keep rising up to 1,200" holds while the mean rises at every computed threshold; scripts/run_app_check.py
    # checks that, the page just shows the text.
    top_threshold = int(data["means"]["threshold"].max())

    return {
        "players": (
            f"Positions differ a lot, so every rank is within the position group: median npxG per 90 is "
            f"{eda._group_median(stats, eda.STRIKER, 'npxg'):.2f} for strikers and "
            f"{eda._group_median(stats, eda.CENTER_BACK, 'npxg'):.2f} for center backs, and "
            f"{FINDING_GROUP_NAMES[first['position_group']]} ({first['median']:.2f}) and "
            f"{FINDING_GROUP_NAMES[second['position_group']]} ({second['median']:.2f}) make the most "
            "progressive passes."),
        "distributions": (
            f"{int(overall['n_flags'])} values lie far from the rest of their group (beyond "
            f"{eda.OUTLIER_IQR_MULTIPLE} × IQR); they are kept, because only {overall['share_600_900']:.0%} come from "
            f"players with {DEFAULT_MIN_MINUTES}–{eda.OUTLIER_MINUTES_BAND} minutes, who are "
            f"{overall['pool_share_600_900']:.0%} of the pool."),
        "reliability": (
            f"Metrics get more dependable with more minutes and keep rising up to {top_threshold:,} minutes: "
            f"mean reliability is {at_600:.2f} "
            f"at {DEFAULT_MIN_MINUTES} minutes and {at_900:.2f} at {eda.COMPARISON_CUTOFF}; passing and "
            "progression are the most repeatable, shooting, chance creation and defending the least."),
        "why_600": (
            f"Why {DEFAULT_MIN_MINUTES}: measured at the {DEFAULT_MIN_MINUTES} threshold (about "
            f"{sampled_minutes(data, DEFAULT_MIN_MINUTES):.0f} minutes actually sampled), mean reliability was "
            f"{rule['at_600']:.3f}, below the {RULE_MIN_RELIABILITY:.2f} the rule set in advance required, and the "
            f"gain to {eda.COMPARISON_CUTOFF} was {rule['gain']:.3f}, not below {RULE_MAX_GAIN:.2f}. "
            f"{DEFAULT_MIN_MINUTES} was kept as a trade-off: a {eda.COMPARISON_CUTOFF}-minute cutoff would drop "
            f"{current['total'] - stricter['total']} of {current['total']} players, including "
            f"{current[eda.STRIKER] - stricter[eda.STRIKER]} of {current[eda.STRIKER]} strikers, so the app "
            "marks the less dependable metrics instead."),
        "correlations": (
            f"Mixing positions distorts correlations: across all {summary['pairs']} metric pairs the average "
            f"strength is {summary['mean_pooled']:.2f} pooled and {summary['mean_within']:.2f} within positions "
            f"(pooled is stronger for {summary['stronger_pooled']}), and for some pairs the sign flips or a link "
            "disappears."),
        "teams": (
            f"Chance quality tracks results: across the {len(teams)} clubs, npxG difference and points have "
            f"r = {signed(points['pearson_r'])}, but the extreme clubs drive much of it (r = {signed(middle_r)} "
            "without the top two and bottom two)."),
        "teams_gaps": (
            f"Furthest above the line: {club_name(over['team'])} ({over['points']} points, "
            f"{over['expected_points']:.1f} expected); furthest below: {club_name(under['team'])} "
            f"({under['points']} points, {under['expected_points']:.1f} expected)."),
        "data_quality": (
            "Minutes come from corrected lineup stints and every metric total matches the raw events (checked when "
            "the database is built); this is what is missing or left out, and what was done about it."),
    }

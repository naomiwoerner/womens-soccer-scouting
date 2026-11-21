"""Explore the data: the main EDA findings as short sections (one takeaway, one chart each), then the full
data table in a pop-up.

Layout only; the numbers, texts and charts come from src/explore.py (which uses src/eda.py), cached in
app/shared.py. ?section=<id> (the Overview's "Did you know?" link) scrolls to that section.
"""

import logging

import pandas as pd
import streamlit as st

from app.shared import (
    explore_correlations,
    explore_data_quality,
    explore_distribution,
    explore_points,
    explore_reliability,
    explore_takeaways,
    explore_team_fig,
    get_connection,
    profile_card_data,
    profile_player_options,
    scroll_to_section,
)
from src.explore import (
    ALL_POSITIONS,
    METRIC_ORDER,
    POOLED,
    RELIABILITY_STEPS,
    SECTION_IDS,
    SECTIONS,
    clicked_player_id,
    WITHIN,
    correlation_fig,
    data_quality_html,
    pair_table_html,
    players_scatter_fig,
    reliability_bars_fig,
    reliability_lines_fig,
    sampled_caption,
)
from src.fit import DEFAULT_MIN_MINUTES, OUTFIELD_GROUPS, SEASON_COLUMNS
from src.fit_finder import SHORT_METRIC_NAMES
from src.theme import note

logger = logging.getLogger(__name__)
state = st.session_state
HEADINGS = dict(SECTIONS)
CHART_CONFIG = {"displayModeBar": False}
POSITIONS = (ALL_POSITIONS, *OUTFIELD_GROUPS)


def metric_name(metric: str) -> str:
    return SHORT_METRIC_NAMES[metric]


def open_clicked_player(event) -> None:
    """A click on a player's dot opens her profile (customdata[0] is her id)."""
    points = event.selection.points if event and event.selection else []
    player_id = clicked_player_id(points[0].get("customdata")) if points else None
    if player_id is not None:
        st.switch_page("views/player_profile.py", query_params={"player": player_id})


def section(section_id: str, takeaway_key: str | None = None):
    """Open a section: its container (the scroll target), heading and one-sentence takeaway."""
    container = st.container(key=f"section_{section_id}")
    with container:
        st.header(HEADINGS[section_id], anchor=False)
        if takeaway_key:
            st.markdown(explore_takeaways()[takeaway_key])
    return container


def players() -> None:
    with section("players", "players"), st.container(border=True, key="panel_explore_players"):
        x_column, y_column, group_column = st.columns(3)
        x_metric = x_column.selectbox("Horizontal axis", METRIC_ORDER, index=METRIC_ORDER.index("npxg"),
                                      format_func=metric_name, key="explore_x")
        y_options = [m for m in METRIC_ORDER if m != x_metric]
        default_y = "progressive_passes" if "progressive_passes" in y_options else y_options[0]
        y_metric = y_column.selectbox("Vertical axis", y_options, index=y_options.index(default_y),
                                      format_func=metric_name, key="explore_y")
        group = group_column.selectbox("Position", POSITIONS, index=POSITIONS.index("Striker"),
                                       key="explore_scatter_group")
        event = st.plotly_chart(players_scatter_fig(explore_points(), x_metric, y_metric, group), width="stretch",
                                config=CHART_CONFIG, on_select="rerun", selection_mode="points",
                                key="explore_scatter")
        st.caption(f"Each dot is one outfield player with at least {DEFAULT_MIN_MINUTES} minutes; ranks are within "
                   "her position group. Click a dot to open her profile.")
        open_clicked_player(event)


def distributions() -> None:
    with section("distributions", "distributions"), st.container(border=True, key="panel_explore_distributions"):
        metric_column, group_column, _ = st.columns(3)
        metric = metric_column.selectbox("Metric", METRIC_ORDER, index=METRIC_ORDER.index("progressive_passes"),
                                         format_func=metric_name, key="explore_distribution_metric")
        group = group_column.selectbox("Position", POSITIONS, index=POSITIONS.index("Full Back/Wing Back"),
                                       key="explore_distribution_group")
        event = st.plotly_chart(explore_distribution(metric, group), width="stretch", config=CHART_CONFIG,
                                on_select="rerun", selection_mode="points", key="explore_distribution")
        st.caption("The box spans the middle half of each group, the line is its median; dots are players. "
                   "Click a dot to open her profile.")
        open_clicked_player(event)


def reliability() -> None:
    data = explore_reliability()
    with section("reliability", "reliability"), st.container(border=True, key="panel_explore_reliability"):
        slider_column, minutes_column = st.columns([2, 3], vertical_alignment="bottom")
        step = slider_column.select_slider("Minutes threshold", RELIABILITY_STEPS, value=DEFAULT_MIN_MINUTES,
                                           format_func=lambda t: f"{t:,}", key="explore_threshold")
        minutes_column.caption(sampled_caption(data, step).capitalize())
        lines_column, bars_column = st.columns(2, gap="medium")
        with lines_column:
            st.plotly_chart(reliability_lines_fig(data, step), width="stretch", config=CHART_CONFIG,
                            key="explore_reliability_lines")
            st.caption("One line per metric in its group colour; deep teal is the mean of all 16, the teal ring the slider's threshold.")
        with bars_column:
            st.plotly_chart(reliability_bars_fig(data, step), width="stretch", config=CHART_CONFIG,
                            key="explore_reliability_bars")
            st.caption("Whiskers: 10–90% of 200 random match draws. Tiers: high from 0.70, low below 0.55.")
        note(explore_takeaways()["why_600"])


def correlations() -> None:
    pooled, within = explore_correlations()
    with section("correlations", "correlations"), st.container(border=True, key="panel_explore_correlations"):
        scope = st.segmented_control("Players", (POOLED, WITHIN), default=POOLED, key="explore_scope",
                                     label_visibility="collapsed") or POOLED
        heatmap_column, table_column = st.columns([3, 2], gap="medium")
        with heatmap_column:
            st.plotly_chart(correlation_fig(pooled, within, scope), width="stretch", config=CHART_CONFIG,
                            key="explore_heatmap")
        with table_column:
            st.html(pair_table_html(pooled, within))
            st.caption("Outlined on the heatmap: the first two pairs, where the sign flips or pooling hides "
                       "the link. Spearman r over the 14 metrics; hover a cell for both values.")


def teams() -> None:
    with section("teams", "teams"), st.container(border=True, key="panel_explore_teams"):
        st.plotly_chart(explore_team_fig(), width="stretch", config=CHART_CONFIG, key="explore_teams")
        st.caption(explore_takeaways()["teams_gaps"])


def data_quality() -> None:
    table, notes = explore_data_quality()
    with section("data_quality", "data_quality"), st.container(border=True, key="panel_explore_quality"):
        st.html(data_quality_html(table))
        st.subheader("Caveats", anchor=False)
        st.markdown("\n".join(f"- {text}" for text in notes))


@st.cache_data(show_spinner=False)
def full_table() -> tuple[pd.DataFrame, list[int]]:
    """Return every player in the pool (A-Z, as in the player picker) with all her numbers, and her ids."""
    everyone = profile_player_options(None)
    ids = [int(pid) for pid in everyone["player_id"]]
    cards = {c["player_id"]: c for row in profile_card_data(tuple(ids)).values() for c in row}
    columns = ", ".join(["player_id", "goals", "assists", *(SEASON_COLUMNS[m] for m in METRIC_ORDER)])
    season = pd.read_sql_query(f"SELECT {columns} FROM player_season_p90", get_connection()).set_index("player_id")
    rows = []
    for pid in ids:
        card, numbers = cards[pid], season.loc[pid]
        rows.append({
            "Player": card["name"], "Position": card["group"], "Club": card["clubs"], "Nationality": card["country"],
            "Minutes": int(card["minutes"]), "Matches": int(card["matches"]),
            "Goals": int(numbers["goals"]), "Assists": int(numbers["assists"]),
            **{SHORT_METRIC_NAMES[m]: round(float(numbers[SEASON_COLUMNS[m]]), 2) for m in METRIC_ORDER},
            "Strongest area": card["strongest"], "Weakest area": card["weakest"],
        })
    return pd.DataFrame(rows), ids


@st.dialog("All players", width="large", icon=":material/table_view:")
def data_table_dialog() -> None:
    table, ids = full_table()
    position_column, search_column = st.columns([1, 2])
    position = position_column.selectbox("Position", POSITIONS, key="explore_position")
    search = search_column.text_input("Search", key="explore_search", placeholder="Player, club or nationality")
    keep = pd.Series(True, index=table.index)
    if position != ALL_POSITIONS:
        keep &= table["Position"] == position
    if search.strip():
        needle = search.strip().casefold()
        keep &= table[["Player", "Club", "Nationality"]].apply(
            lambda row: any(needle in str(value).casefold() for value in row), axis=1)
    shown, shown_ids = table[keep].reset_index(drop=True), [pid for pid, k in zip(ids, keep) if k]
    st.caption(f"{len(shown)} of {len(table)} players · per 90 minutes except Pass accuracy (%), goals and "
               "assists · click a column heading to sort, a row to open the profile")
    event = st.dataframe(
        shown, hide_index=True, width="stretch", height=560, on_select="rerun", selection_mode="single-row",
        key="explore_table",
        column_config={
            "Minutes": st.column_config.NumberColumn(format="%d"),
            **{SHORT_METRIC_NAMES[m]: st.column_config.NumberColumn(format="%.2f") for m in METRIC_ORDER},
        },
    )
    rows = event.selection.rows if event else []
    if rows and rows[0] < len(shown_ids):
        st.switch_page("views/player_profile.py", query_params={"player": shown_ids[rows[0]]})


def full_data_table() -> None:
    with section("table"), st.container(border=True, key="panel_full_table"):
        st.caption(f"Every outfield player with at least {DEFAULT_MIN_MINUTES} minutes in the Frauen-Bundesliga "
                   "2023/24: playing time, goals and assists, and all 14 performance metrics. Filter by position, "
                   "search by name, sort any column, or download it as CSV from the table's toolbar.")
        if st.button("Open the full data table", type="primary", icon=":material/table_view:"):
            data_table_dialog()


def render() -> None:
    st.title("Explore the data", anchor=False)
    st.caption(f"The analysis behind the app: outfield players with at least {DEFAULT_MIN_MINUTES} minutes in the "
               "Frauen-Bundesliga 2023/24 (StatsBomb open data). Per 90 minutes unless stated.")
    players()
    distributions()
    reliability()
    correlations()
    teams()
    data_quality()
    full_data_table()
    target = st.query_params.get("section")
    if target in SECTION_IDS:
        scroll_to_section(target)
        del st.query_params["section"]  # scroll once; later reruns (a slider, a filter) stay where they are


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("Explore page failed")
    st.error("Something went wrong on this page. (The details are in the app's log.)")

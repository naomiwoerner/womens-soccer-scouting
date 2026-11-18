"""Explore the Data page: the full data table in a pop-up (the EDA charts follow in a later step).

Layout only; the numbers come from the database (player_season_p90) and the
same card data the Player Profile uses.
"""

import logging

import pandas as pd
import streamlit as st

from app.shared import get_connection, profile_card_data, profile_player_options
from src.fit import DEFAULT_MIN_MINUTES, OUTFIELD_GROUPS, SEASON_COLUMNS
from src.fit_finder import METRIC_CATEGORIES, SHORT_METRIC_NAMES
from src.theme import note

logger = logging.getLogger(__name__)
ALL_POSITIONS = "All positions"
METRIC_ORDER = [metric for metrics in METRIC_CATEGORIES.values() for metric in metrics]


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
    position = position_column.selectbox("Position", (ALL_POSITIONS, *OUTFIELD_GROUPS), key="explore_position")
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


def render() -> None:
    st.title("Explore the data", anchor=False)
    with st.container(border=True, key="panel_full_table"):
        st.markdown("**Full data table**")
        st.caption(f"Every outfield player with at least {DEFAULT_MIN_MINUTES} minutes in the Frauen-Bundesliga "
                   "2023/24: playing time, goals and assists, and all 14 performance metrics. Filter by position, "
                   "search by name, sort any column, or download it as CSV from the table's toolbar.")
        if st.button("Open the full data table", type="primary", icon=":material/table_view:"):
            data_table_dialog()
    note("Coming soon: distributions, correlations and team-level patterns from the EDA.")


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("Explore page failed")
    st.error("Something went wrong on this page. (The details are in the app's log.)")

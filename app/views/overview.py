"""Overview: the starting point for a scout. What the data covers, where to go, and her saved players.

Layout only; every number comes from the database or the watchlist file.
"""

import logging

import streamlit as st

from app.shared import get_connection, watchlist_entries
from src.fit import DEFAULT_MIN_MINUTES, OUTFIELD_GROUPS
from src.player_profile import GROUP_HEADINGS
from src.theme import section_label
from src.watchlist import load_watchlist

logger = logging.getLogger(__name__)

TOOLS = (
    ("views/fit_finder.py", "Fit finder", ":material/manage_search:",
     "Describe the player you need in plain words, or set the position and metric weights yourself. "
     "Get a ranked shortlist and a fact-checked scouting report."),
    ("views/player_profile.py", "Player profiles", ":material/person:",
     "Browse every player with enough minutes, sort the table, and open a profile: 14 metrics ranked within "
     "her position group, her season match by match, similar players and a side-by-side comparison."),
    ("views/about.py", "About the data", ":material/info:",
     "Where the numbers come from, what each metric means and how dependable it is over one season."),
)


def scope() -> dict[str, int]:
    conn = get_connection()
    players_by_group = dict(conn.execute(
        "SELECT position_group, COUNT(*) FROM player_season_p90 GROUP BY position_group").fetchall())
    return {
        "clubs": conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0],
        "matches": conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0],
        "players": sum(players_by_group.values()),
        "by_group": players_by_group,
    }


def render() -> None:
    st.title("Overview")
    st.caption("Frauen-Bundesliga 2023/24 · StatsBomb open event data")
    numbers = scope()

    with st.container(border=True, key="panel_scope"):
        columns = st.columns(4)
        columns[0].metric("Players in the pool", numbers["players"],
                          help=f"Outfield players with at least {DEFAULT_MIN_MINUTES} minutes.")
        columns[1].metric("Clubs", numbers["clubs"])
        columns[2].metric("Matches", numbers["matches"])
        columns[3].metric("Position groups", len(OUTFIELD_GROUPS))
        st.caption(" · ".join(f"{GROUP_HEADINGS[g]}: {numbers['by_group'].get(g, 0)}"
                              for g in GROUP_HEADINGS))

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.html(section_label("Tools"))
        for page, title, icon, text in TOOLS:
            with st.container(border=True, key=f"panel_tool_{page.split('/')[-1][:-3]}"):
                st.page_link(page, label=title, icon=icon)
                st.caption(text)
    with right:
        st.html(section_label("Watchlist"))
        with st.container(border=True, key="panel_watchlist"):
            entries = watchlist_entries(load_watchlist())
            if not entries:
                st.caption("No saved players yet. Click the star on a player card, or Add to watchlist on her profile.")
            for entry in entries:
                st.page_link("views/player_profile.py", label=entry["name"], icon=":material/star:",
                             query_params={"player": entry["player_id"]})
                st.caption(f"{entry['clubs']} · {entry['group']} · {entry['minutes']} minutes · "
                           f"strongest: {entry['strongest']}")
        saved = st.session_state.get("report")
        if saved:
            st.html(section_label("This session"))
            with st.container(border=True, key="panel_last_report"):
                report = saved["report"]
                name = report.fact_sheet["player"]["name"]
                st.page_link("views/fit_finder.py", label="Last scouting report", icon=":material/description:")
                if name:
                    st.caption(f"{name}. Reports are kept until the browser tab is closed.")


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("Overview failed")
    st.error("Something went wrong on this page. (The details are in the app's log.)")

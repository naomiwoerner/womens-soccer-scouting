"""Player Profile: one player's 14 metrics within her position group, and a comparison.

Layout only; the logic lives in src/player_profile.py.
"""

import logging
import sqlite3

import streamlit as st

from app.shared import DB_PATH, profile_data, profile_player_options
from src.fit import GROUP_LABELS, OUTFIELD_GROUPS
from src.player_profile import (
    LESS_DEPENDABLE_CHART_CAPTION,
    RADAR_CAPTION,
    comparison_options,
    comparison_table,
    header_captions,
    less_dependable_note,
    pizza_figure,
    profile_table,
    radar_figure,
    valid_choice,
)

logger = logging.getLogger(__name__)
state = st.session_state
ALL_GROUPS = "All positions"
PLAYER_KEY, GROUP_KEY, COMPARE_KEY = "profile_player", "profile_group", "profile_compare"


def choose_player():
    """Show the group filter and player picker; return (options, chosen player id or None)."""
    group = st.selectbox("Position group", [ALL_GROUPS, *OUTFIELD_GROUPS], key=GROUP_KEY)
    options = profile_player_options(None if group == ALL_GROUPS else group)
    if options.empty:
        st.info("No players with at least 600 minutes in this position group.")
        return options, None
    labels = dict(zip(options["player_id"], options["label"]))
    state[PLAYER_KEY] = valid_choice(state.get(PLAYER_KEY), options)  # reset if the filter removed her
    player_id = st.selectbox(
        "Player", list(labels), key=PLAYER_KEY, index=None, placeholder="Type a name to search",
        format_func=lambda pid: labels[pid],
    )
    return options, player_id


def header(profile: dict) -> None:
    st.header(profile["name"], anchor=False)
    st.markdown(
        f"{' / '.join(profile['teams'])} · {profile['position_group']} · "
        f"{profile['minutes']} minutes · {profile['matches']} matches"
    )
    for caption in header_captions(profile):
        st.caption(caption)


def comparison(profile: dict) -> None:
    st.subheader("Compare with…", anchor=False)
    everyone = profile_player_options(None)
    options = comparison_options(everyone, profile["position_group"], profile["player_id"])
    labels = dict(zip(options["player_id"], options["label"]))
    state[COMPARE_KEY] = valid_choice(state.get(COMPARE_KEY), options)  # reset if no longer valid
    other_id = st.selectbox(
        f"Another player from the {GROUP_LABELS[profile['position_group']]}", list(labels), key=COMPARE_KEY,
        index=None, placeholder="Choose a player to compare", format_func=lambda pid: labels[pid],
    )
    if other_id is None:
        return
    other = profile_data(int(other_id))
    if other is None:
        st.info("That player is no longer in the data.")
        return
    st.plotly_chart(radar_figure(profile, other), width="stretch", config={"displayModeBar": False})
    st.caption(RADAR_CAPTION)
    st.dataframe(comparison_table(profile, other), hide_index=True, width="stretch")


def render() -> None:
    st.title("Player Profile")
    st.caption("One player's 14 performance metrics, ranked within her position group "
               "(players with at least 600 minutes, Frauen-Bundesliga 2023/24).")
    if not DB_PATH.exists():
        st.error("The database (data/scouting.db) was not found. Rebuild it with scripts/build_db.py.")
        return
    try:
        _, player_id = choose_player()
    except sqlite3.Error:
        logger.exception("Player Profile: database read failed")
        st.error("The player list could not be read from the database.")
        return
    if player_id is None:
        st.info("Choose a player to see her profile.")
        return
    profile = profile_data(int(player_id))
    if profile is None:
        st.error("That player was not found in the data.")
        return

    header(profile)
    st.plotly_chart(pizza_figure(profile), width="stretch", config={"displayModeBar": False})
    st.caption("Each slice shows the share of her position group she ranks above (longer is better). "
               "The rings mark the boundaries between below the group, around the middle and above the group. "
               + LESS_DEPENDABLE_CHART_CAPTION)
    st.info(less_dependable_note(profile), icon=":material/info:")
    st.dataframe(profile_table(profile), hide_index=True, width="stretch")
    comparison(profile)


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("Player Profile failed")
    st.error("Something went wrong on this page. Try choosing another player. (The details are in the app's log.)")

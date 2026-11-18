"""Overview: the starting point for a scout. Find a player, and see the players she is watching.

Layout only; the numbers, search options and watchlist table come from src/overview.py.
"""

import logging

import streamlit as st

from app.shared import get_connection, profile_player_options, shortlist_component, watchlist_entries
from src.overview import meta_line, recent_watched, scope_counts, search_options, watchlist_table_html
from src.player_profile import PROFILE_HREF
from src.theme import note
from src.watchlist import load_watchlist

logger = logging.getLogger(__name__)
SEARCH_KEY = "overview_search"
EMPTY_MESSAGE = "No saved players yet. Use the ☆ on a player's profile or in the Fit finder shortlist to watch her."


def search() -> None:
    """One search box over every player in the pool (name and club); picking one opens her profile."""
    options = search_options(profile_player_options(None))
    player_id = st.selectbox("Find a player", list(options), format_func=options.get, index=None,
                             key=SEARCH_KEY, placeholder="Search a player or club",
                             label_visibility="collapsed")
    if player_id is not None:
        # Clear the box first, so coming back to the Overview does not open her profile again.
        del st.session_state[SEARCH_KEY]
        # The same ?player=<id> link as the Watchlist cards: the profile page sets her position group.
        st.switch_page("views/player_profile.py", query_params={"player": str(player_id)})


def watchlist() -> None:
    """The most recently watched players as a compact table, with a link to the full Watchlist page."""
    st.subheader("Watchlist")
    entries = watchlist_entries(load_watchlist())
    if not entries:
        note(EMPTY_MESSAGE)
        return
    shown = recent_watched(entries)
    shortlist_component(watchlist_table_html(shown, PROFILE_HREF),
                        {entry["player_id"]: entry["name"] for entry in shown}, key="overview_watchlist")
    st.page_link("views/watchlist.py", label=f"See all ({len(entries)})", icon=":material/arrow_forward:")


def render() -> None:
    st.title("Overview")
    st.caption(meta_line(scope_counts(get_connection())))
    search()
    watchlist()


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("Overview failed")
    st.error("Something went wrong on this page. (The details are in the app's log.)")

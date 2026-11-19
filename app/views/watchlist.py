"""Watchlist: the saved players as cards, in the order they were added, with a CSV download.

Layout only. The list lives in data/watchlist.json (src/watchlist.py). A card opens the player's
profile; its filled star links to ?watch=<id>, which app.py handles (removes her, shows a toast)
before this page is drawn.
"""

import logging

import streamlit as st

from app.shared import watchlist_entries
from src.player_profile import cards_grid_html, watchlist_rows
from src.theme import note
from src.watchlist import load_watchlist, watchlist_csv

logger = logging.getLogger(__name__)
EMPTY_MESSAGE = "Your watchlist is empty. Star a player on a card or her profile to save her here."


def render() -> None:
    st.title("Watchlist", anchor=False)
    entries = watchlist_entries(load_watchlist())
    if not entries:
        note(EMPTY_MESSAGE, panel=True)
        if st.button("Browse player profiles", type="primary", icon=":material/person:"):
            st.switch_page("views/player_profile.py")
        return
    count_column, download_column = st.columns([3, 1], vertical_alignment="center")
    count_column.caption(f"{len(entries)} saved player{'s' if len(entries) != 1 else ''}, in the order you added "
                         "them · click a card to open the profile, the star to remove her")
    download_column.download_button("Download watchlist (CSV)", watchlist_csv(watchlist_rows(entries)), file_name="watchlist.csv",
                                    mime="text/csv", icon=":material/download:", width="stretch")
    st.html(cards_grid_html(entries, frozenset(entry["player_id"] for entry in entries)))


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("Watchlist page failed")
    st.error("Something went wrong on this page. (The details are in the app's log.)")

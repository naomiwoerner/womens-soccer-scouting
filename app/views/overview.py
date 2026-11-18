"""Overview: the landing page. A band with the request box (hands off to the Fit finder), how it works,
scouting briefs, season leaders and one EDA finding on the left; player search and the watchlist on
the right.

Layout only; the texts, numbers and HTML come from src/overview.py, the hand-offs from app/shared.py.
"""

import logging
import random

import streamlit as st

from app.shared import (
    BRIEF_CLICKED,
    brief_cards_component,
    get_connection,
    hand_off_brief,
    hand_off_request,
    model_status,
    overview_finding,
    overview_leaders,
    profile_player_options,
    shortlist_component,
    watchlist_entries,
)
from src.overview import (
    EMPTY_REQUEST,
    FINDING_IDS,
    HEADING,
    REQUEST_PLACEHOLDER,
    STEPS,
    band_top_html,
    brief,
    brief_cards_html,
    leader_tiles_html,
    meta_line,
    model_badge_text,
    recent_watched,
    scope_counts,
    search_options,
    trust_badges,
    watchlist_table_html,
)
from src.player_profile import PROFILE_HREF
from src.theme import badges, note, status_badge
from src.watchlist import load_watchlist

logger = logging.getLogger(__name__)
FIT_FINDER = "views/fit_finder.py"
REQUEST_KEY, SEARCH_KEY, FINDING_KEY = "overview_request", "overview_search", "overview_finding"
EMPTY_MESSAGE = "No saved players yet. Use the ☆ on a player's profile or in the Fit finder shortlist to watch her."
state = st.session_state


def band() -> None:
    """The deep teal band: label and model status, the heading, the meta line, the request and the trust badges."""
    counts = scope_counts(get_connection())
    has_key, label = model_status()
    with st.container(key="overview_band"):
        st.html(band_top_html(model_badge_text(has_key, label), has_key))
        st.title(HEADING, anchor=False)
        st.caption(meta_line(counts))
        with st.form("overview_request_form", border=False):
            text_column, button_column = st.columns([5, 1], vertical_alignment="bottom")
            text_column.text_input("Describe the player you need", key=REQUEST_KEY, placeholder=REQUEST_PLACEHOLDER,
                                   label_visibility="collapsed")
            submitted = button_column.form_submit_button("Find players", type="primary", width="stretch")
        if submitted:
            text = (state.get(REQUEST_KEY) or "").strip()
            if text:
                # Enter or the button: the Fit finder gets the text and parses it on arrival.
                hand_off_request(text)
                st.switch_page(FIT_FINDER)
            st.caption(EMPTY_REQUEST)
        st.html(badges(*(status_badge(text, "verified", title=tooltip) for text, tooltip in trust_badges(counts))))


def how_it_works() -> None:
    with st.container(horizontal=True, gap="small", vertical_alignment="center", key="overview_steps"):
        for index, (icon, text) in enumerate(STEPS):
            if index:
                st.caption(":material/arrow_forward:", width="content")
            st.caption(f":material/{icon}: {text}", width="content")


def briefs() -> None:
    st.subheader("Start from a scouting brief", anchor=False)
    brief_cards_component(brief_cards_html())


def leaders() -> None:
    st.subheader("Season leaders", anchor=False)
    st.html(leader_tiles_html(overview_leaders(), PROFILE_HREF))


def did_you_know() -> None:
    st.subheader("Did you know?", anchor=False)
    finding_id = state.setdefault(FINDING_KEY, random.choice(FINDING_IDS))  # one finding per session
    with st.container(border=True, key="panel_finding"):
        st.markdown(overview_finding(finding_id))
        st.page_link("views/explore.py", label="Explore the data →")


def search() -> None:
    """One search box over every player in the pool (name and club); picking one opens her profile."""
    st.subheader("Player search", anchor=False)
    options = search_options(profile_player_options(None))
    player_id = st.selectbox("Find a player or club", list(options), format_func=options.get, index=None,
                             key=SEARCH_KEY, placeholder="Find a player or club", label_visibility="collapsed")
    if player_id is not None:
        # Clear the box first, so coming back to the Overview does not open her profile again.
        del state[SEARCH_KEY]
        # The same ?player=<id> link as the Watchlist cards: the profile page sets her position group.
        st.switch_page("views/player_profile.py", query_params={"player": str(player_id)})


def watchlist() -> None:
    """The most recently watched players as a compact list, with a link to the full Watchlist page."""
    st.subheader("Watchlist", anchor=False)
    entries = watchlist_entries(load_watchlist())
    if not entries:
        note(EMPTY_MESSAGE)
        return
    shown = recent_watched(entries)
    shortlist_component(watchlist_table_html(shown, PROFILE_HREF),
                        {entry["player_id"]: entry["name"] for entry in shown}, key="overview_watchlist")
    st.page_link("views/watchlist.py", label=f"See all ({len(entries)}) →")


def render() -> None:
    # A brief card click (stored by its callback): hand the profile to the Fit finder before drawing.
    chosen = brief(state.pop(BRIEF_CLICKED, None) or "")
    if chosen is not None:
        hand_off_brief(chosen["group"], chosen["weights"])
        st.switch_page(FIT_FINDER)
    band()
    how_it_works()
    left, right = st.columns([2, 1], gap="large")
    with left:
        briefs()
        leaders()
        did_you_know()
    with right:
        search()
        watchlist()


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("Overview failed")
    st.error("Something went wrong on this page. (The details are in the app's log.)")

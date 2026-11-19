"""Player Profile: one player's 14 metrics within her position group, and a comparison.

Layout only; the logic lives in src/player_profile.py.
"""

import logging
import sqlite3
from urllib.parse import urlencode

import streamlit as st

from app.shared import (
    DB_PATH,
    profile_card_data,
    profile_cards_html,
    profile_club_choices,
    profile_data,
    profile_match_data,
    profile_player_options,
    profile_similar,
    profile_spells,
    toggle_with_toast,
)
from src.clubs import club_name
from src.watchlist import load_watchlist
from src.fit import GROUP_LABELS, OUTFIELD_GROUPS
from src.player_profile import (
    COMPARE_NOTE,
    SEASON_METRICS_LIMIT,
    capped_season_metrics,
    PIZZA_ORDER,
    RADAR_CAPTION,
    PIZZA_CAPTION,
    PIZZA_HELP,
    SEASON_METRICS_CAPTION,
    SEASON_METRICS_HINT,
    SEASON_METRICS_LABEL,
    SIMILAR_CAPTION,
    STEPS_HINT,
    clicked_player,
    default_season_metrics,
    metric_match_figure,
    restored_season_metrics,
    player_from_query,
    clubs_label,
    player_choices,
    no_players_message,
    selected_clubs,
    start_caption,
    start_table,
    comparison_options,
    dossier_card_html,
    HEADER_COLORS,
    head_to_head_html,
    header_captions,
    metric_table_html,
    pill_rank,
    pizza_figure,
    radar_figure,
    season_caption,
    season_numbers,
    similar_card_html,
    timeline_figure,
    valid_choice,
)
from src.theme import note, rank_pill, style_figure

logger = logging.getLogger(__name__)
state = st.session_state
PLAYER_KEY, GROUP_KEY, COMPARE_KEY = "profile_player", "profile_group", "profile_compare"
VIEW_KEY, COMPARE_SAVED = "profile_view", "profile_compare_saved"
METRICS_KEY, METRICS_SAVED = "profile_season_metrics", "profile_season_metrics_saved"
VIEWS = ("Overview", "Season", "Similar players", "Compare")
ALL_CLUBS_KEY, CLUBS_KEY, TABLE_NONCE = "profile_all_clubs", "profile_clubs", "profile_table_nonce"
state.setdefault(ALL_CLUBS_KEY, True)
state.setdefault(CLUBS_KEY, [])
state.setdefault(TABLE_NONCE, 0)


def _all_clubs_changed() -> None:
    """Ticking "all clubs" clears the chips; unticking with no chip chosen keeps all clubs."""
    if state[ALL_CLUBS_KEY]:
        state[CLUBS_KEY] = []
    elif not state[CLUBS_KEY]:
        state[ALL_CLUBS_KEY] = True


def _clubs_changed() -> None:
    """Choosing a chip turns "all clubs" off; clearing every chip turns it back on."""
    state[ALL_CLUBS_KEY] = not state[CLUBS_KEY]


def club_filter() -> list[str] | None:
    """Show the club popover (all clubs, with or without a group); return the clubs, or None for all."""
    choices = profile_club_choices()
    label = clubs_label(state[ALL_CLUBS_KEY], state[CLUBS_KEY])
    with st.popover(label, icon=":material/shield:", width="stretch", key="club_filter"):
        st.checkbox("Show players from all clubs", key=ALL_CLUBS_KEY, on_change=_all_clubs_changed)
        st.pills("Clubs", choices, key=CLUBS_KEY, selection_mode="multi", format_func=club_name,
                 on_change=_clubs_changed, label_visibility="collapsed")
    return selected_clubs(state[ALL_CLUBS_KEY], state[CLUBS_KEY])


def _player_picked() -> None:
    """Picker callback: with no group chosen, set the group to hers (before drawing); the clubs stay,
    since she was picked from them."""
    player_id = state.get(PLAYER_KEY)
    if player_id is None or state.get(GROUP_KEY) is not None:
        return
    everyone = profile_player_options(None)
    match = everyone[everyone["player_id"] == player_id]
    if not match.empty:
        state[GROUP_KEY] = match["position_group"].iloc[0]


def choose_player():
    """Show the filter row; return (group, clubs, matching players, chosen player id or None).

    The player box lists the players matching the group (every group if none) and clubs; when the
    filters leave nobody, the empty-state note stands in its place.
    """
    group_column, clubs_column, player_column = st.columns(3, vertical_alignment="bottom")
    with group_column:
        group = st.selectbox("Position group", OUTFIELD_GROUPS, key=GROUP_KEY, index=None,
                             placeholder="Choose a position group")
    with clubs_column:
        clubs = club_filter()
    players = player_choices(profile_player_options(None), group, clubs)
    if players.empty:
        with player_column:
            note(no_players_message(group, state[ALL_CLUBS_KEY], state[CLUBS_KEY]))
        return group, clubs, players, None
    state[PLAYER_KEY] = valid_choice(state.get(PLAYER_KEY), players)  # reset if she no longer matches
    labels = dict(zip(players["player_id"], players["label"]))
    with player_column:
        player_id = st.selectbox("Player", list(labels), key=PLAYER_KEY, index=None,
                                 placeholder="Type a name to search", format_func=lambda pid: labels[pid],
                                 on_change=_player_picked)
    return group, clubs, players, player_id


def _row_clicked() -> None:
    """Table callback: open the clicked player's profile (runs before the widgets are drawn)."""
    key = f"profile_table_{state[TABLE_NONCE]}"
    rows = list(state[key]["selection"]["rows"]) if key in state else []
    player_id = clicked_player(state.get("profile_table_ids", []), rows)
    if player_id is not None:
        state[PLAYER_KEY] = player_id
        state[TABLE_NONCE] += 1  # a fresh table next time, so an old click is not replayed


def open_from_link() -> None:
    """Open the player from a card link (?player=<id>) before any widget is drawn, then clear the link."""
    if "player" not in st.query_params:
        return
    everyone = profile_player_options(None)
    player_id = player_from_query(st.query_params.get("player"), everyone)
    del st.query_params["player"]
    if player_id is None:
        return
    state[PLAYER_KEY] = player_id
    state[GROUP_KEY] = everyone.loc[everyone["player_id"] == player_id, "position_group"].iloc[0]
    state[ALL_CLUBS_KEY], state[CLUBS_KEY] = True, []


def cards(players, group: str | None = None) -> None:
    """Show the landing cards: one scrolling row per group in players; a card opens her profile.

    The star on each card links back here with ?watch=<id>; the chosen group and clubs ride along
    in that link, so the same list comes back after the star is clicked.
    """
    back = {}
    if group is not None:
        back["group"] = group
    if not state[ALL_CLUBS_KEY] and state[CLUBS_KEY]:
        back["clubs"] = state[CLUBS_KEY]
    back_query = "&" + urlencode(back, doseq=True) if back else ""
    st.html(profile_cards_html(tuple(int(pid) for pid in players["player_id"]), tuple(load_watchlist()), back_query))


def list_from_link() -> None:
    """Restore the list's group and clubs from a card star link (&group=..&clubs=..), then clear them.

    The star itself (?watch=<id>) is handled in app.py by apply_watch_link, before the navigation.
    """
    if "group" not in st.query_params and "clubs" not in st.query_params:
        return
    group, clubs = st.query_params.get("group"), st.query_params.get_all("clubs")
    for key in ("group", "clubs"):
        if key in st.query_params:
            del st.query_params[key]
    valid = [club for club in clubs if club in profile_club_choices()]
    state[GROUP_KEY] = group if group in OUTFIELD_GROUPS else None
    state[CLUBS_KEY], state[ALL_CLUBS_KEY] = valid, not valid


def start_list(group: str, clubs: list[str] | None, players) -> None:
    """Show the matching players as cards, with the table (row click opens a profile) in an expander.
    With nobody matching, the note in the filter row says so."""
    if players.empty:
        return
    st.caption(start_caption(len(players), group, state[ALL_CLUBS_KEY], state[CLUBS_KEY]))
    cards(players, group)
    with st.expander("Show as table", expanded=False):
        state["profile_table_ids"] = [int(pid) for pid in players["player_id"]]
        st.dataframe(start_table(players), hide_index=True, width="stretch", on_select=_row_clicked,
                     selection_mode="single-row", key=f"profile_table_{state[TABLE_NONCE]}")


def headers(profile: dict, other: dict | None) -> None:
    """One full-width dossier, or (Compare view with a second player) two equal cards side by side,
    stacked on narrow screens (CSS .st-key-profile_headers in src/theme.py)."""
    if other is None:
        header(profile)
        return
    with st.container(horizontal=True, gap="medium", key="profile_headers"):
        header(profile)
        header(other, HEADER_COLORS[1], suffix="_compare")


def header(profile: dict, color: str = HEADER_COLORS[0], suffix: str = "") -> None:
    """The dossier: name and watchlist star, then the position chip, the facts we hold (club, nationality,
    minutes, matches) and the minutes bar; color fills the chip and the bar."""
    card = next(c for row in profile_card_data((profile["player_id"],)).values() for c in row)
    with st.container(border=True, key=f"panel_dossier{suffix}"):
        name_column, watch_column = st.columns([4, 1], vertical_alignment="center")
        name_column.header(profile["name"], anchor=False)
        watch_button(profile, watch_column, f"profile_watch{suffix}")
        st.html(dossier_card_html(profile, card["nationality"], profile_spells(profile["player_id"]), color))
        for caption in header_captions(profile):
            st.caption(f":material/info: {caption}")


def watch_button(profile: dict, column, key: str = "profile_watch") -> None:
    """The watchlist star toggle ("☆ Watch" / "★ Watching", secondary), showing her current state."""
    watched = profile["player_id"] in load_watchlist()
    column.button("★ Watching" if watched else "☆ Watch", key=key, on_click=toggle_with_toast,
                  args=(profile["player_id"], profile["name"]), width="stretch", type="secondary",
                  help="Remove from your watchlist" if watched else "Add to your watchlist")


def _compare_changed() -> None:
    """Keep the comparison when the Compare view is left (its box is then not drawn)."""
    state[COMPARE_SAVED] = state.get(COMPARE_KEY)


def _compare_with(player_id: int) -> None:
    """Similar players callback: fill the comparison box and switch to the Compare view."""
    state[COMPARE_KEY] = state[COMPARE_SAVED] = player_id
    state[VIEW_KEY] = "Compare"


def _open_player(player_id: int) -> None:
    """Similar players callback: open another player's profile on the Overview."""
    state[PLAYER_KEY] = player_id
    state[COMPARE_KEY] = state[COMPARE_SAVED] = None
    state[VIEW_KEY] = "Overview"


def _metrics_changed(player_id: int) -> None:
    """Bubble callback: undo a pick beyond the limit (with a toast), and keep the choice for when the
    Season view is left (its bubbles are then not drawn)."""
    saved = state.get(METRICS_SAVED) or {}
    previous = saved.get("metrics", []) if saved.get("player") == player_id else []
    metrics, blocked = capped_season_metrics(list(state[METRICS_KEY] or []), previous)
    if blocked:
        state[METRICS_KEY] = metrics
        st.toast(SEASON_METRICS_LIMIT, icon=":material/block:")
    state[METRICS_SAVED] = {"player": player_id, "metrics": metrics}


def season(profile: dict) -> None:
    player_id = profile["player_id"]
    spells = profile_spells(player_id)
    st.plotly_chart(style_figure(timeline_figure(spells)), width="stretch", config={"displayModeBar": False})
    st.caption(season_caption(spells))

    saved = state.get(METRICS_SAVED)
    if METRICS_KEY not in state or saved is None or saved.get("player") != player_id:
        state[METRICS_KEY] = restored_season_metrics(saved, player_id, default_season_metrics(profile))
        state[METRICS_SAVED] = {"player": player_id, "metrics": list(state[METRICS_KEY])}
    rows = {row["metric"]: row for row in profile["metrics"]}
    # All 14 as bubbles (the club filter's st.pills look), in the metric table's order; they wrap.
    chosen = st.pills(SEASON_METRICS_LABEL, list(PIZZA_ORDER), selection_mode="multi", key=METRICS_KEY,
                      format_func=lambda m: rows[m]["short"], on_change=_metrics_changed, args=(player_id,))
    if not chosen:
        note(SEASON_METRICS_HINT)
        return
    data = profile_match_data(player_id)
    for metric in (m for m in PIZZA_ORDER if m in chosen):  # the bubbles' order, not the click order
        st.plotly_chart(style_figure(metric_match_figure(spells, data, rows[metric])), width="stretch",
                        config={"displayModeBar": False}, key=f"season_metric_{metric}")
    st.caption(SEASON_METRICS_CAPTION)


def overview(profile: dict) -> None:
    with st.container(border=True, key="panel_season_numbers"):
        numbers = season_numbers(profile)
        for column, (label, value, help_text, under) in zip(st.columns(len(numbers)), numbers):
            column.metric(label, value, help=help_text)
            if under is not None:
                kind, text = under
                body = rank_pill(pill_rank(text)) if kind == "rank" else text
                title = f' title="{text}"' if kind == "rank" else ""
                column.html(f'<div class="tf-kpi-sub"{title}>{body}</div>')
    # Pizza and metric table in one wrapping row: side by side only where both fit (CSS in src/theme.py).
    with st.container(horizontal=True, gap="medium", key="overview_row"):
        with st.container(key="overview_pizza"):
            st.plotly_chart(style_figure(pizza_figure(profile)), width="stretch", config={"displayModeBar": False})
            st.caption(PIZZA_CAPTION, help=PIZZA_HELP)
        with st.container(key="overview_table"):
            st.html(metric_table_html(profile))  # all 14 rows, ranks as pills


def similar(profile: dict) -> None:
    st.caption(SIMILAR_CAPTION)
    players = profile_similar(profile["player_id"])
    if not players:
        note("No similar players found.")
        return
    # The same player card as the lists (no stretched link, no star), with the two actions under it.
    cards = {c["player_id"]: c for row in profile_card_data(tuple(o["player_id"] for o in players)).values()
             for c in row}
    for column, other in zip(st.columns(len(players)), players):
        with column.container(key=f"similar_{other['player_id']}", gap="small"):
            st.html(similar_card_html(cards[other["player_id"]]))
            st.caption(f"Closest on: {other['closest'][0]} and {other['closest'][1]}")
            st.button("Open profile", key=f"similar_open_{other['player_id']}", on_click=_open_player,
                      args=(other["player_id"],), width="stretch")
            st.button("Compare", key=f"similar_compare_{other['player_id']}", on_click=_compare_with,
                      args=(other["player_id"],), width="stretch")


def _comparison_choice(profile: dict):
    """Return the Compare view's options and the chosen player id (or None), read from the selector's
    session_state key (restored from COMPARE_SAVED when the view was left), so the header can use it
    before the selector is drawn."""
    options = comparison_options(profile_player_options(None), profile["position_group"], profile["player_id"])
    if COMPARE_KEY not in state:
        state[COMPARE_KEY] = state.get(COMPARE_SAVED)
    state[COMPARE_KEY] = valid_choice(state.get(COMPARE_KEY), options)  # reset if no longer valid
    return options, state[COMPARE_KEY]


def comparison(profile: dict, other: dict | None) -> None:
    options, other_id = _comparison_choice(profile)
    labels = dict(zip(options["player_id"], options["label"]))
    st.selectbox(
        f"Compare with another player from the {GROUP_LABELS[profile['position_group']]} (all clubs)",
        list(labels), key=COMPARE_KEY, index=None, placeholder="Choose a player to compare",
        format_func=lambda pid: labels[pid], help=COMPARE_NOTE, on_change=_compare_changed,
    )
    if other_id is None:
        return
    if other is None:
        note("That player is no longer in the data.")
        return
    st.plotly_chart(style_figure(radar_figure(profile, other)), width="stretch", config={"displayModeBar": False})
    st.caption(RADAR_CAPTION)
    st.html(head_to_head_html(profile, other))  # all 14 rows, the better rank bold


def render() -> None:
    st.title("Player profiles", anchor=False)
    st.caption("One player's 14 performance metrics, ranked within her position group "
               "(players with at least 600 minutes, Frauen-Bundesliga 2023/24).")
    if not DB_PATH.exists():
        st.error("The database (data/scouting.db) was not found. Rebuild it with scripts/build_db.py.")
        return
    try:
        list_from_link()
        open_from_link()
        group, clubs, players, player_id = choose_player()
    except sqlite3.Error:
        logger.exception("Player Profile: database read failed")
        st.error("The player list could not be read from the database.")
        return
    if player_id is None:
        if group is None:
            if not players.empty:
                st.caption(STEPS_HINT)
                cards(players)
        else:
            start_list(group, clubs, players)
        return
    profile = profile_data(int(player_id))
    if profile is None:
        st.error("That player was not found in the data.")
        return

    if state.get(VIEW_KEY) not in VIEWS:
        state[VIEW_KEY] = VIEWS[0]
    # The Compare view's second player, read before the header so it can split into two cards.
    other = None
    if state[VIEW_KEY] == "Compare":
        _, other_id = _comparison_choice(profile)
        other = profile_data(int(other_id)) if other_id is not None else None
    headers(profile, other)
    view = st.segmented_control("View", VIEWS, key=VIEW_KEY, label_visibility="collapsed", required=True)
    if view == "Season":
        season(profile)
    elif view == "Similar players":
        similar(profile)
    elif view == "Compare":
        comparison(profile, other)
    else:
        overview(profile)


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("Player Profile failed")
    st.error("Something went wrong on this page. Try choosing another player. (The details are in the app's log.)")

"""Streamlit-specific helpers shared by the app's pages: cached resources and data."""

import sqlite3
from functools import partial
from pathlib import Path

import streamlit as st

from src import llm
from src.eda import metric_reliability
from src.fit import DEFAULT_MIN_MINUTES
from src.fit_finder import APP_TIMEOUT_SECONDS, ParseOutcome, parse_request

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "scouting.db"


@st.cache_resource
def get_connection() -> sqlite3.Connection:
    """Return one read-only connection to scouting.db, shared across reruns and sessions.

    mode=ro makes SQLite refuse every write. check_same_thread=False because
    Streamlit runs each rerun in a worker thread.
    """
    return sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True, check_same_thread=False)


@st.cache_data(show_spinner=False)
def reliability_tiers() -> dict[str, str]:
    """Return each metric's reliability tier at 600 minutes (slow to compute, so cached)."""
    table = metric_reliability(get_connection(), DEFAULT_MIN_MINUTES)
    return dict(zip(table["metric"], table["tier"]))


def model_status() -> tuple[bool, str]:
    """Return (has_key, label): the active provider and model, or why the app is offline."""
    try:
        provider, model = llm.active_model()
        if llm.has_api_key():
            return True, f"{provider} · {model}"
        return False, f"Offline mode (no {llm.KEY_NAMES[provider]})"
    except llm.LLMError as error:
        return False, f"Offline mode ({error})"


class _NotCached(Exception):
    """Carries a parse outcome out of the cached function so Streamlit does not cache it."""

    def __init__(self, outcome: ParseOutcome):
        super().__init__("not cached")
        self.outcome = outcome


@st.cache_data(show_spinner=False, max_entries=500)
def _cached_parse(text: str, provider_model: str, has_key: bool) -> ParseOutcome:
    outcome = parse_request(text, has_key, timeout=APP_TIMEOUT_SECONDS)
    if not outcome.cacheable:
        raise _NotCached(outcome)  # exceptions are never cached
    return outcome


def parse(text: str) -> ParseOutcome:
    """Parse a request, cached by text and model.

    Cached: model answers, model rejections and offline results when no key
    is configured. Not cached: an offline fallback after a failed or
    timed-out model call, so the next click tries the model again.
    """
    has_key, label = model_status()
    try:
        return _cached_parse(text.strip(), label, has_key)
    except _NotCached as uncached:
        return uncached.outcome


@st.cache_data(show_spinner=False)
def profile_player_options(group: str | None = None):
    """Return the player picker options (Player Profile), optionally for one group."""
    from src.player_profile import player_options

    return player_options(get_connection(), group)


@st.cache_data(show_spinner=False)
def profile_data(player_id: int) -> dict | None:
    """Return one player's profile (Player Profile), or None if she is not in the pool."""
    from src.player_profile import load_profile

    return load_profile(get_connection(), player_id, reliability_tiers())


@st.cache_data(show_spinner=False)
def profile_club_choices() -> list[str]:
    """Return the clubs for the Player Profile's club filter, A-Z by display name."""
    from src.player_profile import club_choices

    return club_choices(get_connection())


@st.cache_data(show_spinner=False)
def profile_card_data(player_ids: tuple[int, ...]) -> dict[str, list[dict]]:
    """Return the landing card data per group (Player Profile) for these players."""
    from src.player_profile import card_rows, player_options

    everyone = player_options(get_connection())
    return card_rows(get_connection(), everyone[everyone["player_id"].isin(player_ids)])


@st.cache_data(show_spinner=False)
def profile_cards_html(player_ids: tuple[int, ...], watched: tuple[int, ...] = (), back_query: str = "") -> str:
    """Return the landing cards (Player Profile) for these players as HTML, with a watchlist star on every card."""
    from src.player_profile import cards_html

    return cards_html(profile_card_data(player_ids), frozenset(watched), back_query)


def watchlist_entries(ids: list[int]) -> list[dict]:
    """Return card data for the watched players, in watchlist order (unknown ids are skipped)."""
    cards = {c["player_id"]: c for row in profile_card_data(tuple(sorted(ids))).values() for c in row}
    return [cards[pid] for pid in ids if pid in cards]


@st.cache_data(show_spinner=False)
def profile_similar(player_id: int) -> list[dict]:
    """Return the most similar players in her group (Player Profile)."""
    from src.player_profile import similar_players

    return similar_players(get_connection(), player_id)


@st.cache_data(show_spinner=False)
def profile_spells(player_id: int) -> list[dict]:
    """Return her season per club, with the matches that count for availability (Player Profile)."""
    from src.player_profile import club_spells

    return club_spells(get_connection(), player_id)


@st.cache_data(show_spinner=False)
def profile_match_data(player_id: int) -> dict:
    """Return her per-match metric counts and the match scores (Player Profile, Season view)."""
    from src.player_profile import season_match_data

    return season_match_data(get_connection(), player_id)


def apply_watch_link() -> None:
    """Handle a card star (?watch=<id>) before the navigation and pages are drawn, then clear it.

    Toggles her on the watchlist and says so in a toast. Running this first (in app.py) means the
    navigation's "Watchlist (N)" and every page already show the change. Other parameters in the
    link (a list's group and clubs) are left for the page to read.
    """
    if "watch" not in st.query_params:
        return
    from src.player_profile import player_from_query

    everyone = profile_player_options(None)
    player_id = player_from_query(st.query_params.get("watch"), everyone)
    del st.query_params["watch"]
    if player_id is None:
        return
    name = everyone.loc[everyone["player_id"] == player_id, "name"].iloc[0]
    toggle_with_toast(player_id, name)


def toggle_with_toast(player_id: int, name: str) -> None:
    """Toggle her on the watchlist (src/watchlist.py) and say so in a toast: the cards' stars
    (through apply_watch_link) and the Fit finder's shortlist stars both use this."""
    from src.watchlist import toggle_watch

    if toggle_watch(player_id):
        st.toast(f"{name} added to your watchlist", icon=":material/star:")
    else:
        st.toast(f"{name} removed from your watchlist", icon=":material/star_border:")


# The Fit finder's shortlist as a Components v2 element, so a star click reaches Python as a
# trigger value in the same session (a ?watch= link would reload the page and start a new session,
# losing the request, weights, shortlist and report). The script only handles clicks on the star
# buttons ([data-watch]); the player links stay ordinary links that open her profile in a new tab.
# isolate_styles=False (set on the definition; Streamlit 1.67 ignores it at mount time) mounts it in
# the page, so the theme's .tf-shortlist styles apply.
_SHORTLIST_JS = """
export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  let root = parentElement.querySelector(":scope > .tf-shortlist-root");
  if (!root) {
    root = document.createElement("div");
    root.className = "tf-shortlist-root";
    parentElement.appendChild(root);
  }
  root.innerHTML = data;
  root.querySelectorAll("button[data-watch]").forEach((star) => {
    star.addEventListener("click", () => setTriggerValue("watch", Number(star.dataset.watch)));
  });
}
"""
_SHORTLIST_COMPONENT = st.components.v2.component("fit_finder_shortlist", js=_SHORTLIST_JS, isolate_styles=False)


def _shortlist_star_clicked(key: str, names: dict[int, str]) -> None:
    """Shortlist callback: toggle the starred player. Runs before the script, so the navigation's
    "Watchlist (N)" and the shortlist's stars already show the change."""
    player_id = (st.session_state.get(key) or {}).get("watch")
    if player_id is not None and int(player_id) in names:
        toggle_with_toast(int(player_id), names[int(player_id)])


def shortlist_component(table_html: str, names: dict[int, str], key: str = "shortlist_table") -> None:
    """Show the shortlist table (src/fit_finder.shortlist_html) with working watchlist stars.

    names maps each listed player_id to her name, for the toast.
    """
    _SHORTLIST_COMPONENT(data=table_html, key=key, height="content",
                         on_watch_change=partial(_shortlist_star_clicked, key, names))


# --- Overview: hand-offs to the Fit finder ------------------------------------------------------
# Both write the Fit finder's own session keys in this session (no link, no reload), then the Overview
# calls st.switch_page in its script body.
def hand_off_request(text: str) -> None:
    """Fill the Fit finder's request box and ask for a search, exactly as its example buttons do: on
    arrival its request_section parses the text with the same parse() (cache, offline fallback)."""
    st.session_state.request_text = text
    st.session_state.search_requested = True


def hand_off_brief(group: str, weights: dict[str, int], min_minutes: int = DEFAULT_MIN_MINUTES) -> None:
    """Start the Fit finder from a hand-built profile, as if set by hand: a new profile id with the group,
    the metrics and their Relative importance slider values; no request, no AI call, and the profile
    counts as manual (report basis "manual"; a later text search says it replaced it)."""
    from src.fit_finder import BASIS_MANUAL

    state = st.session_state
    for key in ("outcome", "parsed", "parsed_text", "report", "replaced_manual", "search_requested"):
        state.pop(key, None)
    pid = state.get("parse_id", 0) + 1
    state.parse_id = pid
    state.profile_source = BASIS_MANUAL
    state[f"group_{pid}"] = group
    state[f"min_{pid}"] = min_minutes
    state[f"metrics_{pid}"] = list(weights)
    for metric, value in weights.items():
        state[f"w_{pid}_{metric}"] = value


# The Overview's brief cards as a Components v2 element (the shortlist's pattern): a click on a card
# (button[data-brief]) reaches Python as a trigger value in this session, so the hand-off keeps the session.
_BRIEFS_JS = """
export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  let root = parentElement.querySelector(":scope > .tf-briefs-root");
  if (!root) {
    root = document.createElement("div");
    root.className = "tf-briefs-root";
    parentElement.appendChild(root);
  }
  root.innerHTML = data;
  root.querySelectorAll("button[data-brief]").forEach((card) => {
    card.addEventListener("click", () => setTriggerValue("brief", card.dataset.brief));
  });
}
"""
_BRIEFS_COMPONENT = st.components.v2.component("overview_briefs", js=_BRIEFS_JS, isolate_styles=False)
BRIEF_CLICKED = "overview_brief_clicked"  # the clicked brief's key; the Overview's script body hands it off


def _brief_clicked(key: str) -> None:
    """Brief cards callback: remember the clicked brief for the script body (which switches pages)."""
    brief = (st.session_state.get(key) or {}).get("brief")
    if brief:
        st.session_state[BRIEF_CLICKED] = str(brief)


def brief_cards_component(cards_html: str, key: str = "overview_briefs") -> None:
    """Show the brief cards (src/overview.brief_cards_html); a click stores the brief's key in BRIEF_CLICKED."""
    _BRIEFS_COMPONENT(data=cards_html, key=key, height="content", on_brief_change=partial(_brief_clicked, key))


@st.cache_data(show_spinner=False)
def overview_finding(finding_id: str) -> str:
    """Return one "Did you know?" finding (src/overview.finding); the minutes one takes about a second."""
    from src.overview import finding

    return finding(get_connection(), finding_id)


@st.cache_data(show_spinner=False)
def overview_leaders() -> list[dict]:
    """Return the season leaders (src/overview.season_leaders)."""
    from src.overview import season_leaders

    return season_leaders(get_connection())


# --- Explore the data (src/explore.py); the reliability draws take about a second, so all are cached ---
@st.cache_data(show_spinner=False)
def explore_points():
    """Return every player in the pool with the 14 metrics and her ranks (src/explore.player_points)."""
    from src.explore import player_points

    return player_points(get_connection())


@st.cache_data(show_spinner=False)
def explore_reliability() -> dict:
    """Return the reliability results at every computed threshold (src/explore.reliability_data)."""
    from src.explore import reliability_data

    return reliability_data(get_connection())


@st.cache_data(show_spinner=False)
def explore_correlations():
    """Return the pooled and within-group correlation matrices (src/explore.correlation_matrices)."""
    from src.explore import correlation_matrices

    return correlation_matrices(get_connection())


@st.cache_data(show_spinner=False)
def explore_takeaways() -> dict[str, str]:
    """Return each Explore section's takeaway (src/explore.takeaways)."""
    from src.explore import takeaways

    return takeaways(get_connection(), explore_reliability())


@st.cache_data(show_spinner=False)
def explore_distribution(metric: str, group: str):
    """Return the distribution chart of one metric with one group highlighted (src/explore.distribution_fig)."""
    from src.explore import distribution_fig

    return distribution_fig(get_connection(), metric, group, explore_points())


@st.cache_data(show_spinner=False)
def explore_team_fig():
    """Return the npxG difference vs points chart (src/explore.team_fig)."""
    from src.explore import team_fig

    return team_fig(get_connection())


@st.cache_data(show_spinner=False)
def explore_data_quality():
    """Return the data-quality table and the caveats (src/explore.data_quality_table, caveats)."""
    from src.explore import caveats, data_quality_table

    conn = get_connection()
    return data_quality_table(conn), caveats(conn)


# Scrolls the page to one section (the container .st-key-section_<id>), for the Overview's "Did you know?"
# link (?section=<id>). Charts above may still be growing, so it scrolls again shortly after.
_SCROLL_JS = """
export default function (component) {
  const { data } = component;
  const go = () => {
    const target = document.querySelector(`.st-key-section_${data}`);
    if (target) target.scrollIntoView({ block: "start" });
  };
  setTimeout(go, 150);
  setTimeout(go, 900);
}
"""
_SCROLL_COMPONENT = st.components.v2.component("explore_scroll", js=_SCROLL_JS)


def scroll_to_section(section: str) -> None:
    """Scroll the page to an Explore section once (render this after the sections)."""
    _SCROLL_COMPONENT(data=section, key="explore_scroll")

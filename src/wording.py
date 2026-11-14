"""Shared wording and display rules used by the reports and the app's pages.

One place for texts and small rules that several modules show to users, so
a rename (such as the "less dependable" wording) is a change to this file
only. Nothing here reads the database or imports Streamlit.
"""

from src.fit import players_ranked_below

# --- Levels of a metric within her position group --------------------------
# She ranks above fewer than a third of the other players (below the group),
# more than two thirds (above), or in between (around the middle).
LEVEL_BELOW, LEVEL_MIDDLE, LEVEL_ABOVE = "below the group", "around the middle of the group", "above the group"
LEVELS = (LEVEL_BELOW, LEVEL_MIDDLE, LEVEL_ABOVE)
# The level boundaries as shares of the other players she ranks above.
LEVEL_BOUNDARIES = (1 / 3, 2 / 3)


def level(percentile: float, pool_size: int) -> str:
    """Return a metric's level from the exact count of players below her.

    Below the group: she ranks above fewer than a third of the other players;
    above the group: more than two thirds; otherwise around the middle.
    Compared in whole numbers, so exact thirds are never misread.
    """
    others = pool_size - 1
    below = players_ranked_below(percentile, pool_size)
    if others == 0 or 3 * below < others:
        return LEVEL_BELOW
    if 3 * below > 2 * others:
        return LEVEL_ABOVE
    return LEVEL_MIDDLE


# --- Values -------------------------------------------------------------------
PER_90_DECIMALS = 2
PERCENT_DECIMALS = 1
PERCENT_METRICS = ("pass_completion_pct",)


def format_value(metric: str, value: float) -> tuple[str, str]:
    """Return (value, unit) as display strings for a metric's season value."""
    if metric in PERCENT_METRICS:
        return f"{value:.{PERCENT_DECIMALS}f}%", "of passes completed"
    return f"{value:.{PER_90_DECIMALS}f}", "per 90 minutes"


# --- Plain-language limitations -------------------------------------------------
def small_group_caveat(pool_size: int, group_label: str) -> str:
    """Return the limitation for a small comparison group."""
    return (
        f"Small comparison group: she is compared with only {pool_size} {group_label}, "
        "so moving up or down one place makes a big difference."
    )


def two_clubs_caveat(teams: list[str]) -> str:
    """Return the limitation for figures combined across two clubs after a mid-season move."""
    return (
        f"Two clubs in one season: her figures combine her matches for {' and '.join(teams)} "
        "after a mid-season move, so they mix her time in two different teams."
    )


# --- "Less dependable" wording (all of it, so a rename is one file) -------------------
# Fit Finder: the badge in the metric explainer and the caption under it.
LESS_DEPENDABLE_BADGE = "less dependable"
LESS_DEPENDABLE_CAPTION = (
    "Less dependable: these statistics swing a lot over a single season, for every player. "
    "Reports flag them when they mention them."
)
# Fit Finder: the note above the shortlist ({share} is a 0-1 share, {names} a list).
LOW_RELIABILITY_NOTE = (
    "{share:.0%} of the weight is on less dependable statistics ({names}). These vary a lot from "
    "one set of matches to another, so treat close scores as ties."
)
# Reports: the Limitations bullet, built as PREFIX + names [+ SHARE] [+ ", plus ..."] + SUFFIX.
LESS_DEPENDABLE_PREFIX = "Less dependable statistics: "
LESS_DEPENDABLE_SUFFIX = (
    ". Over a single season these numbers swing a lot from one set of matches to another, so treat them "
    "as rough indications. This applies to every player in the data, not just her."
)
LESS_DEPENDABLE_SHARE = ", which make up {share} of the fit score"
# Reports: the tag after a low-reliability bullet in the offline template.
LESS_DEPENDABLE_TAG = " (less dependable statistic)"
# Player Profile: the note above the table ({names} is a list) and the pizza caption.
PROFILE_LESS_DEPENDABLE_NOTE = (
    "Less dependable statistics: {names}. These vary a lot from one set of matches to another, "
    "so treat small differences as ties."
)
PROFILE_LESS_DEPENDABLE_CAPTION = (
    "Lighter slices are less dependable statistics: they swing a lot over a single season, for every player."
)

"""Logic behind the Tactical-Fit Finder page, kept free of Streamlit.

The page in app/views/fit_finder.py only lays things out; everything that
decides something lives here so scripts/run_app_check.py can test it:
parsing a request (and whether the result may be cached), turning slider
values into a requirement, telling whether the scout edited the parsed
requirement, shortlist labels and flags, and the fit-breakdown data.
"""

import math
import sqlite3
from dataclasses import dataclass, replace

import pandas as pd

from src.fit import (
    DEFAULT_MIN_MINUTES,
    FIT_SCORE_DECIMALS,
    GROUP_LABELS,
    MAX_MIN_MINUTES,
    MAX_WEIGHTED_METRICS,
    METRIC_NAMES,
    SEASON_COLUMNS,
    FitResult,
    RequirementError,
    fit_label,
    validate_requirement,
)
from src.clubs import display_teams
from src.llm import deadline_in
from src.wording import LESS_DEPENDABLE_BADGE, LESS_DEPENDABLE_CAPTION, LOW_RELIABILITY_NOTE  # noqa: F401
from src.report import (
    FACT_REWRITE_PREFIX,
    STYLE_REWRITE_PREFIX,
    ScoutingReport,
    build_fact_sheet,
    generate_report,
    offline_report,
)
from src.requirement_parser import ParseResult, offline_parse, parse_requirement

APP_TIMEOUT_SECONDS = 18.0
# Overall time budgets: every model call, retry and regeneration for one
# parse or one report must fit inside these (see src.llm.call_llm deadline).
PARSE_BUDGET_SECONDS = 20.0
REPORT_BUDGET_SECONDS = 30.0
SHORTLIST_SIZE = 10
SLIDER_MIN, SLIDER_MAX, NEW_METRIC_WEIGHT = 1, 5, 3
IMPORTANCE_LEVELS = {1: "minor", 2: "somewhat important", 3: "important", 4: "very important", 5: "most important"}
MINUTES_STEP = 50
LIMITED_MINUTES = 900
LIMITED_MINUTES_FLAG = f"< {LIMITED_MINUTES} min"
LOW_RELIABILITY_SHARE = 0.5
# (button label, request text) for the example buttons.
EXAMPLE_REQUESTS = (
    ("Pressing number 9", "A pressing number 9 who works hard off the ball and gets plenty of shots away"),
    ("Ball-playing centre-back", "A ball-playing centre-back who progresses play and is strong in the air"),
    ("Creative winger", "A creative winger who beats players 1v1 and sets up chances"),
)
# Short names for the metric picker, where long names are cut off. Display
# only: reports and the fact sheet keep METRIC_NAMES.
SHORT_METRIC_NAMES = {
    "npxg": "npxG (expected goals)",
    "np_shots": "Shots (no penalties)",
    "xa": "xA (expected assists)",
    "key_passes": "Key passes",
    "successful_dribbles": "Dribbles",
    "passes_completed": "Passes completed",
    "pass_completion_pct": "Pass accuracy (%)",
    "progressive_passes": "Progressive passes",
    "passes_into_final_third": "Passes into final third",
    "progressive_carries": "Progressive carries",
    "pressures": "Pressures",
    "ball_recoveries": "Ball recoveries",
    "tackles_interceptions": "Tackles + interceptions",
    "aerial_duels_won": "Aerial duels won",
}
# Plain-language explanations for scouts, checked against metric_definitions
# (src/metrics.py); the order is the one used in the explainer.
METRIC_EXPLANATIONS = {
    "npxg": (
        "How many goals her chances would usually produce. Each shot is rated by how often a shot like it "
        "becomes a goal: close-range shots rate high, long-range shots low. Penalties are left out."
    ),
    "np_shots": "How many shots she takes, not counting penalties. Counts attempts, not how good they were.",
    "xa": (
        "How many goals the chances she sets up for teammates would usually produce. Rated the same way as "
        "expected goals, but for the shots her passes lead to directly. It credits her for creating a good "
        "chance even if the teammate misses."
    ),
    "key_passes": "Passes that lead directly to a teammate's shot, including passes that set up a goal.",
    "successful_dribbles": "Times she takes on an opponent with the ball and gets past her.",
    "passes_completed": (
        "Passes that reach a teammate, including set pieces such as corners and free kicks. Shows how involved "
        "she is when her team has the ball."
    ),
    "pass_completion_pct": (
        "The share of her passes that reach a teammate. A high value can also mean she plays mostly safe, "
        "short passes."
    ),
    "progressive_passes": (
        "Completed passes that move the ball clearly closer to the opponent's goal. Passes played from deep "
        "in her own third of the field don't count."
    ),
    "passes_into_final_third": "Completed passes from further back that reach the attacking third of the field.",
    "progressive_carries": (
        "Times she runs with the ball and moves it clearly closer to the opponent's goal. Runs that start deep "
        "in her own third of the field don't count."
    ),
    "pressures": (
        "Times she closes down an opponent who has the ball, to force a mistake or a rushed pass. A measure of "
        "defensive work rate."
    ),
    "ball_recoveries": "Times she wins back a loose ball for her team.",
    "tackles_interceptions": "Times she wins the ball from an opponent with a tackle, or cuts out an opponent's pass.",
    "aerial_duels_won": "Headers or jumps for the ball that she wins against an opponent.",
}
# Worked examples, shown as a small caption in the explainer and appended to the tooltips.
METRIC_EXAMPLES = {
    "npxg": "0.5 means the player is expected to score half a goal per 90-minute game.",
    "xa": "0.2 means the chances she creates are expected to lead to 0.2 goals per 90-minute game.",
}
# The explainer's tabs; every allowed metric is in exactly one.
METRIC_CATEGORIES = {
    "Shooting": ("npxg", "np_shots"),
    "Creating chances": ("xa", "key_passes"),
    "Passing": ("passes_completed", "pass_completion_pct", "progressive_passes", "passes_into_final_third"),
    "Carrying": ("progressive_carries", "successful_dribbles"),
    "Defending": ("pressures", "ball_recoveries", "tackles_interceptions", "aerial_duels_won"),
}
# Shown at the bottom of the "Creating chances" tab.
CHANCE_QUALITY_NOTE = (
    "Key passes count how many chances she creates; xA measures how good those chances are. Two key passes, "
    "one leading to a long-range shot and one to an unmarked shot in front of goal, might add up to about 0.6 xA."
)
assert set(METRIC_EXPLANATIONS) == set(METRIC_NAMES), "every allowed metric needs an explanation"
assert sorted(m for ms in METRIC_CATEGORIES.values() for m in ms) == sorted(METRIC_NAMES), "one tab per metric"


def full_explanation(metric: str) -> str:
    """Return a metric's explanation with its worked example, for the slider tooltip."""
    example = METRIC_EXAMPLES.get(metric)
    return f"{METRIC_EXPLANATIONS[metric]} {example}" if example else METRIC_EXPLANATIONS[metric]
PER_90_CAPTION = "All numbers are per 90 minutes, so players with different playing time can be compared."
METRICS_LABEL = "Performance metrics"
EXPLAINER_TITLE = "What do these metrics mean?"
assert set(SHORT_METRIC_NAMES) == set(METRIC_NAMES)
OFFLINE_MODE_NOTE = "Offline mode: no API key is configured, so the offline keyword rules were used."
OFFLINE_REPORT_NOTE = "Offline mode: no API key is configured, so the offline report template was used."
EDITED_NOTE = (
    "The group or weights were edited after the request was read, so this report is based on "
    "the weights ({description}) rather than the original request."
)
MANUAL_NOTE = (
    "This report is based on the selected position and weights ({description}); "
    "no written request was used."
)
NO_REQUEST_PREFIX = "No request text was given, so the model saw the weights: "
# What a report is based on: the scout's request, a parsed request whose
# group or weights were then edited, or a profile built by hand.
BASIS_REQUEST, BASIS_EDITED, BASIS_MANUAL = "request", "edited", "manual"
BASIS_NOTES = {BASIS_EDITED: EDITED_NOTE, BASIS_MANUAL: MANUAL_NOTE}
BASIS_CAPTIONS = {
    BASIS_EDITED: "You changed the group or weights, so the report will describe the profile from the weights.",
    BASIS_MANUAL: "The report will be based on the selected position and weights.",
}
REPLACED_MANUAL_CAPTION = "The search replaced the profile you had built."


@dataclass(frozen=True)
class ParseOutcome:
    """The result of parsing one request, ready for the page.

    status is "ok" (result is set) or "rejected" (message is set). source is
    "llm" or "offline". fallback_reason says why the offline rules were used
    after a model failure, if they were. cacheable is False only for an
    offline fallback caused by a failed or timed-out model call, so the next
    click tries the model again.
    """

    status: str
    result: ParseResult | None
    message: str | None
    source: str
    fallback_reason: str | None
    cacheable: bool


OFFLINE_PREFIX = "Used the offline keyword parser. Reason: "


def parse_request(
    text: str, has_key: bool, timeout: float = APP_TIMEOUT_SECONDS, budget: float | None = PARSE_BUDGET_SECONDS
) -> ParseOutcome:
    """Parse a scout's request and decide whether the outcome may be cached.

    Without an API key the offline parser is used directly (cacheable). With
    a key, a model answer or a model rejection is cacheable; an offline
    fallback after a model failure, including a rejection by the offline
    rules, is not. Raises nothing for bad input: empty, over-long or
    out-of-scope requests come back as "rejected" with a readable message.
    budget is the overall time budget in seconds (None: no budget).

    Arguments: text is the scout's request, has_key is True when an API key is configured, and
    timeout the seconds allowed for each model attempt.
    """
    if not has_key:
        try:
            result = offline_parse(text)
        except RequirementError as error:
            return ParseOutcome("rejected", None, str(error), "offline", None, True)
        return ParseOutcome("ok", replace(result, notes=[OFFLINE_MODE_NOTE, *result.notes]),
                            None, "offline", None, True)
    try:
        deadline = None if budget is None else deadline_in(budget)
        result = parse_requirement(text, timeout=timeout, deadline=deadline)
    except RequirementError as error:
        reason = getattr(error, "fallback_reason", None)
        source = "offline" if reason else "llm"
        return ParseOutcome("rejected", None, str(error), source, reason, reason is None)
    if result.source == "llm":
        return ParseOutcome("ok", result, None, "llm", None, True)
    reason = result.notes[0][len(OFFLINE_PREFIX):] if result.notes and result.notes[0].startswith(OFFLINE_PREFIX) else None
    return ParseOutcome("ok", result, None, "offline", reason, False)


def slider_weights(weights: dict[str, float]) -> dict[str, int]:
    """Turn normalized weights back into whole slider values from 1 to 5.

    Tries the largest whole-number scale (top weight 5, then 4, ...) that
    keeps every weight's ratio exactly, so the parser's 5/4/4/3 comes back as
    5/4/4/3; if none fits, rounds against a top weight of 5.
    """
    if not weights:
        return {}
    top = max(weights.values())
    for scale in range(SLIDER_MAX, SLIDER_MIN - 1, -1):
        values = {metric: weight / top * scale for metric, weight in weights.items()}
        if all(math.isclose(v, round(v), abs_tol=1e-9) and round(v) >= SLIDER_MIN for v in values.values()):
            return {metric: int(round(v)) for metric, v in values.items()}
    return {
        metric: min(SLIDER_MAX, max(SLIDER_MIN, round(weight / top * SLIDER_MAX)))
        for metric, weight in weights.items()
    }


def weight_shares(sliders: dict[str, int]) -> dict[str, float]:
    """Return each metric's share of the total slider weight (0-1).

    Arguments: sliders maps each chosen metric to its slider value (1-5).
    """
    total = sum(sliders.values())
    return {metric: value / total for metric, value in sliders.items()} if total else {}


def requirement_from_controls(group: str, sliders: dict[str, int], min_minutes: int) -> dict:
    """Return a validated requirement from the page controls; raises RequirementError if invalid.

    Arguments: group is the chosen position group, sliders maps each chosen metric to its slider
    value (1-5) and min_minutes is the minutes setting.
    """
    if not sliders:
        raise RequirementError("Choose at least one metric to weight.")
    if len(sliders) > MAX_WEIGHTED_METRICS:
        raise RequirementError(f"Choose at most {MAX_WEIGHTED_METRICS} metrics.")
    return validate_requirement({"position_group": group, "weights": dict(sliders), "min_minutes": min_minutes})


def weights_edited(parsed: dict, group: str, sliders: dict[str, int]) -> bool:
    """Return True if the group or the weights differ from the parsed requirement.

    Weights are compared as shares, so the same proportions on another
    scale count as unchanged. The minutes setting is not compared.

    Arguments: parsed is the requirement the parser returned, group the chosen position group and
    sliders maps each chosen metric to its slider value (1-5).
    """
    if group != parsed["position_group"] or set(sliders) != set(parsed["weights"]):
        return True
    shares = weight_shares(sliders)
    return any(not math.isclose(shares[m], parsed["weights"][m], abs_tol=1e-9) for m in sliders)


def profile_hint(group: str | None, sliders: dict[str, int]) -> str | None:
    """Return the hint shown until a position and at least one metric are chosen, else None.

    Arguments: group is the chosen position group (None if none yet), and sliders maps each chosen
    metric to its slider value (1-5).
    """
    if group and sliders:
        return None
    if not group and not sliders:
        return "Pick a position on the pitch and add at least one metric to see the shortlist."
    if not group:
        return "Pick a position on the pitch (or in the list below it) to see the shortlist."
    return "Add at least one metric to see the shortlist."


def has_manual_profile(source: str, group: str | None, metrics: list[str]) -> bool:
    """Return True if the current profile was built by hand and has something in it.

    Arguments: source is how the profile was made (BASIS_MANUAL for by hand), group the chosen
    position group (or None) and metrics the chosen metrics.
    """
    return source == BASIS_MANUAL and bool(group or metrics)


def report_basis(parsed: dict | None, request: str | None) -> str:
    """Return what a report is based on: "manual" (no parse), "edited" (parse changed) or "request".

    Arguments: parsed is the requirement the parser returned (None without a parse), and request the
    request text (None without one).
    """
    if parsed is None:
        return BASIS_MANUAL
    return BASIS_EDITED if request is None else BASIS_REQUEST


def request_for_report(request_text: str | None, parsed: dict | None, group: str, sliders: dict[str, int]) -> str | None:
    """Return the original request for the report if the requirement is unchanged, else None.

    Arguments: request_text is the scout's request, parsed the requirement the parser returned (None
    without a parse), group the chosen position group and sliders maps each chosen metric to its
    slider value (1-5).
    """
    if not request_text or parsed is None or weights_edited(parsed, group, sliders):
        return None
    return request_text


def format_teams(teams: str) -> str:
    """Return a team string for display with clean club names (src.clubs): "A,B" becomes "A / B".

    Arguments: teams is a player's teams string (StatsBomb names, comma separated).
    """
    return display_teams(teams)


def format_score(score: float) -> str:
    """Return a fit score as text with one decimal, e.g. "75.3".

    Arguments: score is the fit score (0-100).
    """
    return f"{score:.{FIT_SCORE_DECIMALS}f}"


def fit_text(score: float) -> str:
    """Return the shortlist's Fit cell: label and one-decimal score, e.g. "Strong fit · 75.3/100"."""
    return f"{fit_label(score)} · {format_score(score)}/100"


def group_size(conn, group: str, min_minutes: int) -> int:
    """Return how many players in the group have at least min_minutes: the pitch's "23 players".

    Same count as FitResult.eligible_players (src/fit.py), so the pitch and the pool caption agree.

    Arguments: conn is an open connection to data/scouting.db; group is the position group;
    min_minutes the minutes setting.
    """
    row = conn.execute(
        """
        SELECT COALESCE(SUM(s.minutes >= ?), 0)
        FROM player_percentiles AS pp
        JOIN player_season_p90 AS s ON s.player_id = pp.player_id
        WHERE pp.position_group = ?
        """,
        (min_minutes, group),
    ).fetchone()
    return int(row[0])


def pool_caption(fit_result: FitResult) -> str:
    """Return the line above the shortlist, e.g. "15 strikers with at least 900 minutes · top 10 shown".

    Arguments: fit_result is the shortlist from src.fit.fit_scores.
    """
    eligible = fit_result.eligible_players
    shown = f"top {SHORTLIST_SIZE} shown" if eligible > SHORTLIST_SIZE else f"all {eligible} shown"
    return (
        f"{eligible} {GROUP_LABELS[fit_result.position_group]} with at least "
        f"{fit_result.min_minutes:,} minutes · {shown}"
    )


def low_reliability_share(weights: dict[str, float], tiers: dict[str, str]) -> float:
    """Return the share of the (normalized) weight on low-reliability metrics.

    Arguments: weights maps each metric to its normalized weight, and tiers maps each metric to its
    reliability tier ("high", "moderate" or "low").
    """
    return sum(weight for metric, weight in weights.items() if tiers.get(metric) == "low")


def low_reliability_note(weights: dict[str, float], tiers: dict[str, str]) -> str | None:
    """Return the note shown above the shortlist when most weight is on low-reliability metrics.

    Arguments: weights maps each metric to its normalized weight, and tiers maps each metric to its
    reliability tier ("high", "moderate" or "low").
    """
    share = low_reliability_share(weights, tiers)
    if share <= LOW_RELIABILITY_SHARE:
        return None
    names = ", ".join(METRIC_NAMES[m] for m in weights if tiers.get(m) == "low")
    return LOW_RELIABILITY_NOTE.format(share=share, names=names)


def shortlist_table(fit_result: FitResult) -> pd.DataFrame:
    """Return the shortlist as display rows: rank, player, team, minutes, fit label and flag.

    Arguments: fit_result is the shortlist from src.fit.fit_scores.
    """
    table = fit_result.table
    rows = [
        {
            "Rank": int(row["rank"]),
            "Player": row["player"],
            "Team": format_teams(row["team"]),
            "Minutes": int(round(row["minutes"])),
            "Fit": fit_text(row["fit_score"]),
            "Flag": LIMITED_MINUTES_FLAG if row["minutes"] < LIMITED_MINUTES else "",
        }
        for _, row in table.iterrows()
    ]
    return pd.DataFrame(rows, columns=["Rank", "Player", "Team", "Minutes", "Fit", "Flag"])


# The shortlist as an HTML table (st.dataframe cannot shrink columns to the window). Every column
# has a percentage width, so the table scales evenly with the window; Player and Team end in "…" only
# when they run out of room. The watchlist star is a narrow first column ("Watch", no visible header).
SHORTLIST_COLUMNS = ("Rank", "Player", "Team", "Minutes", "Fit", "Fit score", "Flag")
STAR_COLUMN = "Watch"
SHORTLIST_LAYOUT = (STAR_COLUMN, *SHORTLIST_COLUMNS)
# Percent. At 1440 px (table about 1100 px) Player fits the longest name in the data ("Dominique Johanna
# Anna Petrone Janssen", about 303 px) and Team the longest club pair; the right-hand columns get the
# room their content needs, so there is no empty gap between Team and Minutes.
SHORTLIST_WIDTHS = {"Watch": 3, "Rank": 5, "Player": 28, "Team": 23.5, "Minutes": 8, "Fit": 11.5,
                    "Fit score": 12, "Flag": 9}
assert set(SHORTLIST_WIDTHS) == set(SHORTLIST_LAYOUT) and sum(SHORTLIST_WIDTHS.values()) == 100
SHORTLIST_HELP = {
    "Watch": "Watchlist: click a star to add or remove her",
    "Player": "Opens her Player Profile in a new tab.",
    "Fit score": "0–100: weighted share of the group she ranks above.",
    "Flag": "Under 900 minutes played: percentiles could move with more games.",
}
STAR_ON, STAR_OFF = "★", "☆"  # the same characters as the cards (the design system's one emoji exception)


def star_button_html(player_id: int, name: str, watched: bool) -> str:
    """Return a shortlist row's watchlist star: a real <button> (keyboard and screen readers),
    ★ when she is watched, ☆ otherwise, with a matching tooltip and label.

    Arguments: player_id is the player the button toggles, name her name (for the label) and watched
    whether she is on the watchlist now.
    """
    from html import escape

    action = "Remove from your watchlist" if watched else "Add to your watchlist"
    label = f"Remove {name} from your watchlist" if watched else f"Add {name} to your watchlist"
    return (f'<button type="button" class="tf-star{" is-on" if watched else ""}" data-watch="{player_id}" '
            f'title="{action}" aria-label="{escape(label)}" aria-pressed="{"true" if watched else "false"}">'
            f'{STAR_ON if watched else STAR_OFF}</button>')


def shortlist_html(fit_result: FitResult, profile_href: str, watched: frozenset[int] = frozenset()) -> str:
    """Return the shortlist as an HTML table (shown by app/shared.shortlist_component; styles in
    src/theme.py, .tf-shortlist).

    Columns: a watchlist star (filled for the ids in watched), then rank, player (a link to her
    profile, opening in a new tab), team, minutes, fit label (as a fit badge), fit score (bar and one
    decimal) and the limited-minutes flag. Each row carries data-player-id and each cell data-col, so
    checks can read the table back.

    Arguments: fit_result is the shortlist from src.fit.fit_scores; profile_href is the link to the
    Player profile page (the player id is added to it); watched are the ids of the watched players.
    """
    from html import escape

    from src.theme import fit_badge

    widths = "".join(f'<col style="width:{SHORTLIST_WIDTHS[c]}%">' for c in SHORTLIST_LAYOUT)
    head = "".join(
        f'<th data-col="{c}"' + (f' title="{escape(SHORTLIST_HELP[c])}"' if c in SHORTLIST_HELP else "")
        + (' aria-label="Watchlist"' if c == STAR_COLUMN else "")
        + (' class="tf-num"' if c in ("Rank", "Minutes") else "") + f">{'' if c == STAR_COLUMN else c}</th>"
        for c in SHORTLIST_LAYOUT
    )
    rows = []
    for (_, row), display in zip(fit_result.table.iterrows(), shortlist_table(fit_result).itertuples(index=False)):
        player_id, score = int(row["player_id"]), round(float(row["fit_score"]), 1)
        name, team = escape(display.Player), escape(display.Team)
        cells = {
            STAR_COLUMN: star_button_html(player_id, display.Player, player_id in watched),
            "Rank": str(display.Rank),
            "Player": (f'<a href="{escape(profile_href)}{player_id}" target="_blank" rel="noopener" '
                       f'title="{name}">{name}</a>'),
            "Team": f'<span title="{team}">{team}</span>',
            "Minutes": str(display.Minutes),
            "Fit": fit_badge(fit_label(score).removesuffix(" fit")),
            "Fit score": (f'<div class="tf-bar"><span class="tf-bar-track"><span class="tf-bar-fill" '
                          f'style="width:{max(0.0, min(score, 100.0)):.1f}%"></span></span>'
                          f'<span class="tf-bar-value">{score:.1f}</span></div>'),
            "Flag": escape(display.Flag),
        }
        rows.append(f'<tr data-player-id="{player_id}">'
                    + "".join(f'<td data-col="{c}"' + (' class="tf-num"' if c in ("Rank", "Minutes") else "")
                              + f">{cells[c]}</td>" for c in SHORTLIST_LAYOUT)
                    + "</tr>")
    return (f'<div class="tf-table-wrap"><table class="tf-shortlist"><colgroup>{widths}</colgroup>'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def breakdown_caption(weights: dict[str, float]) -> str:
    """Return the line under the breakdown chart, with the first weighted metric as the example.

    E.g. "A segment's maximum is the metric's weight: non-penalty shots has 31% of the weight, so it
    gives at most 31 points, reached by the best player in the group." The points use the same rounding
    as the percentage, so the two numbers always match.

    Arguments: weights maps each weighted metric to its normalized weight.
    """
    metric, weight = next(iter(weights.items()))
    share = f"{weight:.0%}"
    return (f"A segment's maximum is the metric's weight: {METRIC_NAMES[metric]} has {share} of the weight, "
            f"so it gives at most {share[:-1]} points, reached by the best player in the group.")


def breakdown(fit_result: FitResult, ranks: dict[int, dict[str, str]] | None = None) -> pd.DataFrame:
    """Return each shortlisted player's fit score split by weighted metric.

    One row per player and metric with contribution = 100 x normalized
    weight x percentile (a player's contributions add up to her fit score)
    and her plain rank in the 600-minute pool, e.g. "#2 of 23 strikers",
    from ranks (src.report.rank_texts); without it the rank is left blank.

    Arguments: fit_result is the shortlist from src.fit.fit_scores; ranks are each player's rank
    texts per metric (from src.report.rank_texts), for the hover, or None.
    """
    ranks = ranks or {}
    rows = []
    for _, row in fit_result.table.iterrows():
        for metric, weight in fit_result.weights.items():
            percentile = row[f"{SEASON_COLUMNS[metric]}_pctl"]
            rows.append(
                {
                    "rank": int(row["rank"]),
                    "player": row["player"],
                    "metric": metric,
                    "metric_name": METRIC_NAMES[metric],
                    "weight": weight,
                    "percentile": percentile,
                    "contribution": 100 * weight * percentile,
                    "rank_phrase": ranks.get(int(row["player_id"]), {}).get(metric, ""),
                }
            )
    return pd.DataFrame(rows)


def empty_shortlist_message(fit_result: FitResult) -> str | None:
    """Return a helpful message when no player meets the minutes setting, else None.

    Arguments: fit_result is the shortlist from src.fit.fit_scores.
    """
    if fit_result.eligible_players:
        return None
    return (
        f"No {GROUP_LABELS[fit_result.position_group]} have at least {fit_result.min_minutes} minutes. "
        f"Lower the minimum minutes (the reference pool has {fit_result.pool_size} players with 600 or more)."
    )


def write_report(
    conn: sqlite3.Connection,
    request_text: str | None,
    fit_result: FitResult,
    player_id: int,
    has_key: bool,
    timeout: float = APP_TIMEOUT_SECONDS,
    budget: float | None = REPORT_BUDGET_SECONDS,
    basis: str = BASIS_REQUEST,
) -> ScoutingReport:
    """Return a scouting report; without an API key, the offline template with a clear note.

    budget is the overall time budget in seconds (None: no budget). basis
    says what the report is based on (see report_basis): for "edited" and
    "manual" (request_text is None), the note says the report is based on
    the position and weights rather than a written request.

    Arguments: conn is an open connection to data/scouting.db; request_text is the scout's request
    (None without one); fit_result is the shortlist from src.fit.fit_scores; player_id is the
    shortlisted player to report on; has_key is True when an API key is configured; timeout is the
    seconds allowed per model attempt.
    """
    if not has_key:
        fallback = offline_report(build_fact_sheet(conn, fit_result, player_id))
        return replace(fallback, notes=[OFFLINE_REPORT_NOTE])
    deadline = None if budget is None else deadline_in(budget)
    report = generate_report(conn, request_text, fit_result, player_id, timeout=timeout, deadline=deadline)
    if basis in BASIS_NOTES:
        notes = [
            BASIS_NOTES[basis].format(description=note[len(NO_REQUEST_PREFIX):].rstrip("."))
            if note.startswith(NO_REQUEST_PREFIX) else note
            for note in report.notes
        ]
        report = replace(report, notes=notes)
    return report


def capitalise(text: str) -> str:
    """Return text with its first letter upper-cased (for report bullets); the rest is unchanged."""
    return text[:1].upper() + text[1:]


AI_SOURCE_LABEL = "Written by AI"
OFFLINE_SOURCE_LABEL = "Standard template (AI unavailable)"


def report_source_label(report: ScoutingReport) -> tuple[str, str | None]:
    """Return the source pill's text and hover tooltip: "Written by AI" (provider and model in the
    tooltip) or "Standard template (AI unavailable)".

    Arguments: report is the ScoutingReport to label.
    """
    if report.source == "llm":
        return AI_SOURCE_LABEL, f"{report.provider} · {report.model}"
    return OFFLINE_SOURCE_LABEL, None


REWRITE_NOTE_PREFIXES = (FACT_REWRITE_PREFIX, STYLE_REWRITE_PREFIX)


def header_notes(report: ScoutingReport) -> list[str]:
    """Return the notes shown under the report header: the template-fallback reason and the basis
    notes (e.g. the model saw the weights). The rewrite notes ("The first draft failed the fact
    check…", "The first draft broke the style rules…") stay on the report for the evaluation
    (scripts/run_evaluation.py reads them) but are not shown to the scout."""
    return [note for note in report.notes if not note.startswith(REWRITE_NOTE_PREFIXES)]


def key_numbers_html(fact_sheet: dict) -> str:
    """Return the report's key numbers as one row of pills (styles: .tf-keynums in src/theme.py).

    Requested metrics in weight order, then her real weaknesses after a small "Weak spots" label.
    Each pill: the metric's group-colour dot, its short name, the value and the rank pill "#k / N".
    The only place a report shows exact values and ranks.

    Arguments: fact_sheet is the report's fact sheet (src.report.build_fact_sheet).
    """
    from html import escape

    from src.theme import METRIC_GROUP_COLORS, rank_pill

    category = {metric: name for name, metrics in METRIC_CATEGORIES.items() for metric in metrics}

    def pill(item: dict) -> str:
        color = METRIC_GROUP_COLORS[category[item["metric"]]]["color"]
        value = item["value"] if item["value"].endswith("%") else f"{item['value']} per 90"
        return (f'<span class="tf-keynum"><span class="tf-dot" style="background:{color}"></span>'
                f'{escape(SHORT_METRIC_NAMES[item["metric"]])} <span class="tf-keynum-value">{escape(value)}</span>'
                f'{rank_pill(item["rank_pill"])}</span>')

    items = fact_sheet["key_numbers"]
    requested = [pill(item) for item in items if item["kind"] == "requested"]
    weak = [pill(item) for item in items if item["kind"] == "weakness"]
    # The label and its pills wrap together, so "Weak spots" never ends a row on its own.
    weak_group = (f'<span class="tf-keynums-weak"><span class="tf-keynums-label">Weak spots</span>{"".join(weak)}</span>'
                  if weak else "")
    return f'<div class="tf-keynums">{"".join(requested)}{weak_group}</div>'


def link_compared_players(text: str, fact_sheet: dict, href: str) -> str:
    """Return report text with each compared player's full name as a markdown link to her profile.

    Arguments: text is the report text, fact_sheet the report's fact sheet (for the compared
    players' names and ids) and href the link to the Player profile page (the player id is added to
    it).
    """
    for other in fact_sheet.get("comparison") or []:
        text = text.replace(other["name"], f"[{other['name']}]({href}{other['player_id']})")
    return text


MINUTES_RANGE = (DEFAULT_MIN_MINUTES, MAX_MIN_MINUTES)

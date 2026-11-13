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
    rank_phrase,
    validate_requirement,
)
from src.llm import deadline_in
from src.report import ScoutingReport, build_fact_sheet, generate_report, offline_report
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
# Short names for the metric picker, where long names are cut off.
SHORT_METRIC_NAMES = {
    "np_shots": "Shots (non-pen.)",
    "npxg": "npxG",
    "xa": "xA",
    "key_passes": "Key passes",
    "passes_completed": "Passes completed",
    "pass_completion_pct": "Pass completion %",
    "progressive_passes": "Progressive passes",
    "passes_into_final_third": "Final-third passes",
    "progressive_carries": "Progressive carries",
    "successful_dribbles": "Dribbles completed",
    "pressures": "Pressures",
    "tackles_interceptions": "Tackles + interceptions",
    "ball_recoveries": "Ball recoveries",
    "aerial_duels_won": "Aerial duels won",
}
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
    """Return each metric's share of the total slider weight (0-1)."""
    total = sum(sliders.values())
    return {metric: value / total for metric, value in sliders.items()} if total else {}


def requirement_from_controls(group: str, sliders: dict[str, int], min_minutes: int) -> dict:
    """Return a validated requirement from the page controls; raises RequirementError if invalid."""
    if not sliders:
        raise RequirementError("Choose at least one metric to weight.")
    if len(sliders) > MAX_WEIGHTED_METRICS:
        raise RequirementError(f"Choose at most {MAX_WEIGHTED_METRICS} metrics.")
    return validate_requirement({"position_group": group, "weights": dict(sliders), "min_minutes": min_minutes})


def weights_edited(parsed: dict, group: str, sliders: dict[str, int]) -> bool:
    """Return True if the group or the weights differ from the parsed requirement.

    Weights are compared as shares, so the same proportions on another
    scale count as unchanged. The minutes setting is not compared.
    """
    if group != parsed["position_group"] or set(sliders) != set(parsed["weights"]):
        return True
    shares = weight_shares(sliders)
    return any(not math.isclose(shares[m], parsed["weights"][m], abs_tol=1e-9) for m in sliders)


def profile_hint(group: str | None, sliders: dict[str, int]) -> str | None:
    """Return the hint shown until a position and at least one metric are chosen, else None."""
    if group and sliders:
        return None
    if not group and not sliders:
        return "Pick a position on the pitch and add at least one metric to see the shortlist."
    if not group:
        return "Pick a position on the pitch (or in the list below it) to see the shortlist."
    return "Add at least one metric to see the shortlist."


def has_manual_profile(source: str, group: str | None, metrics: list[str]) -> bool:
    """Return True if the current profile was built by hand and has something in it."""
    return source == BASIS_MANUAL and bool(group or metrics)


def report_basis(parsed: dict | None, request: str | None) -> str:
    """Return what a report is based on: "manual" (no parse), "edited" (parse changed) or "request"."""
    if parsed is None:
        return BASIS_MANUAL
    return BASIS_EDITED if request is None else BASIS_REQUEST


def request_for_report(request_text: str | None, parsed: dict | None, group: str, sliders: dict[str, int]) -> str | None:
    """Return the original request for the report if the requirement is unchanged, else None."""
    if not request_text or parsed is None or weights_edited(parsed, group, sliders):
        return None
    return request_text


def format_teams(teams: str) -> str:
    """Return a team string for display: "A,B" (a mid-season move) becomes "A / B"."""
    return " / ".join(part.strip() for part in teams.split(",") if part.strip())


def format_score(score: float) -> str:
    return f"{score:.{FIT_SCORE_DECIMALS}f}"


def fit_text(score: float) -> str:
    """Return the shortlist's Fit cell: label and one-decimal score, e.g. "Strong fit · 75.3/100"."""
    return f"{fit_label(score)} · {format_score(score)}/100"


def pool_caption(fit_result: FitResult) -> str:
    """Return the line above the shortlist, e.g. "15 strikers with at least 900 minutes · top 10 shown"."""
    eligible = fit_result.eligible_players
    shown = f"top {SHORTLIST_SIZE} shown" if eligible > SHORTLIST_SIZE else f"all {eligible} shown"
    return (
        f"{eligible} {GROUP_LABELS[fit_result.position_group]} with at least "
        f"{fit_result.min_minutes:,} minutes · {shown}"
    )


def low_reliability_share(weights: dict[str, float], tiers: dict[str, str]) -> float:
    """Return the share of the (normalized) weight on low-reliability metrics."""
    return sum(weight for metric, weight in weights.items() if tiers.get(metric) == "low")


def low_reliability_note(weights: dict[str, float], tiers: dict[str, str]) -> str | None:
    """Return the note shown above the shortlist when most weight is on low-reliability metrics."""
    share = low_reliability_share(weights, tiers)
    if share <= LOW_RELIABILITY_SHARE:
        return None
    names = ", ".join(METRIC_NAMES[m] for m in weights if tiers.get(m) == "low")
    return (
        f"{share:.0%} of the weight is on less dependable statistics ({names}). These vary a lot from "
        "one set of matches to another, so treat close scores as ties."
    )


def shortlist_table(fit_result: FitResult) -> pd.DataFrame:
    """Return the shortlist as display rows: rank, player, team, minutes, fit label and flag."""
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


def breakdown(fit_result: FitResult, at_lowest: dict[str, int] | None = None) -> pd.DataFrame:
    """Return each shortlisted player's fit score split by weighted metric.

    One row per player and metric with contribution = 100 x normalized
    weight x percentile (a player's contributions add up to her fit score)
    and the rank phrase within the 600-minute pool. at_lowest
    (src.report.players_at_lowest) tells ties for lowest from outright lowest.
    """
    at_lowest = at_lowest or {}
    label = GROUP_LABELS[fit_result.position_group]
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
                    "rank_phrase": rank_phrase(
                        percentile, fit_result.pool_size, label,
                        tied_for_lowest=percentile == 0 and at_lowest.get(metric, 0) > 1,
                    ),
                }
            )
    return pd.DataFrame(rows)


def empty_shortlist_message(fit_result: FitResult) -> str | None:
    """Return a helpful message when no player meets the minutes setting, else None."""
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


def report_source_label(report: ScoutingReport) -> str:
    """Return "AI model (provider, model)" or "Offline template"."""
    if report.source == "llm":
        return f"AI model ({report.provider}, {report.model})"
    return "Offline template"


def grounding_badge(report: ScoutingReport) -> tuple[str, str]:
    """Return (label, colour) for the fact-check badge: green verified, orange warnings, red failed."""
    status = report.grounding.status if report.grounding else "not checked"
    return {
        "verified": ("Fact check: verified", "green"),
        "warnings": ("Fact check: warnings", "orange"),
        "failed": ("Fact check: failed", "red"),
    }.get(status, ("Fact check: not run", "gray"))


MINUTES_RANGE = (DEFAULT_MIN_MINUTES, MAX_MIN_MINUTES)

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
from src.report import ScoutingReport, build_fact_sheet, generate_report, offline_report
from src.requirement_parser import ParseResult, offline_parse, parse_requirement

APP_TIMEOUT_SECONDS = 18.0
SHORTLIST_SIZE = 10
SLIDER_MIN, SLIDER_MAX, NEW_METRIC_WEIGHT = 1, 5, 3
MINUTES_STEP = 50
LIMITED_MINUTES = 900
LOW_RELIABILITY_SHARE = 0.5
EXAMPLE_REQUESTS = (
    "A pressing number 9 who works hard off the ball and gets plenty of shots away",
    "A ball-playing centre-back who progresses play and is strong in the air",
    "A creative winger who beats players 1v1 and sets up chances",
)
OFFLINE_MODE_NOTE = "Offline mode: no API key is configured, so the offline keyword rules were used."
OFFLINE_REPORT_NOTE = "Offline mode: no API key is configured, so the offline report template was used."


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


def parse_request(text: str, has_key: bool, timeout: float = APP_TIMEOUT_SECONDS) -> ParseOutcome:
    """Parse a scout's request and decide whether the outcome may be cached.

    Without an API key the offline parser is used directly (cacheable). With
    a key, a model answer or a model rejection is cacheable; an offline
    fallback after a model failure, including a rejection by the offline
    rules, is not. Raises nothing for bad input: empty, over-long or
    out-of-scope requests come back as "rejected" with a readable message.
    """
    if not has_key:
        try:
            result = offline_parse(text)
        except RequirementError as error:
            return ParseOutcome("rejected", None, str(error), "offline", None, True)
        return ParseOutcome("ok", replace(result, notes=[OFFLINE_MODE_NOTE, *result.notes]),
                            None, "offline", None, True)
    try:
        result = parse_requirement(text, timeout=timeout)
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


def fit_summary(score: float, rank: int, eligible: int, group: str) -> str:
    """Return a label such as "Strong fit · #1 of 23 strikers · 78.7/100"."""
    return f"{fit_label(score)} · #{rank} of {eligible} {GROUP_LABELS[group]} · {format_score(score)}/100"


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
        f"{share:.0%} of the weight is on metrics with low reliability at 600 minutes ({names}). "
        "Rankings can change a lot with a different sample of matches, so treat close scores as ties."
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
            "Fit": fit_summary(row["fit_score"], int(row["rank"]), fit_result.eligible_players, fit_result.position_group),
            "Flag": "Limited minutes" if row["minutes"] < LIMITED_MINUTES else "",
        }
        for _, row in table.iterrows()
    ]
    return pd.DataFrame(rows, columns=["Rank", "Player", "Team", "Minutes", "Fit", "Flag"])


def breakdown(fit_result: FitResult) -> pd.DataFrame:
    """Return each shortlisted player's fit score split by weighted metric.

    One row per player and metric with contribution = 100 x normalized
    weight x percentile; a player's contributions add up to her fit score.
    """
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
) -> ScoutingReport:
    """Return a scouting report; without an API key, the offline template with a clear note."""
    if not has_key:
        fallback = offline_report(build_fact_sheet(conn, fit_result, player_id))
        return replace(fallback, notes=[OFFLINE_REPORT_NOTE])
    return generate_report(conn, request_text, fit_result, player_id, timeout=timeout)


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

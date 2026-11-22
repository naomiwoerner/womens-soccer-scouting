"""Check the app's logic (src/fit_finder.py, src/pitch.py) and smoke-test the page offline.

No real API calls: model calls are replaced by simulated replies or by a
function that fails the check if it is ever called. The page smoke test uses
streamlit.testing.v1.AppTest with no API key configured.

Run from the project root with: python scripts/run_app_check.py
"""

import json
import os
import re
import sqlite3
import sys
from dataclasses import replace
from html import unescape
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import src.llm as llm  # noqa: E402
import src.report as report_module  # noqa: E402
import src.requirement_parser as parser_module  # noqa: E402
from src import fit_finder as ff  # noqa: E402
from src import pitch  # noqa: E402
from src.fit import OUTFIELD_GROUPS, RequirementError, fit_scores  # noqa: E402

DB_PATH = PROJECT_ROOT / "data" / "scouting.db"
failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'ok' if condition else 'FAIL'}] {label}{f': {detail}' if detail else ''}")
    if not condition:
        failures.append(label)


# A model-style draft for Lea Schüller (top striker for pressures 5, npxG 4) that passes every rule
# for the model's text, so the report cases below test the app's handling, not the wording.
SCHULLER_DRAFT = {
    'verdict': 'Lea Schüller gets on the end of chances like no other striker in the group. The trade-off is that she rarely wins the ball back after pressing.',
    'player_type': 'Schüller is a penalty-box finisher who also works to close down defenders.',
    'fit_for_profile': 'Non-penalty expected goals (npxG) is where she clearly meets the request, and on pressures she meets it only partly. Compared with Vanessa Haim, Schüller is ahead on chance quality but behind on pressures.',
    'systems': 'She fits a possession side that keeps her near the box, and a high press suits her work rate off the ball.',
    'weaknesses': "Ball recoveries and successful dribbles are clear weaknesses, and key passes are a lesser one. None of them is central to a finisher's job, and all three vary a lot over one season.",
}


def badge_html(at) -> str:
    """Return the HTML of every st.html element (the theme's status badges) as one string."""
    return " ".join(element.proto.body for element in at.get("html"))


def notes(at, panel: bool | None = None) -> list[str]:
    """Return the text of every inline note (src/theme.note, which replaced st.info boxes).

    panel=True/False keeps only notes with/without the sage panel style; None keeps both.
    """
    found = []
    for body in (element.proto.body for element in at.get("html")):
        for css_class, text in re.findall(r'<div class="(tf-note[^"]*)"><span>(.*?)</span></div>', body, re.S):
            if panel is None or panel == ("tf-note-panel" in css_class):
                found.append(unescape(text))
    return found


def shortlist_html(at) -> str:
    """Return the HTML the Fit finder's shortlist component (app/shared.shortlist_component) was given."""
    return " ".join(json.loads(element.proto.json) for element in at.get("bidi_component")
                    if element.proto.component_name == "fit_finder_shortlist")


def shortlist_rows(at) -> list[dict]:
    """Return the Fit finder's HTML shortlist (src/fit_finder.shortlist_html) as one dict per row.

    Keys: player_id, each column's text ("Rank", "Player", "Team", "Minutes", "Fit", "Fit score",
    "Flag"), the star ("Watch": ★ or ☆) and its button's title, aria-label and data-watch id
    ("star_title", "star_label", "star_id"), and, for the player, her link ("href") and its target
    ("target"). Empty if no shortlist.
    """
    table = re.search(r'<table class="tf-shortlist">.*?</table>', shortlist_html(at), re.S)
    if not table:
        return []
    rows = []
    for player_id, cells in re.findall(r'<tr data-player-id="(\d+)">(.*?)</tr>', table.group(0), re.S):
        row = {"player_id": int(player_id)}
        for column, cell in re.findall(r'<td data-col="([^"]+)"[^>]*>(.*?)</td>', cells, re.S):
            row[column] = unescape(re.sub(r"<[^>]+>", "", cell)).strip()
            if column == "Player":
                row["href"] = re.search(r'href="([^"]+)"', cell).group(1)
                row["target"] = re.search(r'target="([^"]+)"', cell).group(1)
            if column == "Watch":
                row["star_title"] = re.search(r'title="([^"]+)"', cell).group(1)
                row["star_label"] = unescape(re.search(r'aria-label="([^"]+)"', cell).group(1))
                row["star_id"] = int(re.search(r'data-watch="(\d+)"', cell).group(1))
                row["star_is_button"] = cell.lstrip().startswith('<button type="button"')
        rows.append(row)
    return rows


def nav_titles(at) -> list[str]:
    """Return the navigation's page titles as this run built them (AppTest keeps them per run)."""
    return [page["page_name"] for page in at._registered_pages.values()]


def player_name(player_id: int) -> str | None:
    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        row = conn.execute("SELECT player_name FROM players WHERE player_id = ?", (player_id,)).fetchone()
    conn.close()
    return row[0] if row else None


def no_model_calls(*args, **kwargs):
    raise AssertionError("a model call was made during the offline check")


def check_controls() -> None:
    print("1. Sliders, shares and requirements")
    check("parser weights 5/4/4/3 come back exactly",
          ff.slider_weights({"a": 5 / 16, "b": 4 / 16, "c": 4 / 16, "d": 3 / 16}) == {"a": 5, "b": 4, "c": 4, "d": 3})
    check("ratio 4:2 keeps its ratio", ff.slider_weights({"a": 4 / 6, "b": 2 / 6}) == {"a": 4, "b": 2})
    check("equal weights stay equal", len(set(ff.slider_weights({"a": 0.5, "b": 0.5}).values())) == 1)
    odd = ff.slider_weights({"a": 0.7, "b": 0.3})
    check("unrepresentable ratio is rounded within 1-5", odd == {"a": 5, "b": 2}, str(odd))
    check("shares", ff.weight_shares({"a": 5, "b": 3}) == {"a": 0.625, "b": 0.375} and ff.weight_shares({}) == {})
    requirement = ff.requirement_from_controls("Striker", {"npxg": 4, "pressures": 4}, 900)
    check("controls become a validated requirement",
          requirement == {"position_group": "Striker", "weights": {"npxg": 0.5, "pressures": 0.5}, "min_minutes": 900})
    for label, args, needle in (
        ("no metrics", ("Striker", {}, 600), "at least one metric"),
        ("seven metrics", ("Striker", {m: 3 for m in ("npxg", "xa", "key_passes", "pressures", "np_shots",
                                                       "ball_recoveries", "aerial_duels_won")}, 600), "at most 6"),
        ("unknown group", ("Goalkeeper", {"npxg": 3}, 600), "position_group must be one of"),
        ("minutes out of range", ("Striker", {"npxg": 3}, 1500), "min_minutes must be from 600 to 1200"),
    ):
        try:
            ff.requirement_from_controls(*args)
            check(f"{label}: readable error", False)
        except RequirementError as error:
            check(f"{label}: readable error", needle in str(error), str(error))


def check_edits() -> None:
    print("2. Edited or not, and which request goes to the report")
    parsed = {"position_group": "Striker", "weights": {"pressures": 5 / 16, "npxg": 4 / 16, "np_shots": 4 / 16,
                                                       "ball_recoveries": 3 / 16}, "min_minutes": 600}
    sliders = {"pressures": 5, "npxg": 4, "np_shots": 4, "ball_recoveries": 3}
    check("unchanged", not ff.weights_edited(parsed, "Striker", sliders))
    check("same proportions on another scale count as unchanged",
          not ff.weights_edited({**parsed, "weights": {"a": 0.5, "b": 0.5}}, "Striker", {"a": 2, "b": 2}))
    check("group changed", ff.weights_edited(parsed, "Center Back", sliders))
    check("weight changed", ff.weights_edited(parsed, "Striker", {**sliders, "npxg": 5}))
    check("metric added", ff.weights_edited(parsed, "Striker", {**sliders, "xa": 3}))
    check("metric removed", ff.weights_edited(parsed, "Striker", {k: v for k, v in sliders.items() if k != "npxg"}))
    text = "A pressing number 9"
    check("report gets the request when unchanged", ff.request_for_report(text, parsed, "Striker", sliders) == text)
    check("report gets None when edited", ff.request_for_report(text, parsed, "Striker", {**sliders, "npxg": 1}) is None)
    check("report gets None without a parse", ff.request_for_report(text, None, "Striker", sliders) is None)
    check("report basis", (ff.report_basis(None, None), ff.report_basis(parsed, None), ff.report_basis(parsed, text))
          == ("manual", "edited", "request"))
    check("profile hint until a position and a metric are chosen",
          ff.profile_hint(None, {}).startswith("Pick a position on the pitch and add at least one metric")
          and "Pick a position" in ff.profile_hint(None, {"npxg": 3})
          and ff.profile_hint("Striker", {}) == "Add at least one metric to see the shortlist."
          and ff.profile_hint("Striker", {"npxg": 3}) is None)
    check("manual profile detection", ff.has_manual_profile("manual", "Striker", [])
          and ff.has_manual_profile("manual", None, ["npxg"]) and not ff.has_manual_profile("manual", None, [])
          and not ff.has_manual_profile("request", "Striker", ["npxg"]))


def check_display(conn) -> None:
    print("3. Labels, flags, breakdown")
    check("teams after a move, with display club names", ff.format_teams("VfL Wolfsburg WFC,Köln")
          == "VfL Wolfsburg / 1. FC Köln" and ff.format_teams("Köln") == "1. FC Köln")
    check("Fit column: label and score only", ff.fit_text(78.69) == "Strong fit · 78.7/100")
    check("label agrees with the one-decimal score", ff.fit_text(84.96) == "Excellent fit · 85.0/100"
          and ff.fit_text(84.94) == "Strong fit · 84.9/100")
    check("importance levels 1-5 named", list(ff.IMPORTANCE_LEVELS) == [1, 2, 3, 4, 5]
          and ff.IMPORTANCE_LEVELS[5] == "most important")
    tiers = {"npxg": "low", "np_shots": "low", "pressures": "moderate", "progressive_passes": "high"}
    note = ff.low_reliability_note({"npxg": 0.4, "np_shots": 0.2, "pressures": 0.4}, tiers)
    check("low-reliability note above 50%", note is not None and note.startswith("60% of the weight"), note or "")
    check("no note at exactly 50%", ff.low_reliability_note({"npxg": 0.5, "pressures": 0.5}, tiers) is None)

    requirement = {"position_group": "Striker", "weights": {"pressures": 5, "npxg": 4, "np_shots": 4,
                                                            "ball_recoveries": 3}, "min_minutes": 600}
    result = fit_scores(conn, requirement, top_n=10)
    table = ff.shortlist_table(result)
    check("shortlist columns and rows", list(table.columns) == ["Rank", "Player", "Team", "Minutes", "Fit", "Flag"]
          and len(table) == 10)
    check("Fit column has no rank or minutes", all(" · " in fit and "#" not in fit and "min" not in fit
                                                    for fit in table["Fit"]), table["Fit"].iloc[0])
    check("pool caption at 600", ff.pool_caption(result) == "23 strikers with at least 600 minutes · top 10 shown",
          ff.pool_caption(result))
    at_900 = fit_scores(conn, {**requirement, "min_minutes": 900}, top_n=10)
    check("pool caption at 900", ff.pool_caption(at_900) == "15 strikers with at least 900 minutes · top 10 shown",
          ff.pool_caption(at_900))
    check("pool caption when fewer than 10 qualify",
          ff.pool_caption(replace(at_900, eligible_players=7)) == "7 strikers with at least 900 minutes · all 7 shown")
    flagged = set(table.loc[table["Flag"] == ff.LIMITED_MINUTES_FLAG, "Player"])
    check("short flag text", ff.LIMITED_MINUTES_FLAG == "< 900 min")
    check("breakdown caption names the first weighted metric and its weight (points round like the percentage)",
          ff.breakdown_caption({"passes_completed": 0.3, "npxg": 0.7})
          == "A segment's maximum is the metric's weight: completed passes has 30% of the weight, so it gives "
             "at most 30 points, reached by the best player in the group."
          and "has 31% of the weight, so it gives at most 31 points" in ff.breakdown_caption({"pressures": 0.3125}))
    star_on = ff.star_button_html(7, "Lea Schüller", True)
    star_off = ff.star_button_html(7, "Lea Schüller", False)
    check("star buttons: real buttons with data-watch, ★/☆, tooltip and an aria-label naming her",
          star_on.startswith('<button type="button" class="tf-star is-on" data-watch="7"')
          and 'title="Remove from your watchlist"' in star_on and 'aria-label="Remove Lea Schüller from your watchlist"' in star_on
          and star_on.endswith(">★</button>") and 'aria-pressed="true"' in star_on
          and 'title="Add to your watchlist"' in star_off and 'aria-label="Add Lea Schüller to your watchlist"' in star_off
          and star_off.endswith(">☆</button>") and "is-on" not in star_off)
    check("capitalise only the first letter", ff.capitalise("non-penalty expected goals (npxG): 0.73")
          == "Non-penalty expected goals (npxG): 0.73" and ff.capitalise("") == "" and ff.capitalise("A") == "A")
    check("plain-language note above the shortlist", "less dependable statistics" in (note or "")
          and "reliability" not in (note or ""))
    expected = set(result.table.loc[result.table["minutes"] < 900, "player"])
    check("limited-minutes flag matches minutes < 900", flagged == expected and "Fenna Kalma" in flagged, str(flagged))
    parts = ff.breakdown(result)
    sums = parts.groupby("player")["contribution"].sum()
    scores = result.table.set_index("player")["fit_score"]
    check("breakdown segments add up to each fit score",
          all(abs(sums[p] - scores[p]) < 1e-9 for p in scores.index) and len(parts) == 40)
    from src.report import rank_texts
    parts = ff.breakdown(result, rank_texts(conn, "Striker"))
    kalma = parts[(parts["player"] == "Fenna Kalma") & (parts["metric"] == "np_shots")]["rank_phrase"].iloc[0]
    check("breakdown hover uses the plain rank, not a percentile", kalma == "#1 of 23 strikers", kalma)
    sheet = report_module.build_fact_sheet(conn, result, int(result.table.loc[result.table["player"] == "Fenna Kalma",
                                                                               "player_id"].iloc[0]))
    sheet_phrases = {e["metric"]: e["rank"] for e in sheet["weighted_metrics"]}
    chart_phrases = dict(zip(parts[parts["player"] == "Fenna Kalma"]["metric"],
                             parts[parts["player"] == "Fenna Kalma"]["rank_phrase"]))
    check("chart and report use the same rank phrases", chart_phrases == sheet_phrases)
    tackles = fit_scores(conn, {"position_group": "Center Back", "weights": {"tackles_interceptions": 3,
                                                                          "aerial_duels_won": 2}}, top_n=3)
    names = set(ff.breakdown(tackles)["metric_name"])
    check("'tackles + interceptions' in the chart legend, hover and picker",
          "tackles + interceptions" in names and not any(" and " in name for name in names)
          and ff.SHORT_METRIC_NAMES["tackles_interceptions"] == "Tackles + interceptions")
    from src.fit import ALLOWED_METRICS, METRIC_NAMES
    check("every allowed metric has a chip name and an explanation",
          set(ff.SHORT_METRIC_NAMES) == set(ALLOWED_METRICS) == set(ff.METRIC_EXPLANATIONS)
          and all(ff.METRIC_EXPLANATIONS[m].strip() for m in ALLOWED_METRICS))
    check("chip names are short and as specified", max(len(name) for name in ff.SHORT_METRIC_NAMES.values()) <= 24
          and ff.SHORT_METRIC_NAMES["npxg"] == "npxG (expected goals)"
          and ff.SHORT_METRIC_NAMES["pass_completion_pct"] == "Pass accuracy (%)"
          and ff.SHORT_METRIC_NAMES["successful_dribbles"] == "Dribbles")
    check("explanations are plain language", not any(word in text.lower() for text in ff.METRIC_EXPLANATIONS.values()
                                                     for word in ("percentile", "x >=", "statsbomb", "yards")))
    check("report names are unchanged", METRIC_NAMES["npxg"] == "non-penalty expected goals (npxG)"
          and METRIC_NAMES["tackles_interceptions"] == "tackles + interceptions")
    check("example buttons have short labels", all(len(label) <= 26 for label, _ in ff.EXAMPLE_REQUESTS))
    moved_group = conn.execute(
        "SELECT position_group FROM player_season_p90 WHERE teams LIKE '%,%' LIMIT 1"
    ).fetchone()[0]
    transfer = fit_scores(conn, {"position_group": moved_group, "weights": {"tackles_interceptions": 1},
                                 "min_minutes": 600}, top_n=60)
    teams = ff.shortlist_table(transfer)["Team"]
    check("a mid-season move shows both teams", any(" / " in team for team in teams))
    empty = replace(result, eligible_players=0, min_minutes=1200)
    check("empty shortlist message", "Lower the minimum minutes" in (ff.empty_shortlist_message(empty) or ""))
    check("no message for a normal shortlist", ff.empty_shortlist_message(result) is None)


def check_parse_rules() -> None:
    print("4. Parsing and what may be cached")
    reply = '{"position_group": "Striker", "weights": {"pressures": 5}, "min_minutes": 600, "notes": "ok"}'
    with mock.patch.object(parser_module, "call_llm", side_effect=[reply]) as call:
        outcome = ff.parse_request("pressing striker", has_key=True, timeout=18)
    check("model answer: cached", (outcome.status, outcome.source, outcome.cacheable) == ("ok", "llm", True))
    check("the app timeout reaches call_llm", call.call_args.kwargs.get("timeout") == 18)
    with mock.patch.object(parser_module, "call_llm", side_effect=['{"error": "Goalkeepers are excluded."}']):
        outcome = ff.parse_request("a goalkeeper", has_key=True)
    check("model rejection: cached", (outcome.status, outcome.source, outcome.cacheable, outcome.message)
          == ("rejected", "llm", True, "Goalkeepers are excluded."))
    timeout = llm.LLMError("The model did not respond within 18 seconds.")
    with mock.patch.object(parser_module, "call_llm", side_effect=[timeout]):
        outcome = ff.parse_request("pressing striker", has_key=True)
    check("timeout fallback: not cached, reason shown",
          (outcome.status, outcome.source, outcome.cacheable) == ("ok", "offline", False)
          and outcome.fallback_reason == "The model did not respond within 18 seconds.")
    with mock.patch.object(parser_module, "call_llm", side_effect=[timeout]):
        outcome = ff.parse_request("a goalkeeper", has_key=True)
    check("offline rejection after a failure: not cached, reason kept",
          (outcome.status, outcome.source, outcome.cacheable) == ("rejected", "offline", False)
          and outcome.fallback_reason == "The model did not respond within 18 seconds.")
    with mock.patch.object(parser_module, "call_llm", side_effect=["not json", "still not json"]):
        outcome = ff.parse_request("pressing striker", has_key=True)
    check("unusable replies fallback: not cached", (outcome.source, outcome.cacheable) == ("offline", False))
    with mock.patch.object(parser_module, "call_llm", no_model_calls):
        outcome = ff.parse_request("pressing striker", has_key=False)
        rejected = ff.parse_request("What's the weather?", has_key=False)
    check("no key: offline, cached, with a clear note", (outcome.source, outcome.cacheable) == ("offline", True)
          and outcome.result.notes[0] == ff.OFFLINE_MODE_NOTE)
    check("no key: rejection is readable and cached", rejected.status == "rejected" and rejected.cacheable
          and "position" in rejected.message)


def check_reports(conn) -> None:
    print("5. Reports")
    requirement = {"position_group": "Striker", "weights": {"pressures": 5, "npxg": 4}, "min_minutes": 600}
    result = fit_scores(conn, requirement, top_n=3)
    player_id = int(result.table["player_id"].iloc[0])
    with mock.patch.object(report_module, "call_llm", no_model_calls):
        report = ff.write_report(conn, None, result, player_id, has_key=False)
    check("no key: offline template with a clear note, fact-checked",
          report.source == "offline" and report.notes == [ff.OFFLINE_REPORT_NOTE] and report.grounding.status == "verified")
    check("no fact-check badge helper; one source pill: the standard template, no tooltip",
          not hasattr(ff, "grounding_badge")
          and ff.report_source_label(report) == ("Standard template (AI unavailable)", None))
    check("the key numbers block: requested metrics with dot, value and rank pill, then weak spots",
          ff.key_numbers_html(report.fact_sheet).count('class="tf-keynum"') == len(report.fact_sheet["key_numbers"])
          and 'class="tf-pill">#' in ff.key_numbers_html(report.fact_sheet)
          and "tf-dot" in ff.key_numbers_html(report.fact_sheet))
    grounded = json.dumps(SCHULLER_DRAFT)
    with mock.patch.object(report_module, "call_llm", side_effect=[grounded]) as call, \
            mock.patch.object(report_module, "active_model", return_value=("gemini", "test-model")):
        report = ff.write_report(conn, "pressing striker", result, player_id, has_key=True, timeout=18)
    check("with a key: model report, timeout passed", report.source == "llm"
          and call.call_args.kwargs.get("timeout") == 18
          and report.grounding.status == "verified"
          and ff.report_source_label(report) == ("Written by AI", "gemini · test-model"))
    linked = ff.link_compared_players(report.sections["fit_for_profile"], report.fact_sheet, "player_profile?player=")
    other = report.fact_sheet["comparison"][0]
    check("the compared player's name links to her profile",
          f"[{other['name']}](player_profile?player={other['player_id']})" in linked, linked)
    with mock.patch.object(report_module, "call_llm", side_effect=[llm.LLMError("The model did not respond within 18 seconds.")]):
        report = ff.write_report(conn, "pressing striker", result, player_id, has_key=True)
    check("timeout: offline template with the reason in the notes", report.source == "offline"
          and "did not respond within 18 seconds" in report.notes[0])


def check_pitch() -> None:
    print("6. Pitch")
    check("one zone per group in the data", set(pitch.ZONES) == set(OUTFIELD_GROUPS))
    area = sum((x1 - x0) * (y1 - y0) for rects in pitch.ZONES.values() for x0, x1, y0, y1 in rects)
    check("zones tile the pitch exactly", abs(area - pitch.WIDTH * pitch.LENGTH) < 1e-9, f"{area:.0f} m²")
    for (x, y), group in {(34, 10): "Center Back", (5, 20): "Full Back/Wing Back", (63, 40): "Full Back/Wing Back",
                          (34, 45): "Defensive/Central Midfield", (34, 70): "Attacking Midfield/Winger",
                          (5, 95): "Attacking Midfield/Winger", (34, 100): "Striker"}.items():
        check(f"({x}, {y}) is {group}", pitch.group_at(x, y) == group)
    check("off the pitch is no group", pitch.group_at(-5, 10) is None)
    figure = pitch.pitch_figure("Striker")
    traces = {trace.name: trace for trace in figure.data}
    check("one clickable trace per group, each point labelled with its group",
          set(traces) == set(OUTFIELD_GROUPS)
          and all(set(trace.customdata) == {name} and len(trace.x) > 0 for name, trace in traces.items()))
    check("every clickable point lies in its own zone",
          all(pitch.group_at(x, y) == name for name, trace in traces.items() for x, y in zip(trace.x, trace.y)))
    fills = [shape.fillcolor for shape in figure.layout.shapes if shape.fillcolor]
    check("the selected zone is highlighted", fills.count(pitch.SELECTED_FILL) == 1)
    from src.theme import CHART
    check("pitch colours follow the theme: deep teal board, stripes, muted markings, dashed zones, labels, teal selection",
          (pitch.GRASS, pitch.STRIPE, pitch.LINES, pitch.ZONE_EDGE, pitch.TEXT, pitch.SELECTED_FILL)
          == (CHART["pitch_fill"], CHART["pitch_stripe"], CHART["pitch_line"], CHART["pitch_zone"],
              CHART["pitch_label"], CHART["pitch_selected"])
          and (CHART["pitch_fill"], CHART["pitch_stripe"], CHART["pitch_line"], CHART["pitch_zone"],
               CHART["pitch_label"], CHART["pitch_selected"])
          == ("#0E3B43", "#11434C", "#5E8A90", "#2C5C64", "#B8D6D8", "#12808A"))
    shapes = figure.layout.shapes
    stripes = [shape.fillcolor for shape in shapes if shape.fillcolor in (pitch.GRASS, pitch.STRIPE)]
    zone_lines = [shape for shape in shapes if shape.line.color == pitch.ZONE_EDGE]
    check("10 flat mowing stripes, alternating; dashed zone outlines under the markings",
          stripes == [pitch.GRASS, pitch.STRIPE] * 5 and len(zone_lines) == sum(map(len, pitch.ZONES.values()))
          and all(shape.line.dash and shape.layer == "below" for shape in zone_lines)
          and all(shape.layer == "above" for shape in shapes if shape.line.color == pitch.LINES))
    check("markings include both penalty arcs and the four corner arcs (as paths)",
          sum(1 for shape in shapes if shape.type == "path") == 6)
    sized = pitch.pitch_figure("Striker", 23)
    texts = [annotation.text for annotation in sized.layout.annotations]
    check("short labels; the selected zone shows the group size ('23 players') in white",
          "Attacking mid" in texts and "Defensive mid" in texts and texts.count("Full backs") == 2
          and any(t.startswith("Strikers<br>") and "23 players" in t for t in texts)
          and all(a.font.color == pitch.SELECTED_TEXT for a in sized.layout.annotations if "23 players" in a.text)
          and pitch.size_text(1) == "1 player")
    full_backs = [a.text for a in pitch.pitch_figure("Full Back/Wing Back", 31).layout.annotations]
    wingers = [a.text for a in pitch.pitch_figure("Attacking Midfield/Winger", 36).layout.annotations]
    check("group size on both full-back flanks; for the attacking group only on 'Attacking mid'",
          sum("31 players" in t for t in full_backs) == 2
          and [t for t in wingers if "36 players" in t] == ["Attacking mid<br><span style='font-size:9.5px'>36 players</span>"])
    events = (
        ({"selection": {"points": [{"x": 34.5, "y": 100.5, "customdata": "Striker"}]}}, "Striker"),
        ({"selection": {"points": [{"x": 4.5, "y": 20.5, "customdata": ["Full Back/Wing Back"]}]}}, "Full Back/Wing Back"),
        ({"selection": {"points": [{"x": 34.5, "y": 10.5}]}}, "Center Back"),
        ({"selection": {"points": []}}, None),
        (None, None),
    )
    for event, expected in events:
        check(f"selection event -> {expected}", pitch.group_from_selection(event) == expected)


def check_page() -> None:
    print("7. Page smoke test (AppTest, offline mode)")
    from streamlit.testing.v1 import AppTest

    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls), \
            mock.patch.object(parser_module, "call_llm", no_model_calls), \
            mock.patch.object(report_module, "call_llm", no_model_calls):
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=90).run()
        at.switch_page("views/fit_finder.py").run()  # the app starts on the Overview

        def clean(label):
            check(f"{label}: no exception or error", not at.exception and not at.error,
                  "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))

        clean("first load")
        check("sidebar says offline mode, without a 'Model:' line",
              any("Offline mode" in c.value for c in at.sidebar.caption)
              and not any("Model:" in c.value for c in at.sidebar.caption))
        check("title", [t.value for t in at.title] == ["Fit finder"])

        at.button[0].click().run()
        clean("empty search")
        check("empty search gives a friendly inline note, no st.info box",
              any("Type a short description" in n for n in notes(at, panel=False)) and not at.info)

        at.button[1].click().run()  # first example
        clean("example search")
        check("example fills the text box with the full request",
              at.text_area(key="request_text").value == ff.EXAMPLE_REQUESTS[0][1]
              and at.button[1].label == ff.EXAMPLE_REQUESTS[0][0])
        check("offline badge and note", "Offline keyword rules" in badge_html(at)
              and any(ff.OFFLINE_MODE_NOTE[:40] in m.value for m in at.markdown))
        check("pool caption above the table",
              any(c.value == "23 strikers with at least 600 minutes · top 10 shown" for c in at.caption))
        import re
        rows = shortlist_rows(at)
        parsed = [re.fullmatch(r"player_profile\?player=(\d+)", row["href"]) for row in rows]
        check("shortlist: every name links to her own profile (player_profile?player=<id>), in a new tab",
              len(rows) == 10 and all(parsed)
              and all(player_name(int(m.group(1))) == row["Player"] for m, row in zip(parsed, rows))
              and all(row["target"] == "_blank" for row in rows), str(rows[:1]))
        check("shortlist is the HTML table with the same columns, not a dataframe",
              not at.dataframe and set(rows[0]) >= set(ff.SHORTLIST_COLUMNS)
              and ff.SHORTLIST_LAYOUT == (ff.STAR_COLUMN, *ff.SHORTLIST_COLUMNS)
              and re.search(r"<thead><tr>" + "".join(
                  f'<th data-col="{c}"[^>]*>{"" if c == ff.STAR_COLUMN else re.escape(c)}</th>'
                  for c in ff.SHORTLIST_LAYOUT), shortlist_html(at)) is not None)
        from src import watchlist

        watched_now = set(watchlist.load_watchlist())
        check("a star button first in every row: ★ if she is watched, ☆ if not, with matching tooltip and label",
              all(row["star_is_button"] and row["star_id"] == row["player_id"]
                  and row["Watch"] == ("★" if row["player_id"] in watched_now else "☆")
                  and row["star_title"] == ("Remove from your watchlist" if row["player_id"] in watched_now
                                            else "Add to your watchlist")
                  and row["star_label"] == (f"Remove {row['Player']} from your watchlist"
                                            if row["player_id"] in watched_now
                                            else f"Add {row['Player']} to your watchlist")
                  for row in rows), str(rows[:1]))
        bidi = [e for e in at.get("bidi_component") if e.proto.component_name == "fit_finder_shortlist"]
        check("the shortlist is a v2 component mounted in the page (not style-isolated), so the theme applies",
              len(bidi) == 1 and bidi[0].proto.isolate_styles is False)
        importance = [m for m in at.markdown if m.value == "**Relative importance**"]
        check("sliders explained in the 'Relative importance' tooltip (ratios, levels); weights as '31%'",
              len(importance) == 1 and "The sliders set ratios between metrics" in importance[0].proto.help
              and all(f"**{level}** = {meaning}" in importance[0].proto.help
                      for level, meaning in ff.IMPORTANCE_LEVELS.items())
              and not any(c.value.startswith("The sliders set ratios between metrics") for c in at.caption)
              and not any(e.label == "What do the levels mean?" for e in at.expander)
              and not any(m.value.startswith("weight: **") for m in at.markdown)
              and re.search(r'<div class="tf-weight">\d+%</div>', badge_html(at)) is not None)
        check("shortlist of 10 strikers", len(rows) == 10
              and any("Shortlist: top 10 strikers" == s.value for s in at.subheader))

        pid = at.session_state["parse_id"]
        first = [row["Player"] for row in rows]
        at.slider(key=f"w_{pid}_pressures").set_value(1).run()
        clean("weight change")
        check("the shortlist updates when a weight changes", [row["Player"] for row in shortlist_rows(at)] != first)
        check("edited weights: report will use the weights",
              any("report will describe the profile from the weights" in c.value for c in at.caption))

        at.slider(key=f"min_{pid}").set_value(1200).run()
        clean("minutes 1200")
        check("minutes 1200 still lists players", len(shortlist_rows(at)) > 0
              and all(int(row["Minutes"]) >= 1200 for row in shortlist_rows(at)))

        at.selectbox(key=f"group_{pid}").set_value("Center Back").run()
        clean("group change")
        check("group dropdown switches the shortlist", any("center backs" in s.value for s in at.subheader))

        report_button = [b for b in at.button if b.label == "Write scouting report"][0]
        report_button.click().run()
        clean("offline report")
        titles = [s.value for s in at.subheader]
        shown_report = at.session_state["report"]["report"]
        expected_titles = [report_module.SECTION_TITLES[k] for k in report_module.SECTIONS if shown_report.sections[k]]
        check("report: the new sections shown in order (Limitations only when something applies)",
              [t for t in titles if t in report_module.SECTION_TITLES.values()] == expected_titles
              and expected_titles[:5] == ["Verdict", "Player type and style", "Fit to the request",
                                          "Systems and adaptability", "Weaknesses"],
              str(titles))
        check("no 'Caveats' or old section headings are shown", not {"Caveats", "Summary", "Strongest areas",
                                                                   "Playing style", "Role and style",
                                                                   "What to check"} & set(titles))
        check("report: one source pill, no fact-check badge (the check still ran)",
              "Standard template (AI unavailable)" in badge_html(at)
              and "Fact check:" not in badge_html(at) and shown_report.grounding.status == "verified")
        check("report: the key numbers block is shown once, above the text",
              badge_html(at).count('class="tf-keynums"') == 1)
        sheet = shown_report.fact_sheet
        report_id = at.session_state["report"]["key"][0]
        headers = [h.value for h in at.header]
        check("report header: her name links to her profile (correct id)",
              f"[{sheet['player']['name']}](player_profile?player={report_id})" in headers
              and player_name(report_id) == sheet["player"]["name"], str(headers))
        label = sheet["fit"]["label"].removesuffix(" fit")
        # The report header only: the HTML shortlist table also shows every fit score.
        html = re.sub(r'<table class="tf-shortlist">.*?</table>', "", badge_html(at), flags=re.S)
        check(f"report header: score {sheet['fit']['score']} large with '/ 100' and a '{label} fit' badge, shown once",
              f'<span class="tf-score-num">{sheet["fit"]["score"]}</span>' in html
              and '<span class="tf-score-max">/ 100</span>' in html and f">{label} fit</span>" in html
              and html.count(sheet["fit"]["score"]) == 1)
        bullets = [line[2:] for m in at.markdown for line in m.value.splitlines() if line.startswith("- ")]
        check("report points start with a capital letter", bullets and all(b[:1].isupper() or not b[:1].isalpha()
                                                                           for b in bullets), str(bullets[:3]))
        keynums = re.search(r'<div class="tf-keynums">.*?</div>', badge_html(at), flags=re.S).group()
        check("key numbers use 'per 90' with a rank pill; the text has no values or ranks",
              " per 90</span>" in keynums and 'class="tf-pill">#' in keynums
              and not any(re.search(r"#\d| per 90 minutes", b) for b in bullets))

        # Fact-check warnings stay on the report (the evaluation reads them) but are not shown.
        warning_text = "Verdict calls pressures a weakness, but it is above the middle."
        warned = replace(shown_report, grounding=replace(shown_report.grounding, status="warnings",
                                                         warnings=[warning_text]))
        at.session_state["report"] = {**at.session_state["report"], "report": warned}
        at.run()
        clean("report with a fact-check warning")
        page_text = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [badge_html(at)])
        check("report: fact-check warnings are kept on the report but no warnings expander or text is shown",
              at.session_state["report"]["report"].grounding.warnings == [warning_text]
              and not any("fact-check warning" in e.label for e in at.expander)
              and warning_text not in page_text and any(h.value.startswith("[") for h in at.header))
        at.session_state["report"] = {**at.session_state["report"], "report": shown_report}
        at.run()

        at.multiselect(key=f"metrics_{pid}").set_value([]).run()
        clean("no metrics")
        check("no metrics: hint instead of a shortlist", not shortlist_rows(at)
              and any("Add at least one metric" in n for n in notes(at)))

        at.text_area(key="request_text").input("We need a goalkeeper who is good with her feet").run()
        [b for b in at.button if b.label == "Find players"][0].click().run()
        clean("goalkeeper")
        check("goalkeeper: clear rejection; the profile is kept (no metrics, so a hint, no shortlist)",
              any("Goalkeepers are excluded" in w.value for w in at.warning) and not shortlist_rows(at))



def check_manual_start() -> None:
    print("9. Manual start without a request (AppTest, offline mode)")
    from streamlit.testing.v1 import AppTest

    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls), \
            mock.patch.object(parser_module, "call_llm", no_model_calls), \
            mock.patch.object(report_module, "call_llm", no_model_calls):
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=90).run()
        at.switch_page("views/fit_finder.py").run()  # the app starts on the Overview
        clean = lambda label: check(f"{label}: no exception or error", not at.exception and not at.error,
                                    "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))
        clean("first load")
        charts = at.get("plotly_chart")
        check("first load shows the pitch, group list, metric picker and minutes slider without a search",
              len(charts) == 1 and at.selectbox(key="group_0").value is None
              and at.multiselect(key="metrics_0").value == [] and at.slider(key="min_0").value == 600)
        check("first load: hint, no shortlist", not shortlist_rows(at)
              and any("Pick a position on the pitch and add at least one metric" in n for n in notes(at)))

        at.selectbox(key="group_0").set_value("Striker").run()
        clean("group picked")
        check("group only: asks for a metric", not shortlist_rows(at)
              and any("Add at least one metric" in n for n in notes(at)))
        at.multiselect(key="metrics_0").set_value(["npxg", "pressures"]).run()
        clean("metrics picked")
        check("group and metrics: shortlist and chart appear", len(shortlist_rows(at)) == 10
              and len(at.get("plotly_chart")) == 2
              and at.slider(key="w_0_npxg").value == ff.NEW_METRIC_WEIGHT)
        picker = at.multiselect(key="metrics_0")
        check("picker: 'Performance metrics', help pointing to the explainer and saying per 90 (not a caption)",
              picker.proto.label == ff.METRICS_LABEL and ff.EXPLAINER_TITLE in picker.proto.help
              and ff.PER_90_CAPTION in picker.proto.help
              and not any(c.value == ff.PER_90_CAPTION for c in at.caption))
        popovers = at.get("popover")
        check("explainer is a popover next to the picker, not an expander",
              len(popovers) == 1 and popovers[0].proto.popover.label == ff.EXPLAINER_TITLE
              and popovers[0].proto.popover.icon == ":material/info:"
              and not any(e.label == ff.EXPLAINER_TITLE for e in at.expander),
              popovers[0].proto.popover.label if popovers else "no popover")
        tab_labels = [tab.label for tab in at.tabs]
        check("one tab per category", tab_labels == list(ff.METRIC_CATEGORIES), str(tab_labels))
        placed = {}
        for tab in at.tabs:
            text = " ".join(md.value for md in tab.markdown)
            for metric in ff.METRIC_EXPLANATIONS:
                if f"**{ff.SHORT_METRIC_NAMES[metric]}**" in text and ff.METRIC_EXPLANATIONS[metric] in text:
                    placed.setdefault(metric, []).append(tab.label)
        check("every metric appears in exactly one tab, its own category",
              all(placed.get(m) == [c] for c, ms in ff.METRIC_CATEGORIES.items() for m in ms), str(placed))
        from src.eda import metric_reliability
        with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as tier_conn:
            low = set(metric_reliability(tier_conn, 600).query("tier == 'low'")["metric"]) & set(ff.METRIC_EXPLANATIONS)
        tier_conn.close()
        low_tiers = {metric: "low" for metric in low}
        tagged = {m for tab in at.tabs for md in tab.markdown for m in ff.METRIC_EXPLANATIONS
                  if md.value.startswith(f"**{ff.SHORT_METRIC_NAMES[m]}** :gray-badge[{ff.LESS_DEPENDABLE_BADGE}]")}
        check("'less dependable' tags on exactly the 7 low-reliability metrics", tagged == low and len(low) == 7,
              str(sorted(tagged)))
        captions = [c.value for c in at.caption]
        check("examples and the key passes / xA note are captions; no less-dependable caption in the popover",
              all(ex in captions for ex in ff.METRIC_EXAMPLES.values()) and ff.CHANCE_QUALITY_NOTE in captions
              and ff.LESS_DEPENDABLE_CAPTION not in captions
              and not any(line.lstrip().startswith("- ") for tab in at.tabs for md in tab.markdown
                          for line in md.value.splitlines()))
        check("each weight slider keeps the full explanation as the help tooltip",
              at.slider(key="w_0_npxg").proto.help == ff.full_explanation("npxg")
              and ff.METRIC_EXAMPLES["npxg"] in at.slider(key="w_0_npxg").proto.help
              and at.slider(key="w_0_pressures").proto.help == ff.METRIC_EXPLANATIONS["pressures"])
        names = {m.value: m.proto.help for m in at.markdown}
        check("one row per metric: short name (explanation as its tooltip) beside a slider with no visible label",
              names.get(ff.SHORT_METRIC_NAMES["npxg"]) == ff.full_explanation("npxg")
              and names.get(ff.SHORT_METRIC_NAMES["pressures"]) == ff.full_explanation("pressures")
              and at.slider(key="w_0_npxg").proto.label_visibility.value
              == at.slider(key="w_0_npxg").proto.label_visibility.COLLAPSED)
        check("manual profile: the report will use the position and weights",
              any(ff.BASIS_CAPTIONS[ff.BASIS_MANUAL] == c.value for c in at.caption))
        check("chart caption uses the first weighted metric: npxG has 50% of the weight, at most 50 points",
              any(c.value == "A segment's maximum is the metric's weight: non-penalty expected goals (npxG) has 50% "
                             "of the weight, so it gives at most 50 points, reached by the best player in the group."
                  for c in at.caption), str([c.value for c in at.caption if c.value.startswith("A segment")]))
        [b for b in at.button if b.label == "Write scouting report"][0].click().run()
        clean("manual report")
        check("manual profile: offline report written", "Standard template (AI unavailable)" in badge_html(at)
              and "Verdict" in [s.value for s in at.subheader])

        at.button[1].click().run()  # an example search
        clean("search after a manual profile")
        pid = at.session_state["parse_id"]
        check("the search replaces the manual profile, and says so", pid == 1
              and any(ff.REPLACED_MANUAL_CAPTION == c.value for c in at.caption)
              and at.selectbox(key="group_1").value == "Striker"
              and set(at.multiselect(key="metrics_1").value) != {"npxg", "pressures"}
              and "Offline template" not in badge_html(at))
        at.button[1].click().run()
        check("a second search does not claim to replace a manual profile",
              not any(ff.REPLACED_MANUAL_CAPTION == c.value for c in at.caption))
        pid = at.session_state["parse_id"]
        at.multiselect(key=f"metrics_{pid}").set_value(["npxg", "np_shots"]).run()
        clean("only less dependable metrics")
        phrase = "of the weight is on less dependable statistics"
        would_warn = ff.low_reliability_note({"npxg": 0.5, "np_shots": 0.5}, low_tiers) is not None
        shown = notes(at) + [c.value for c in at.caption] + [w.value for w in at.warning]
        check("all weight on less dependable metrics: the note would apply, but no warning box is shown",
              would_warn and len(shortlist_rows(at)) > 0 and not any(phrase in text for text in shown))

class FakeClock:
    """A clock the simulated slow calls move forward, so no check waits for real."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def check_time_budget() -> None:
    print("8. Time budget (fake clock, simulated slow calls)")
    import httpx2
    from google.genai import errors as genai_errors
    from google.genai import types as gt

    clock = FakeClock()
    ok = gt.GenerateContentResponse(candidates=[gt.Candidate(
        content=gt.Content(role="model", parts=[gt.Part(text="ok")]), finish_reason="STOP")])
    unavailable = genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}})
    request = httpx2.Request("POST", "https://generativelanguage.googleapis.com/")

    def gemini(steps):
        """Return a fake client whose calls each take some seconds, then return or raise."""
        client = mock.MagicMock()

        def generate(**kwargs):
            seconds, outcome = steps.pop(0)
            clock.now += seconds
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        client.models.generate_content.side_effect = generate
        return client

    def call(steps, timeout=18, deadline=None):
        client = gemini(list(steps))
        with mock.patch.object(llm, "_clock", clock), mock.patch.object(llm.time, "sleep", clock.sleep), \
                mock.patch.object(llm, "get_provider", return_value="gemini"), \
                mock.patch.object(llm, "get_api_key", return_value="FAKE-KEY"), \
                mock.patch.object(llm, "get_model", return_value="gemini-test"), \
                mock.patch.object(llm.genai, "Client", return_value=client) as constructor:
            try:
                result = llm.call_llm("s", "u", timeout=timeout, deadline=deadline)
            except llm.LLMError as error:
                result = error
        return result, constructor, client

    start = clock.now
    result, constructor, client = call([(1, unavailable), (1, ok)])
    second = client.models.generate_content.call_args_list[1].kwargs["config"]
    check("no deadline: 18 s timeout, 503 retried after 2 s, unchanged",
          result == "ok" and constructor.call_args.kwargs["http_options"].timeout == 18000
          and client.models.generate_content.call_count == 2 and second.http_options is None
          and clock.now - start == 4)
    result, constructor, _ = call([(1, ok)], deadline=clock.now + 10)
    check("deadline 10 s away: this call gets 10 s", result == "ok"
          and constructor.call_args.kwargs["http_options"].timeout == 10000)
    result, constructor, _ = call([(1, ok)], deadline=clock.now - 1)
    check("deadline passed: no call, time budget error", isinstance(result, llm.TimeBudgetError)
          and not constructor.called and "time budget" in str(result))
    result, _, client = call([(1, unavailable), (1, ok)], deadline=clock.now + 10)
    check("503 with too little time left: no retry", isinstance(result, llm.TimeBudgetError)
          and client.models.generate_content.call_count == 1 and "503" in str(result))
    result, _, client = call([(1, unavailable), (1, ok)], deadline=clock.now + 25)
    retry = client.models.generate_content.call_args_list[1].kwargs["config"]
    check("503 with time left: retried with min(18 s, time left)", result == "ok"
          and retry.http_options.timeout == 18000)
    result, _, client = call([(1, unavailable), (1, ok)], deadline=clock.now + 16)
    retry = client.models.generate_content.call_args_list[1].kwargs["config"]
    check("retry timeout shrinks to the time left", result == "ok" and retry.http_options.timeout == 13000,
          str(retry.http_options.timeout))
    result, _, _ = call([(12, httpx2.ReadTimeout("slow", request=request))], deadline=clock.now + 12)
    check("timeout of a capped call: time budget error", isinstance(result, llm.TimeBudgetError)
          and "while waiting for the model" in str(result))
    result, _, _ = call([(18, httpx2.ReadTimeout("slow", request=request))], deadline=clock.now + 100)
    check("ordinary timeout with plenty left: ordinary message",
          isinstance(result, llm.ModelTimeoutError) and not isinstance(result, llm.TimeBudgetError)
          and "within 18 seconds" in str(result))

    def slow(steps):
        """A call_llm stand-in: each call takes some seconds, then returns a reply."""
        calls = []

        def fake(system, user, *args, **kwargs):
            seconds, reply = steps.pop(0)
            clock.now += seconds
            calls.append(kwargs)
            if isinstance(reply, BaseException):
                raise reply
            return reply
        return fake, calls

    with mock.patch.object(llm, "_clock", clock):
        fake, calls = slow([(14, "not json"), (1, "never used")])
        with mock.patch.object(parser_module, "call_llm", fake):
            outcome = ff.parse_request("pressing striker", has_key=True)
        check("parse: slow bad reply leaves < 8 s, so no JSON retry; budget in the note",
              outcome.source == "offline" and len(calls) == 1 and calls[0]["deadline"] is not None
              and "time budget" in outcome.fallback_reason and not outcome.cacheable, outcome.fallback_reason)
        fake, calls = slow([(2, "not json"), (2, '{"position_group": "Striker", "weights": {"pressures": 5}}')])
        with mock.patch.object(parser_module, "call_llm", fake):
            outcome = ff.parse_request("pressing striker", has_key=True)
        check("parse: fast bad reply still gets its JSON retry", outcome.source == "llm" and len(calls) == 2)
        fake, calls = slow([(14, "not json"), (1, '{"position_group": "Striker", "weights": {"pressures": 5}}')])
        with mock.patch.object(parser_module, "call_llm", fake):
            result = parser_module.parse_requirement("pressing striker")
        check("parse without a deadline: unchanged, the retry still happens",
              result.source == "llm" and len(calls) == 2 and calls[0]["deadline"] is None)

        with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
            requirement = {"position_group": "Striker", "weights": {"pressures": 5, "npxg": 4}, "min_minutes": 600}
            result = fit_scores(conn, requirement, top_n=1)
            player_id = int(result.table["player_id"].iloc[0])
            good = SCHULLER_DRAFT
            grounded = json.dumps(good)
            wrong = json.dumps({**good, "verdict": good["verdict"] + " She scored 99 goals."})
            with mock.patch.object(report_module, "active_model", return_value=("gemini", "test")):
                fake, calls = slow([(24, wrong), (1, grounded)])
                with mock.patch.object(report_module, "call_llm", fake):
                    report = ff.write_report(conn, None, result, player_id, has_key=True)
                check("report: failed draft with < 8 s left is not regenerated; budget in the note",
                      report.source == "offline" and len(calls) == 1 and report.first_grounding.status == "failed"
                      and "time budget" in report.notes[0] and "regenerated" in report.notes[0], report.notes[0])
                fake, calls = slow([(23, "not json"), (1, grounded)])
                with mock.patch.object(report_module, "call_llm", fake):
                    report = ff.write_report(conn, None, result, player_id, has_key=True)
                check("report: slow unusable reply is not retried", report.source == "offline" and len(calls) == 1
                      and "time budget" in report.notes[0])
                fake, calls = slow([(5, wrong), (5, grounded)])
                with mock.patch.object(report_module, "call_llm", fake):
                    report = ff.write_report(conn, None, result, player_id, has_key=True, basis=ff.BASIS_EDITED)
                check("report: with time left the failed draft is regenerated", report.source == "llm"
                      and len(calls) == 2 and report.grounding.status == "verified"
                      and calls[0]["deadline"] is not None and calls[1]["deadline"] == calls[0]["deadline"])
                check("edited note replaces 'No request text was given'",
                      any(n.startswith("The group or weights were edited") for n in report.notes)
                      and not any(n.startswith("No request text") for n in report.notes))
                # The rewrite notes stay on the report (scripts/run_evaluation.py reads them) but the
                # header shows only the fallback reason and the basis notes.
                edited = next(n for n in report.notes if n.startswith("The group or weights were edited"))
                check("header: the fact-check rewrite note is kept on the report but not shown; the basis note is",
                      report.notes[0].startswith(report_module.FACT_REWRITE_PREFIX)
                      and ff.header_notes(report) == [edited], str(ff.header_notes(report)))
                style_notes = [
                    f"{report_module.STYLE_REWRITE_PREFIX} (2 problem(s)) and was rewritten once.",
                    report_module.STYLE_KEPT_NOTE.format(count=1),
                ]
                check("header: neither style-rule note is shown",
                      all(ff.header_notes(replace(report, notes=[n, edited])) == [edited] for n in style_notes))
                fallback = "Used the offline report template. Reason: The model's report failed the fact check twice"
                check("header: the template-fallback note is still shown, before the basis note",
                      ff.header_notes(replace(report, notes=[fallback, edited])) == [fallback, edited])
                view = (PROJECT_ROOT / "app" / "views" / "fit_finder.py").read_text()
                check("the report header renders header_notes, not every note",
                      "for note in header_notes(report):" in view and "for note in report.notes:" not in view)
                fake, calls = slow([(2, grounded)])
                with mock.patch.object(report_module, "call_llm", fake):
                    report = ff.write_report(conn, None, result, player_id, has_key=True, basis=ff.BASIS_MANUAL)
                check("manual profile: the note says the report is based on the position and weights",
                      report.source == "llm" and any(
                          n.startswith("This report is based on the selected position and weights (Striker; weights:")
                          for n in report.notes), str(report.notes))
                fake, calls = slow([(24, wrong), (1, grounded)])
                with mock.patch.object(report_module, "call_llm", fake):
                    report = report_module.generate_report(conn, None, result, player_id)
                check("report without a deadline: unchanged, the regeneration still happens",
                      report.source == "llm" and len(calls) == 2 and calls[0]["deadline"] is None)
        conn.close()


def check_profile_page() -> None:
    print("10. Player Profile page (AppTest, offline mode)")
    from streamlit.testing.v1 import AppTest

    from src import player_profile as pp

    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        ids = dict(conn.execute("SELECT player_name, player_id FROM player_season_p90").fetchall())
    conn.close()
    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls), \
            mock.patch.object(parser_module, "call_llm", no_model_calls), \
            mock.patch.object(report_module, "call_llm", no_model_calls):
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=90).run()
        at.switch_page("views/player_profile.py").run()
        from src.clubs import alphabetical_key

        def clean(label):
            check(f"{label}: no exception or error", not at.exception and not at.error,
                  "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))

        def player_box():
            return at.selectbox(key="profile_player")

        def club_label():
            return at.get("popover")[0].proto.popover.label

        clean("load")
        check("no group: hint, player box with all 168 players, club filter usable ('All clubs'), cards, no table",
              any(c.value == pp.STEPS_HINT for c in at.caption)
              and pp.STEPS_HINT == "Type a player's name, or choose a position group or clubs to browse the list."
              and len(player_box().options) == 168 and player_box().value is None
              and club_label() == "All clubs" and not at.get("popover")[0].proto.popover.disabled
              and "pp-card" in badge_html(at) and not at.dataframe and not at.get("plotly_chart")
              and at.selectbox(key="profile_group").value is None
              and "All positions" not in at.selectbox(key="profile_group").options)
        labels = player_box().options
        check("the full list is A-Z by first name, accent-aware, 'First Last (Club · position code)'",
              labels[0] == "Adriana Achcińska (1. FC Köln · CM)" and labels == sorted(labels, key=alphabetical_key)
              and all(re.fullmatch(r".+ \(.+ · (ST|AM|CM|FB|CB)\)", label) for label in labels), labels[0])

        player_box().set_value(ids["Lea Schüller"]).run()
        clean("pick a player with no group")
        check("picking a player first: profile opens, group set to hers, clubs 'All clubs'",
              any(h.value == "Lea Schüller" for h in at.header) and len(at.get("plotly_chart")) == 1
              and at.selectbox(key="profile_group").value == "Striker" and club_label() == "All clubs"
              and not at.get("popover")[0].proto.popover.disabled and player_box().value == ids["Lea Schüller"])

        at.selectbox(key="profile_group").set_value("Center Back").run()
        clean("change to another group")
        check("another group: the player resets and the center back table appears",
              player_box().value is None and not at.get("plotly_chart") and len(at.dataframe) == 1
              and len(at.dataframe[0].value) == 37 and len(player_box().options) == 37)

        at.selectbox(key="profile_group").set_value("Striker").run()
        clean("pick a group")
        check("group picked: club button 'All clubs', 23 strikers in the picker and the start table",
              club_label() == "All clubs" and len(player_box().options) == 23 and len(at.dataframe) == 1
              and len(at.dataframe[0].value) == 23 and list(at.dataframe[0].value.columns) == list(pp.TABLE_START)
              and any(c.value == "23 strikers · all clubs · click a card to open her profile" for c in at.caption))

        at.button_group(key="profile_clubs").set_value(["Bayern München W", "VfL Wolfsburg WFC"]).run()
        clean("pick two clubs")
        allowed = {"FC Bayern München", "VfL Wolfsburg"}
        check("two clubs via the chips: 'all clubs' off, button '2 clubs', only their players",
              at.checkbox(key="profile_all_clubs").value is False and club_label() == "2 clubs"
              and len(player_box().options) > 0
              and all(set(label[label.index("(") + 1:-1].split(" / ")) & allowed for label in player_box().options))
        at.checkbox(key="profile_all_clubs").check().run()
        clean("select all clubs")
        check("ticking 'all clubs' clears the chips", at.button_group(key="profile_clubs").value == []
              and club_label() == "All clubs" and len(player_box().options) == 23)

        table = at.dataframe[0]
        from streamlit.proto.Dataframe_pb2 import Dataframe
        check("start table rows are clickable (single-row selection)",
              list(table.proto.selection_mode) == [Dataframe.SINGLE_ROW], str(list(table.proto.selection_mode)))
        table_ids = at.session_state["profile_table_ids"]
        check("a clicked row maps to that row's player (the click itself is a browser test)",
              pp.clicked_player(table_ids, [0]) == ids[table.value["Player"].iloc[0]]
              and pp.clicked_player(table_ids, [5]) == ids[table.value["Player"].iloc[5]]
              and pp.clicked_player(table_ids, []) is None and pp.clicked_player(table_ids, [99]) is None)

        player_box().set_value(ids["Lea Schüller"]).run()
        clean("select a player")
        page = badge_html(at)
        metric_rows = re.findall(r'<tr data-metric="(\w+)">(.*?)</tr>',
                                 page.split('<table class="tf-metrics">')[-1].split("</table>")[0], re.S)
        check("player selected: header with display club, pizza and the 14-row metric table (HTML, no dataframe)",
              any(h.value == "Lea Schüller" for h in at.header)
              and "FC Bayern München" in page and "Striker" in page
              and len(at.get("plotly_chart")) == 1 and not at.dataframe and '<table class="tf-metrics">' in page
              and [metric for metric, _ in metric_rows] == list(pp.PIZZA_ORDER)
              and all(f'data-col="{c}"' in metric_rows[0][1] for c in pp.TABLE_COLUMNS), str(len(metric_rows)))
        cells = dict(re.findall(r'<td data-col="([^"]+)"[^>]*>(.*?)</td>', metric_rows[0][1], re.S))
        check("metric table row: group-colour dot, a 'less dependable' tooltip on the name (no tag), pill '#1 / 23', level badge",
              f'<span class="tf-dot" style="background:{pp.CATEGORY_COLORS["Shooting"]}"></span>' in cells["Metric"]
              and f'<span class="tf-metric-name" title="{pp.LESS_DEPENDABLE_TOOLTIP}">' in cells["Metric"]
              and "tf-tag" not in page and "less dependable</span>" not in cells["Metric"]
              and cells["Rank"] == '<span class="tf-pill">#1 / 23</span>' and "above the group</span>" in cells["Level"]
              and sum(f'title="{pp.LESS_DEPENDABLE_TOOLTIP}"' in row for _, row in metric_rows) == 7, str(cells)[:300])
        captions = [c.value for c in at.caption]
        check("small-group caption; no rank caption, no lighter-slice caption under the pizza, no info box",
              any("Small comparison group: she is compared with only 23 strikers" in c for c in captions)
              and not any(c.startswith("Ranks are out of") for c in captions)
              and not any(pp.LESS_DEPENDABLE_CHART_CAPTION in c for c in captions)
              and not any(n.startswith("Less dependable statistics:") for n in notes(at)) and not at.info)
        metrics = [(m.label, m.value, m.proto.help) for m in at.metric]
        check("stats row above the pizza: goals, assists, minutes per goal, G+A per 90, goals vs npxG",
              metrics == [("Goals", "11", ""), ("Assists", "4", ""), ("Minutes per goal", "140", ""),
                          ("Goals per 90", "0.64", ""), ("Assists per 90", "0.23", ""),
                          ("Goals vs npxG", "\u22121.5", pp.GOALS_VS_NPXG_HELP)], str(metrics))
        subs = re.findall(r'<div class="tf-kpi-sub"(?: title="([^"]*)")?>(.*?)</div>', page)
        check("under the numbers: '0 penalties', and rank pills for goals and assists per 90 (full rank on hover)",
              subs == [("", "0 penalties"), ("#3 of 23 strikers", '<span class="tf-pill">#3 / 23</span>'),
                       ("#5 of 23 strikers", '<span class="tf-pill">#5 / 23</span>')], str(subs))
        pizza_caption = [c for c in at.caption if c.value == pp.PIZZA_CAPTION]
        check("pizza caption is one line; the rings and lighter slices are explained in its tooltip",
              len(pizza_caption) == 1 and pizza_caption[0].proto.help == pp.PIZZA_HELP
              and all(word in pp.PIZZA_HELP for word in pp.LEVELS) and pp.LESS_DEPENDABLE_CHART_CAPTION in pp.PIZZA_HELP)
        from src.watchlist import load_watchlist
        watch = at.button(key="profile_watch")
        check("watchlist: a secondary star toggle that shows her state ('★ Watching' / '☆ Watch')",
              watch.proto.type == "secondary"
              and watch.label == ("★ Watching" if ids["Lea Schüller"] in load_watchlist() else "☆ Watch"), watch.label)
        at.button_group(key="profile_view").set_value("Season").run()
        clean("switch to the Season view")
        from streamlit.proto.ButtonGroup_pb2 import ButtonGroup

        def season_pills():
            return at.button_group(key="profile_season_metrics")

        chooser = season_pills()
        check("season view: timeline, marker caption, no stats row; the metrics as always-visible multi-select pills "
              "(all 14, table order, short names, no multiselect), defaulting to her strongest and weakest area "
              "(npxG, dribbles), one small chart each, the 'single matches vary' caption",
              len(at.get("plotly_chart")) == 3
              and any(c.value.startswith(pp.SEASON_CAPTION) for c in at.caption) and not at.metric
              and not at.multiselect and chooser.proto.style == ButtonGroup.Style.PILLS
              and chooser.proto.click_mode == ButtonGroup.ClickMode.MULTI_SELECT
              and chooser.label == pp.SEASON_METRICS_LABEL
              and list(chooser.options) == [pp.SHORT_METRIC_NAMES[m] for m in pp.PIZZA_ORDER]
              and chooser.value == ["npxg", "successful_dribbles"]
              and any(c.value == pp.SEASON_METRICS_CAPTION for c in at.caption), str(chooser.value))
        chooser.set_value(["xa", "pressures", "aerial_duels_won", "key_passes"]).run()
        clean("choose four metrics")
        four = [m for m in pp.PIZZA_ORDER if m in ("xa", "pressures", "aerial_duels_won", "key_passes")]

        def metric_charts():  # the small charts' metrics, in the order drawn (key season_metric_<metric>)
            return [c.proto.id.rsplit("season_metric_", 1)[1] for c in at.get("plotly_chart")
                    if "season_metric_" in c.proto.id]

        check("four metrics: four small charts under the minutes chart, in the pills' (table) order, not the click order",
              len(at.get("plotly_chart")) == 5 and sorted(season_pills().value) == sorted(four)
              and metric_charts() == four, str(metric_charts()))
        season_pills().set_value([*four, "npxg"]).run()
        clean("pick a fifth metric")
        check(f"a fifth pick is undone: still the same {pp.MAX_SEASON_METRICS} metrics, four charts, and a toast says why",
              sorted(season_pills().value) == sorted(four) and metric_charts() == four
              and any(t.value == pp.SEASON_METRICS_LIMIT for t in at.toast), str(season_pills().value))
        at.button_group(key="profile_view").set_value("Overview").run()
        at.button_group(key="profile_view").set_value("Season").run()
        clean("leave the Season view and come back")
        check("the metric choice is kept when switching views",
              sorted(season_pills().value) == sorted(four) and metric_charts() == four)
        season_pills().set_value([]).run()
        clean("clear the metrics")
        check("no metric: the inline note instead of empty space, only the minutes chart",
              pp.SEASON_METRICS_HINT in notes(at) and len(at.get("plotly_chart")) == 1
              and not any(c.value == pp.SEASON_METRICS_CAPTION for c in at.caption), str(notes(at)))
        season_pills().set_value(["npxg"]).run()
        at.button_group(key="profile_view").set_value("Similar players").run()
        clean("switch to the Similar players view")
        similar_html = badge_html(at)
        similar_buttons = [b.label for b in at.main.button if b.key and b.key.startswith("similar_")]
        check("similar players: the new card (no stretched link, no star), 'Closest on' and both buttons under each",
              similar_html.count('class="pp-card is-static"') == 5 and 'class="pp-open"' not in similar_html
              and 'class="pp-watch' not in similar_html and similar_html.count('class="pp-head"') == 5
              and sum(c.value.startswith("Closest on:") for c in at.caption) == 5
              and similar_buttons == ["Open profile", "Compare"] * 5, str(similar_buttons[:2]))
        # The comparison box sits under the "Compare" view, which replaces the pizza and table.
        at.button_group(key="profile_view").set_value("Compare").run()
        clean("switch to the Compare view")
        compare = at.selectbox(key="profile_compare")
        check("comparison: 22 other strikers from all clubs, not her, empty by default",
              len(compare.options) == 22 and compare.value is None and "(all clubs)" in compare.proto.label
              and not any(o.startswith("Lea Schüller") for o in compare.options))
        compare.set_value(ids["Alexandra Popp"]).run()
        clean("select a comparison player")
        page = badge_html(at)
        h2h = page.split('<table class="tf-h2h">')[-1].split("</table>")[0]
        h2h_rows = re.findall(r'<tr data-metric="(\w+)">(.*?)</tr>', h2h, re.S)
        check("comparison: radar alone, axis-order caption, then the head-to-head view (14 rows, no dataframe)",
              len(at.get("plotly_chart")) == 1 and any(c.value == pp.RADAR_CAPTION for c in at.caption)
              and not at.dataframe and [m for m, _ in h2h_rows] == list(pp.PIZZA_ORDER)
              and ">Lea Schüller</th>" in h2h and ">Alexandra Popp</th>" in h2h)
        npxg = h2h_rows[0][1]
        check("head-to-head row: pills on both sides, the better rank bold (Lea #1 vs Popp #7 on npxG), teal and terracotta bars",
              'tf-h2h-val a is-better' in npxg and '<span class="tf-pill is-strong">#1 / 23</span>' in npxg
              and '<span class="tf-pill">#7 / 23</span>' in npxg and "tf-h2h-val b is-better" not in npxg
              and f"background:{pp.COMPARISON_COLORS[0]}" in npxg and f"background:{pp.COMPARISON_COLORS[1]}" in npxg
              and not any(c.value.startswith("Ranks are out of") for c in at.caption), npxg[:300])
        shown = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + notes(at))
        check("no percentiles or ordinals on the page", "percentile" not in shown.lower()
              and not pp.ORDINAL.search(shown))

        at.button_group(key="profile_clubs").set_value(["VfL Wolfsburg WFC"]).run()
        clean("club filter that excludes her")
        check("she no longer matches: player and comparison reset, start table for VfL Wolfsburg",
              player_box().value is None and club_label() == "VfL Wolfsburg"
              and ("profile_compare" not in at.session_state or at.session_state["profile_compare"] is None)
              and len(at.dataframe) == 1 and set(at.dataframe[0].value["Club"]) == {"VfL Wolfsburg"})

        at.selectbox(key="profile_group").set_value("Center Back").run()
        at.button_group(key="profile_clubs").set_value(["Köln"]).run()
        clean("a club with a mid-season transfer")
        check("transfer included under her second club", "Sara Agrež (VfL Wolfsburg / 1. FC Köln)" in player_box().options)
        player_box().set_value(ids["Sara Agrež"]).run()
        check("transfer player: both clubs in the header and the two-clubs caption",
              "VfL Wolfsburg / 1. FC Köln" in badge_html(at)
              and any(c.value.startswith(":material/info: Two clubs in one season: her figures combine her matches for VfL Wolfsburg "
                                         "and 1. FC Köln") for c in at.caption))
        at.selectbox(key="profile_group").set_value("Striker").run()
        clean("switch the group filter")
        check("group switch: the center back is reset", player_box().value is None)

        # Club filter before a position group (a fresh session): the player box lists every position
        # from the chosen club, and picking a player fills in her group while the club stays.
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=90).run()
        at.switch_page("views/player_profile.py").run()
        at.button_group(key="profile_clubs").set_value(["Bayern München W"]).run()
        clean("a club with no group")
        with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
            bayern = conn.execute("SELECT COUNT(*), COUNT(DISTINCT position_group) FROM player_season_p90 "
                                  "WHERE ',' || teams || ',' LIKE '%,Bayern München W,%'").fetchone()
        conn.close()
        labels = player_box().options
        check("club first, no group: the club's players from every position, labelled with club and code",
              at.selectbox(key="profile_group").value is None and club_label() == "FC Bayern München"
              and len(labels) == bayern[0] and bayern[1] > 1
              and len({label.rsplit(" · ", 1)[1] for label in labels}) == bayern[1]
              and all("FC Bayern München" in label for label in labels)
              and player_box().value is None and "pp-card" in badge_html(at), f"{len(labels)} vs {bayern}")
        player_box().set_value(ids["Lea Schüller"]).run()
        clean("pick a player after choosing a club")
        check("picking her fills in her group (Striker); the club filter stays on FC Bayern München",
              at.selectbox(key="profile_group").value == "Striker" and player_box().value == ids["Lea Schüller"]
              and at.button_group(key="profile_clubs").value == ["Bayern München W"]
              and club_label() == "FC Bayern München" and any(h.value == "Lea Schüller" for h in at.header))


# Snapshot values from docs/eda_findings.md: the page's numbers must equal these (and the src/eda.py functions).
EDA_DOC = {
    "reliability_600": "0.53", "reliability_900": "0.63", "rule_600": "0.577", "rule_gain": "0.067",
    "mean_900": "0.644", "mean_1200": "0.694",  # mean r_full at T = 900 and 1,200 (section 2's table)
    "sampled": {300: 380, 400: 538, 600: 721, 900: 965, 1200: 1293},
    "tiers_600": {"high": 4, "moderate": 3, "low": 9},
    "drop_900": ("32 of 168", "8 of 23"),
    "correlation_summary": ("0.33", "0.26", 66, 91),
    "pairs": {("np_shots", "passes_completed"): ("−0.49", "0.23"),
              ("key_passes", "passes_into_final_third"): ("0.02", "0.49"),
              ("pressures", "passes_completed"): ("−0.65", "−0.41"),
              ("progressive_passes", "passes_into_final_third"): ("0.91", "0.85")},
    "teams": ("0.94", "0.71", "SC Freiburg", "−18", "−2.5", "RB Leipzig", "−15", "−26.6"),
    # Against the drawn line (points from npxG difference): furthest above, furthest below, their expected points.
    "teams_line": ("RB Leipzig", "1. FC Köln", "17.7", "27.6"),
    "outliers": ("81", "5%", "19%"),
    "positions": ("0.25", "0.02", "7.86", "6.60"),
    "missing_location": 4187, "transfers": 5,
}


def check_explore_sections(at) -> None:
    """The EDA sections of Explore the data: each renders, and its numbers equal the EDA's."""
    import numpy as np

    from src import eda
    from src import explore as ex
    from src.clubs import club_name
    from src.overview import finding
    from src.theme import CHART

    headers = [h.value for h in at.header]
    check("explore: the seven sections in order, every heading without an anchor link",
          headers == [title for _, title in ex.SECTIONS] and all(h.proto.hide_anchor for h in at.header), str(headers))
    check("explore: the first section is 'Compare two metrics', still with the id 'players' (links keep working)",
          ex.SECTIONS[0] == ("players", "Compare two metrics") and headers[0] == "Compare two metrics"
          and "Players" not in headers)
    charts = at.get("plotly_chart")
    check("explore: six charts (two metrics, distribution, reliability lines and bars, heatmap, teams)",
          len(charts) == 6, str(len(charts)))
    check("explore defaults: npxG against progressive passes, all positions; distribution of progressive passes, "
          "all positions; correlations pooled",
          at.selectbox(key="explore_x").value == "npxg" and at.selectbox(key="explore_y").value == "progressive_passes"
          and at.selectbox(key="explore_scatter_group").value == ex.ALL_POSITIONS
          and at.selectbox(key="explore_distribution_metric").value == "progressive_passes"
          and at.selectbox(key="explore_distribution_group").value == ex.ALL_POSITIONS
          and at.session_state["explore_scope"] == ex.POOLED)
    check("explore: the metric dropdowns keep the pizza order",
          list(at.selectbox(key="explore_x").options) == [ff.SHORT_METRIC_NAMES[m] for m in ex.METRIC_ORDER]
          and list(at.selectbox(key="explore_distribution_metric").options)
          == [ff.SHORT_METRIC_NAMES[m] for m in ex.METRIC_ORDER])
    markdown = " ".join(m.value for m in at.markdown)
    captions = [c.value for c in at.caption]
    html = " ".join(element.proto.body for element in at.get("html"))
    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        texts = ex.takeaways(conn)
        check("explore: the takeaways of reliability, correlations, teams and data quality are on the page",
              all(texts[k] in markdown for k in ("reliability", "correlations", "teams", "data_quality")))
        check("explore: no takeaway for Compare two metrics or Distributions (their captions stay)",
              set(texts) == {"reliability", "why_600", "correlations", "teams", "teams_gaps", "data_quality"}
              and "Positions differ" not in markdown and "values lie far" not in markdown
              and any(c.startswith("Each dot is one outfield player") for c in captions)
              and any(c.startswith("The box spans the middle half") for c in captions))
        check("explore: the 'why 600' line is an inline note", any(n == texts["why_600"] for n in notes(at)))

        # 1. Compare two metrics: the pool, colours and ranks ("#k of N", never percentiles).
        points = ex.player_points(conn)
        figure = ex.players_scatter_fig(points, "npxg", "progressive_passes", "Striker")
        teal = [t for t in figure.data if t.marker.color == CHART["primary"]]
        grey = [t for t in figure.data if t.marker.color == CHART["muted"]]
        hovers = [text for trace in figure.data for text in trace.text]
        check("players: 168 players, the 23 strikers teal and the other 145 muted grey",
              len(points) == 168 and len(teal[0].x) == 23 and len(grey[0].x) == 145)
        check("players: every hover has two ranks as '#k of N', none a percentile",
              all(len(re.findall(r"#\d+ of \d+ ", text)) == 2 for text in hovers)
              and not any(re.search(r"percentile|pctl|\d+(st|nd|rd|th)\b", text, re.I) for text in hovers))
        check("players: 'All positions' (the default) draws everyone teal",
              [len(t.x) for t in ex.players_scatter_fig(points, "npxg", "progressive_passes", ex.ALL_POSITIONS).data]
              == [168])
        check("players: a click's customdata gives her id ([id], {'0': id} or id)",
              ex.clicked_player_id([7]) == ex.clicked_player_id({"0": 7}) == ex.clicked_player_id(7) == 7
              and ex.clicked_player_id(None) is None)
        stats = eda.descriptive_stats(conn)
        median = lambda g, m: f"{eda._group_median(stats, g, m):.2f}"
        top = stats[stats["metric"] == "progressive_passes"].nlargest(2, "median")["median"]
        check("findings: medians from descriptive_stats (0.25, 0.02, 7.86, 6.60)",
              (median("Striker", "npxg"), median("Center Back", "npxg"), *(f"{v:.2f}" for v in top))
              == EDA_DOC["positions"])

        # 2. Distributions: eda's figure, recoloured.
        figure = ex.distribution_fig(conn, "progressive_passes", "Full Back/Wing Back", points)
        colours = {t.name: t.marker.color for t in figure.data}
        check("distributions: five groups, the chosen one teal and the others grey",
              len(colours) == 5 and colours.pop("Full Back/Wing Back") == CHART["primary"]
              and set(colours.values()) == {CHART["muted"]})
        check("distributions: 'All positions' (the default) draws every group teal",
              {t.marker.color for t in ex.distribution_fig(conn, "progressive_passes", ex.ALL_POSITIONS, points).data}
              == {CHART["primary"]})
        check("distributions: hovers carry her rank in her group",
              all(re.search(r"#\d+ of 31 full backs", text) for text in figure.data[3].text))
        _, outliers = eda.outlier_table(conn)
        overall = outliers[outliers["metric"] == "ALL"].iloc[0]
        found_outliers = (str(int(overall["n_flags"])), f"{overall['share_600_900']:.0%}",
                          f"{overall['pool_share_600_900']:.0%}")
        check("findings: outliers 81, 5% and 19% (outlier_table)", found_outliers == EDA_DOC["outliers"])

        # 3. Reliability: no slider; the line points, the sampled minutes, tiers, the rule and the two summary values.
        data = ex.reliability_data(conn)
        check("reliability: no slider, no 'minutes actually sampled' text and no ring on the page",
              not at.get("select_slider") and not any(c.startswith("About ") for c in captions)
              and "teal ring" not in " ".join(captions)
              and not any(t.name == "Slider threshold" for t in ex.reliability_lines_fig(data).data))
        check("reliability: every line point is a threshold computed by src/eda.py (no new calculation)",
              set(ex.RELIABILITY_STEPS) <= set(eda.STABILITY_THRESHOLDS) and ex.RELIABILITY_STEPS == (300, 400, 600, 900, 1200))
        check("reliability: minutes actually sampled per threshold match the findings (380, 538, 721, 965, 1,293)",
              {t: round(ex.sampled_minutes(data, t)) for t in ex.RELIABILITY_STEPS} == EDA_DOC["sampled"])
        at_600 = data["metrics"][data["metrics"]["threshold"] == 600].set_index("metric")
        reference = eda.metric_reliability(conn, 600).set_index("metric")
        check("reliability: the 16 metrics at 600 equal metric_reliability(600), tiers 4 high, 3 moderate, 9 low",
              len(at_600) == 16 and np.allclose(at_600.loc[reference.index, "r_full"], reference["r_full"])
              and (at_600.loc[reference.index, "tier"] == reference["tier"]).all()
              and at_600["tier"].value_counts().to_dict() == EDA_DOC["tiers_600"])
        bar_figure = ex.reliability_bars_fig(data)
        bars = bar_figure.data[0]
        labelled = {label.split(" · ")[0]: value for label, value in zip(bars.y, bars.x)}
        check("reliability bars: by default at 600, titled 'Reliability at 600 minutes', values = metric_reliability(600)",
              bar_figure.layout.xaxis.title.text == "Reliability at 600 minutes" and len(bars.x) == 16
              and all(np.isclose(labelled[ex.metric_label(m)], reference.loc[m, "r_full"]) for m in reference.index))
        grey_bars = [label for label, colour in zip(bars.y, bars.marker.color) if colour == CHART["muted"]]
        check("reliability: xG and shots muted grey, labelled 'not used in the app'; the 14 in their group colours",
              sorted(grey_bars) == ["Shots · not used in the app", "xG · not used in the app"]
              and len(set(bars.marker.color) - {CHART["muted"]}) == 5)
        bar_ok = all(f"Reliability {reference.loc[m, 'r_full']:.2f} · {reference.loc[m, 'tier']}" in text
                     for m, text in zip([next(k for k in reference.index if ex.metric_label(k) == y.split(" · ")[0])
                                         for y in bars.y], bars.text))
        check("reliability bars: hovers are the metric and 'Reliability 0.72 · high', nothing else",
              bar_ok and all(text.count("<br>") == 3 for text in bars.text)  # edge, name, reliability, edge
              and not any(re.search(r"minutes|Threshold|draws", text) for text in bars.text))
        # The minutes control above the bars: 600 / 900 / 1,200 (computed thresholds only), 600 by default; the
        # rendered chart's bars, whiskers, tiers and axis title follow it, all from src/eda.py.
        minutes_control = at.button_group(key="explore_reliability_minutes")

        def typed_arrays(value):
            """Decode the spec's typed arrays ({"dtype", "bdata"}, base64) back into lists."""
            import base64

            if isinstance(value, dict) and "bdata" in value:
                return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"]).tolist()
            if isinstance(value, dict):
                return {k: typed_arrays(v) for k, v in value.items()}
            if isinstance(value, list):
                return [typed_arrays(v) for v in value]
            return value

        def rendered_bars():
            """The bar chart as the page sent it."""
            import plotly.graph_objects as go

            figures = [go.Figure(typed_arrays(json.loads(c.proto.spec))) for c in at.get("plotly_chart")]
            return next(f for f in figures if (f.layout.xaxis.title.text or "").startswith("Reliability at "))

        check("reliability bars: a 600 / 900 / 1,200 minutes control, 600 by default and on the page",
              list(minutes_control.options) == ["600", "900", "1,200"] and minutes_control.value == 600
              and ex.BAR_THRESHOLDS == (600, 900, 1200) and set(ex.BAR_THRESHOLDS) <= set(eda.STABILITY_THRESHOLDS)
              and rendered_bars().layout.xaxis.title.text == "Reliability at 600 minutes",
              str(list(minutes_control.options)))
        for minutes, doc_mean in ((900, EDA_DOC["mean_900"]), (1200, EDA_DOC["mean_1200"])):
            at.button_group(key="explore_reliability_minutes").set_value(minutes).run()
            check(f"explore with the bars at {minutes:,}: no exception", not at.exception, str(at.exception))
            spec = rendered_bars().data[0]
            ref = eda.metric_reliability(conn, minutes).set_index("metric")
            by_label = {ex.metric_label(m): m for m in ref.index}
            order = [by_label[y.split(" · ")[0]] for y in spec.y]
            check(f"reliability bars at {minutes:,}: 'Reliability at {minutes:,} minutes', values, whiskers and "
                  f"tiers = metric_reliability({minutes}), mean {doc_mean} as in the findings",
                  rendered_bars().layout.xaxis.title.text == f"Reliability at {minutes:,} minutes"
                  and len(order) == 16 and order == list(ref["r_full"].sort_values().index)
                  and np.allclose(spec.x, ref.loc[order, "r_full"])
                  and np.allclose(np.asarray(spec.x) + np.asarray(spec.error_x.array), ref.loc[order, "p90"])
                  and np.allclose(np.asarray(spec.x) - np.asarray(spec.error_x.arrayminus), ref.loc[order, "p10"])
                  and all(f"Reliability {ref.loc[m, 'r_full']:.2f} · {ref.loc[m, 'tier']}" in text
                          for m, text in zip(order, spec.text))
                  and f"{ref['r_full'].mean():.3f}" == doc_mean)
        at.button_group(key="explore_reliability_minutes").set_value(600).run()
        check("reliability bars: back at 600 the chart is the default one again",
              np.allclose(rendered_bars().data[0].x, bar_figure.data[0].x))

        values = [f"{eda.reliability_at_minutes(conn, m)['mean_r_full'].iloc[0]:.2f}" for m in (600, 900)]
        overview = finding(conn, "threshold")
        check("reliability takeaway: 0.53 and 0.63 (reliability_at_minutes), the same as the Overview's finding",
              values == [EDA_DOC["reliability_600"], EDA_DOC["reliability_900"]]
              and f"is {values[0]} at 600 minutes and {values[1]} at 900" in texts["reliability"]
              and f"{values[0]} at 600 minutes and {values[1]} at 900" in overview)
        gains = eda.stability_mean_range(conn).sort_values("threshold")["mean_r_full"].diff().dropna()
        check("reliability takeaway: 'keep rising up to 1,200 minutes', and the mean rises at every threshold",
              "keep rising up to 1,200 minutes" in texts["reliability"] and "never level off" not in texts["reliability"]
              and (gains > 0).all() and max(eda.STABILITY_THRESHOLDS) == 1200)
        rule = ex.reliability_rule(data)
        means = eda.stability_mean_range(conn).set_index("threshold")["mean_r_full"]
        lines = ex.reliability_lines_fig(data)
        mean_line = next(t for t in lines.data if t.name == "Mean of all 16 metrics")
        dashed = [shape for shape in lines.layout.shapes if shape.line.dash == "dash"]
        sampled_x = [round(ex.sampled_minutes(data, t)) for t in ex.RELIABILITY_STEPS]
        at_600_line = float(np.interp(600, np.asarray(mean_line.x, dtype=float), np.asarray(mean_line.y, dtype=float)))
        marker = next(t for t in lines.data if t.name == "Mean at 600 minutes")
        check("reliability lines: x-axis is minutes actually sampled (380, 538, 721, 965, 1,293), one point per threshold",
              [round(x) for x in mean_line.x] == sampled_x == list(EDA_DOC["sampled"].values())
              and lines.layout.xaxis.title.text == "Minutes of data per player"
              and all(len(t.x) == 5 for t in lines.data if t.mode == "lines"))
        check("reliability lines: the dashed line at 600 actual minutes, where the mean reads reliability_at_minutes(600) = 0.53",
              len(dashed) == 1 and dashed[0].x0 == dashed[0].x1 == 600
              and any(a.text == "600: the app's minimum" for a in lines.layout.annotations)
              and np.isclose(at_600_line, eda.reliability_at_minutes(conn, 600)["mean_r_full"].iloc[0])
              and f"{at_600_line:.2f}" == EDA_DOC["reliability_600"]
              and list(marker.x) == [600] and np.isclose(marker.y[0], at_600_line), f"{at_600_line:.4f}")
        metric_hovers = [text for t in lines.data if t.mode == "lines" for text in t.text]
        check("reliability lines: metric hovers are the metric, 'Reliability 0.72 · high' and 'About 721 minutes of data'",
              len(metric_hovers) == 80
              and all(re.search(r"Reliability \d\.\d\d · (high|moderate|low)\xa0", h) and
                      re.search(r"About (380|538|721|965|1293) minutes of data", h) and h.count("<br>") == 4
                      for h in metric_hovers)
              and not any(re.search(r"Threshold|draws|sampled", h) for h in metric_hovers))
        mean_hover = mean_line.text[list(ex.RELIABILITY_STEPS).index(600)]
        check("reliability lines: mean hovers 'Mean of all 16 metrics', 'Reliability 0.58', 'About 721 minutes of data'",
              "Mean of all 16 metrics" in mean_hover and f"Reliability {means[600]:.2f}\xa0" in mean_hover
              and f"{means[600]:.2f}" == "0.58" and "About 721 minutes of data" in mean_hover
              and all(h.count("<br>") == 4 and "Threshold" not in h and "draws" not in h for h in mean_line.text))
        check("reliability lines: the white dot hovers 'Mean at 600 minutes', 'Reliability 0.53', nothing else",
              "Mean at 600 minutes" in marker.text[0] and f"Reliability {EDA_DOC['reliability_600']}\xa0" in marker.text[0]
              and marker.text[0].count("<br>") == 3 and "Between" not in marker.text[0])
        labels = {a.text: a for a in lines.layout.annotations}
        check("reliability lines: the dotted tier lines labelled 'high from 0.70' and 'low below 0.55', off the data",
              {"high from 0.70", "low below 0.55"} <= set(labels) and labels["high from 0.70"].y == 0.70
              and labels["low below 0.55"].y == 0.55
              and all(labels[t].xref == "paper" and labels[t].x == 1 and labels[t].xanchor == "left"
                      for t in ("high from 0.70", "low below 0.55")))
        check("reliability: the failed rule uses 0.577 and 0.067 (stability_mean_range) and the cutoff's cost",
              not rule["passed"] and f"{means[600]:.3f}" == EDA_DOC["rule_600"]
              and f"{means[900] - means[600]:.3f}" == EDA_DOC["rule_gain"]
              and all(v in texts["why_600"] for v in (EDA_DOC["rule_600"], EDA_DOC["rule_gain"], "0.70", "0.05",
                                                      "about 721 minutes", *EDA_DOC["drop_900"])))

        # 4. Correlations: eda's matrices, the summary over 91 pairs, the doc's pairs and the colour scale.
        pooled, within = ex.correlation_matrices(conn)
        summary = ex.correlation_summary(pooled, within)
        found = (f"{summary['mean_pooled']:.2f}", f"{summary['mean_within']:.2f}", summary["stronger_pooled"], summary["pairs"])
        check("findings: mean |r| 0.33 pooled, 0.26 within, pooled stronger for 66 of 91 (eda's matrices)",
              found == EDA_DOC["correlation_summary"])
        check("correlations takeaway: 'Mixing positions can make two metrics look linked when they aren't, ...'",
              texts["correlations"] == "Mixing positions can make two metrics look linked when they aren't, or hide "
              "a link that is there." and texts["correlations"] in markdown)
        pairs_ok = all((ex.signed(p), ex.signed(w)) == EDA_DOC["pairs"][(a, b)] for (a, b) in EDA_DOC["pairs"]
                       for p, w in [eda._pair_correlations(conn, a, b, 600)])
        table = ex.pair_table(pooled, within)
        check("correlations: the four pairs equal _pair_correlations and the findings, and the table shows them",
              pairs_ok and [tuple(r) for r in table[[ex.POOLED, ex.WITHIN]].to_numpy()] == list(EDA_DOC["pairs"].values())
              and all(f">{p}<" in html and f">{w}<" in html for p, w in EDA_DOC["pairs"].values()))
        heatmap = ex.correlation_fig(pooled, within, ex.WITHIN)
        scale = [c for _, c in heatmap.data[0].colorscale]
        check("correlations: amber-white-teal scale from the theme, no outlines, no note under the table",
              scale == [CHART["diverging_negative"], CHART["diverging_midpoint"], CHART["diverging_positive"]]
              and not heatmap.layout.shapes and not ex.correlation_fig(pooled, within, ex.POOLED).layout.shapes
              and np.allclose(np.nan_to_num(heatmap.data[0].z), np.nan_to_num(within.to_numpy() - np.eye(14)))
              and not any("Outlined" in c or "Spearman r over" in c for c in captions))

        # 5. Teams.
        check("teams takeaway: r 0.94, 0.71 without the extremes (team_level_correlations, the findings)",
              all(v in texts["teams"] for v in EDA_DOC["teams"][:2]))
        # The findings' goal-difference result stays in src/eda.py's insight (docs/eda_findings.md, section 7).
        doc_team = next(i["text"] for i in eda.eda_insights(conn) if i["id"] == "team_level").replace("-", "−")
        check("findings: SC Freiburg −18 against a fitted −2.5 on goal difference (eda's insight, unchanged)",
              all(v in doc_team for v in EDA_DOC["teams"][2:5]))
        # The caption describes the drawn line: the points fit, residuals worked out here from the source tables.
        drawn = eda.team_npxg_vs_points_fig(conn).data[0]
        fit = eda.team_level_correlations(conn).set_index("relationship").loc["npxg_difference vs points"]
        season = eda.team_season_table(conn)
        residual = season["points"] - (fit["slope"] * season["npxg_difference"] + fit["intercept"])
        above, below = season.loc[residual.idxmax()], season.loc[residual.idxmin()]
        expected = lambda row: fit["slope"] * row["npxg_difference"] + fit["intercept"]
        caption = (f"Furthest above the line: {club_name(above['team'])} ({above['points']} points, "
                   f"{expected(above):.1f} expected); furthest below: {club_name(below['team'])} "
                   f"({below['points']} points, {expected(below):.1f} expected).")
        check("teams caption: the largest positive and negative residuals from the drawn (points) line",
              np.allclose(np.asarray(drawn.y, dtype=float), fit["slope"] * np.asarray(drawn.x, dtype=float) + fit["intercept"])
              and texts["teams_gaps"] == caption and caption in captions
              and (club_name(above["team"]), club_name(below["team"])) == EDA_DOC["teams_line"][:2]
              and (f"{expected(above):.1f}", f"{expected(below):.1f}") == EDA_DOC["teams_line"][2:], caption)
        figure = ex.team_fig(conn)
        check("teams: 12 teal dots with display names, eda's annotation dropped",
              len(figure.data[1].x) == 12 and figure.data[1].marker.color == CHART["primary"]
              and "FC Bayern München" in figure.data[1].text and not figure.layout.annotations)
        sides = dict(zip(figure.data[1].text, figure.data[1].textposition))
        check("teams: Eintracht Frankfurt labelled left and 1. FC Nürnberg above, clear of the trend line",
              sides["Eintracht Frankfurt"] == "middle left" and sides["1. FC Nürnberg"] == "top center")
        check("teams: VfL Wolfsburg labelled under its dot, clear of the line and FC Bayern München's label",
              sides["VfL Wolfsburg"] == "bottom center" and sides["FC Bayern München"] == "middle left")

        # 6. Data quality.
        quality = ex.data_quality_table(conn).set_index("Check")
        location = [c for c in quality.index if c.startswith("Events with no location")]
        check("data quality: non-zero location rows combined (4,187), passes and carries 0 on their own row",
              len(location) == 1 and quality.loc[location[0], "Count"] == EDA_DOC["missing_location"]
              and quality.loc["Passes and carries with no location", "Count"] == 0 and "4,187" in html)
        names = re.compile(r"player_season_p90|player_percentiles|player_match|\bNULL\b|\bviews?\b|percentile", re.I)
        raw = eda.data_quality_summary(conn)
        check("data quality: no database table or view names in the treatments (plain words), counts unchanged",
              not any(names.search(t) for t in quality["Treatment"])
              and len(shown_quality := [e.proto.body for e in at.get("html") if "Treatment</th>" in e.proto.body]) == 1
              and len(cells := re.findall(r'<td class="tf-sub">(.*?)</td>', shown_quality[0], re.S)) == len(quality)
              and not any(names.search(cell) for cell in cells)
              and "Left out of the season rankings, but kept in the match data." in quality.loc[
                  "Outfield players below 600 minutes excluded", "Treatment"]
              and any(names.search(t) for t in raw["treatment"])  # the source still names them; the page translates
              and quality.loc["Goalkeepers excluded", "Count"] == 29
              and "Their 274 match rows stay in the match data" in quality.loc["Goalkeepers excluded", "Treatment"])
        jargon = re.compile(r"player[-_ ]match|season[-_ ]view|\bnull\b|completion|\bviews?\b|player_|percentile|\bflags?\b",
                            re.I)
        shown_checks = re.findall(r"<tr><td>(.*?)</td>", shown_quality[0], re.S)
        plain_checks = ["Matches with zero passes (pass accuracy left empty)",
                        "Players whose season pass accuracy differs from completed / attempted",
                        "Appearances with no position",
                        "Outlier values (beyond 1.5 × IQR within their position group and metric)"]
        check("data quality: the Check column in plain words ('pass accuracy'), no jargon, the same counts",
              len(shown_checks) == len(quality) and not any(jargon.search(unescape(c)) for c in shown_checks)
              and not any(jargon.search(c) for c in quality.index)
              and all(c in quality.index for c in plain_checks)
              and [int(quality.loc[c, "Count"]) for c in plain_checks] == [62, 0, 0, 81]
              and quality.loc[plain_checks[0], "Count"] == int(raw.loc[raw["check"].str.contains("zero passes"), "count"].iloc[0])
              and "Season pass accuracy is computed" in quality.loc[plain_checks[0], "Treatment"],
              str([c for c in shown_checks if jargon.search(unescape(c))]))
        outlier_row = quality.loc[plain_checks[3]]
        check("data quality: the outlier row carries 81, 5% and 19% (outlier_table), with 'outliers', not 'flags'",
              int(outlier_row["Count"]) == int(overall["n_flags"]) == int(EDA_DOC["outliers"][0])
              and f"{found_outliers[1]} of outliers come from players with 600-900 minutes, who are {found_outliers[2]} "
                  "of the 600+ pool" in outlier_row["Treatment"]
              and not re.search(r"\bflags?\b", outlier_row["Treatment"])
              and f"{found_outliers[1]} of outliers come from" in html, outlier_row["Treatment"])
        # The page never fails on wording: a falling mean or a leftover database name is only caught here.
        falling = {**data, "means": data["means"].assign(mean_r_full=data["means"]["mean_r_full"][::-1].to_numpy())}
        check("the page shows its text without raising (falling mean, leftover database name)",
              "keep rising up to 1,200" in ex.takeaways(conn, falling)["reliability"]
              and ex.plain_treatment("Kept in player_match.") == "Kept in player_match.")
        check("data quality takeaway: says the totals are checked when the database is built",
              "every metric total matches the raw events (checked when the database is built)" in texts["data_quality"])
        caveat_text = " ".join(ex.caveats(conn))
        subheaders = [h.value for h in at.subheader]
        check("data quality: the subheading is 'Limitations' (not 'Caveats'), with transfers (5), Pajor and xG",
              "Limitations" in subheaders and "Caveats" not in subheaders
              and f"{EDA_DOC['transfers']} players moved clubs" in caveat_text and ex.PAJOR_CAVEAT in caveat_text
              and "npxG" in caveat_text and all(c in markdown for c in ex.caveats(conn)))
    conn.close()

    # The Overview's link scrolls to its section once.
    at.query_params["section"] = "correlations"
    at.run()
    scrolls = [c for c in at.get("bidi_component")
               if c.proto.component_name == "explore_scroll" and json.loads(c.proto.json) == "correlations"]
    check("?section=correlations: the page scrolls there once (the parameter is then removed)",
          not at.exception and scrolls and "section" not in at.query_params)
    for finding_id, section in ex.FINDING_SECTIONS.items():
        check(f"the Overview's '{finding_id}' finding links to an Explore section", section in ex.SECTION_IDS)


def check_explore_page() -> None:
    print("11. Explore the data: the full data table pop-up (AppTest, offline mode)")
    from streamlit.testing.v1 import AppTest

    from src import player_profile as pp
    from src.fit_finder import SHORT_METRIC_NAMES

    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls):
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=90).run()
        at.switch_page("views/explore.py").run()
        clean = lambda label: check(f"{label}: no exception or error", not at.exception and not at.error,
                                    "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))
        clean("load")
        check("title in sentence case: 'Explore the data'", [t.value for t in at.title] == ["Explore the data"])
        check("no 'coming soon' note and no st.info box",
              not at.info and not any(n.startswith("Coming soon") for n in notes(at)))
        check("closed: one primary button, no table yet", not at.dataframe
              and [b.label for b in at.main.button] == ["Open the full data table"])  # the sidebar may list watched players
        check_explore_sections(at)
        at.main.button[0].click().run()
        clean("open the pop-up")
        table = at.dataframe[0].value if at.dataframe else None
        check("pop-up: all 168 players with goals, assists and all 14 metrics",
              table is not None and len(table) == 168
              and {"Player", "Position", "Club", "Nationality", "Minutes", "Matches", "Goals", "Assists"}
              | set(SHORT_METRIC_NAMES.values()) <= set(table.columns))
        with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
            goals, npxg = conn.execute("SELECT goals, ROUND(npxg_p90, 2) FROM player_season_p90 "
                                       "WHERE player_name = 'Lea Schüller'").fetchone()
        conn.close()
        lea = table[table["Player"] == "Lea Schüller"].iloc[0] if table is not None else None
        check("values match the database (Lea Schüller: goals, npxG per 90)", lea is not None
              and lea["Goals"] == goals and lea[SHORT_METRIC_NAMES["npxg"]] == npxg)
        # Design system: flags are allowed next to a nationality, via nationality_text() only.
        check("nationality_text: flag then country name; unknown countries without a flag",
              pp.nationality_text("Germany") == "\U0001F1E9\U0001F1EA Germany"
              and pp.nationality_text("United States of America") == "\U0001F1FA\U0001F1F8 USA"
              and pp.nationality_text("Atlantis") == "Atlantis")
        # AppTest reruns the whole script on a widget change, which closes a dialog (a browser reruns only
        # the dialog), so the filters are preset and the pop-up is opened again.
        at.session_state["explore_position"] = "Striker"
        [b for b in at.button if b.label == "Open the full data table"][0].click().run()
        clean("filter by position")
        check("position filter: 23 strikers", at.dataframe and len(at.dataframe[0].value) == 23
              and set(at.dataframe[0].value["Position"]) == {"Striker"})
        at.session_state["explore_search"] = "Bayern"
        [b for b in at.button if b.label == "Open the full data table"][0].click().run()
        clean("search")
        shown = at.dataframe[0].value if at.dataframe else None
        check("search narrows to strikers from Bayern", shown is not None and 0 < len(shown) < 23
              and all("Bayern" in club for club in shown["Club"]))


def check_watch_links() -> None:
    print("12. Watchlist stars on the cards (AppTest, temporary watchlist file)")
    import tempfile

    from streamlit.testing.v1 import AppTest

    import src.watchlist as watchlist

    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        ids = dict(conn.execute("SELECT player_name, player_id FROM player_season_p90").fetchall())
    conn.close()
    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls), \
            mock.patch.object(watchlist, "WATCHLIST_PATH", Path(folder) / "watchlist.json"):
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=90).run()
        at.switch_page("views/player_profile.py")
        at.query_params.update({"watch": str(ids["Lea Schüller"]), "group": "Striker"})
        at.run()
        check("star link: no exception or error", not at.exception and not at.error,
              "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))
        check("star adds her to the watchlist file, and the toast says so",
              watchlist.load_watchlist() == [ids["Lea Schüller"]]
              and any("Lea Schüller added to your watchlist" in t.value for t in at.toast))
        check("the list's group comes back and no player is opened",
              at.selectbox(key="profile_group").value == "Striker" and at.selectbox(key="profile_player").value is None)
        check("the navigation counts her in the same run, and the sidebar has no watchlist any more",
              "Watchlist (1)" in nav_titles(at) and not at.sidebar.get("page_link")
              and not at.sidebar.button, str(nav_titles(at)))
        at.query_params.update({"watch": str(ids["Lea Schüller"]), "group": "Striker"})
        at.run()
        check("a second click removes her", watchlist.load_watchlist() == []
              and any("Lea Schüller removed from your watchlist" in t.value for t in at.toast))
        at.query_params.update({"watch": "999999999"})
        at.run()
        check("an unknown id changes nothing and shows no error", watchlist.load_watchlist() == []
              and not at.exception and not at.error)


def check_watchlist_page() -> None:
    print("13. Watchlist page (AppTest, temporary watchlist file)")
    import tempfile

    from streamlit.testing.v1 import AppTest

    import src.watchlist as watchlist

    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        ids = dict(conn.execute("SELECT player_name, player_id FROM player_season_p90").fetchall())
    conn.close()
    lea, popp = ids["Lea Schüller"], ids["Alexandra Popp"]
    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls), \
            mock.patch.object(watchlist, "WATCHLIST_PATH", Path(folder) / "watchlist.json"):

        def open_page():
            at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=90).run()
            at.switch_page("views/watchlist.py").run()
            return at

        def clean(at, label):
            check(f"{label}: no exception or error", not at.exception and not at.error,
                  "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))

        at = open_page()
        clean(at, "empty watchlist")
        titles = nav_titles(at)
        check("empty: navigation says 'Watchlist', after Player profiles", "Watchlist" in titles
              and titles.index("Watchlist") == titles.index("Player profiles") + 1, str(titles))
        check("empty: the message (sage panel note, no st.info box) and one button to Player profiles, no cards",
              not at.info and notes(at, panel=True) == ["Your watchlist is empty. Star a player on a card or her profile "
                                             "to save her here."]
              and [b.label for b in at.main.button] == ["Browse player profiles"] and "pp-card" not in badge_html(at))
        at.main.button[0].click().run()
        check("the empty-state button opens Player profiles", [t.value for t in at.title] == ["Player profiles"])

        watchlist.save_watchlist([lea, popp])
        at = open_page()
        clean(at, "two players")
        html = badge_html(at)
        check("navigation title shows the count: 'Watchlist (2)'", "Watchlist (2)" in nav_titles(at))
        check("cards in the order added (Lea Schüller, then Alexandra Popp), as a wrapping grid",
              'class="pp-grid"' in html and "pp-row" not in html.split("</style>")[-1]
              and html.count('class="pp-card has-star"') == 2 and html.index("Lea Schüller") < html.index("Alexandra Popp"))
        check("each card opens her Player Profile page, not ?player= on this page",
              all(f'class="pp-open" href="player_profile?player={pid}"' in html for pid in (lea, popp))
              and 'href="?player=' not in html)
        check("each star is filled and links to ?watch=<id>",
              all(f'class="pp-watch is-on" href="?watch={pid}"' in html for pid in (lea, popp))
              and html.count("pp-watch is-on") == 2)
        downloads = at.get("download_button")
        check("count caption and 'Download watchlist (CSV)' above the cards",
              any(c.value.startswith("2 saved players") for c in at.caption) and len(downloads) == 1
              and downloads[0].proto.label == "Download watchlist (CSV)")

        at.query_params["watch"] = str(lea)
        at.run()
        clean(at, "star removes")
        html = badge_html(at)
        check("the star removes her: file, toast, page and navigation count update",
              watchlist.load_watchlist() == [popp]
              and any("Lea Schüller removed from your watchlist" in t.value for t in at.toast)
              and html.count('class="pp-card has-star"') == 1 and "Lea Schüller" not in html.split("</style>")[-1]
              and "Watchlist (1)" in nav_titles(at))


def check_overview_page() -> None:
    print("14. Overview landing page (AppTest, offline mode, temporary watchlist file)")
    import tempfile

    from streamlit.testing.v1 import AppTest

    import src.watchlist as watchlist
    from app.shared import BRIEF_CLICKED
    from scripts import run_eda
    from src import overview
    from src.clubs import alphabetical_key, display_teams
    from src.fit_finder import BASIS_MANUAL, SHORT_METRIC_NAMES
    from src.pitch import SELECTED_FILL, ZONES
    from src.player_profile import POSITION_CODES

    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        counts = (conn.execute("SELECT COUNT(*) FROM player_season_p90 WHERE minutes >= 600").fetchone()[0],
                  conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0],
                  conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0])
        pool = conn.execute("SELECT player_id, player_name, position_group, teams, goals, assists, "
                            "pass_completion_pct FROM player_season_p90 WHERE minutes >= 600 "
                            "ORDER BY minutes DESC").fetchall()
        findings = {fid: overview.finding(conn, fid) for fid in overview.FINDING_IDS}
        eda_numbers = run_eda.expected_insight_numbers(conn, 600)
    conn.close()
    group_of = {pid: group for pid, _, group, *_ in pool}

    # Season leaders, recomputed here: the top value among 600+ minutes, ties by name (accent-aware).
    expected_leaders = []
    for index, label in ((4, "Goals"), (5, "Assists"), (6, "Pass accuracy")):
        top = max(row[index] for row in pool)
        best = sorted((row for row in pool if row[index] == top), key=lambda row: alphabetical_key(row[1]))[0]
        expected_leaders.append((label, f"{top:.1f}%" if index == 6 else f"{int(top)}", best[0], best[1],
                                 display_teams(best[3]), sum(row[index] == top for row in pool) > 1))

    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls), \
            mock.patch.object(parser_module, "call_llm", no_model_calls), \
            mock.patch.object(report_module, "call_llm", no_model_calls), \
            mock.patch.object(watchlist, "WATCHLIST_PATH", Path(folder) / "watchlist.json"):

        def open_page():
            at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=120).run()
            at.switch_page("views/overview.py").run()
            return at

        def clean(at, label):
            check(f"{label}: no exception or error", not at.exception and not at.error,
                  "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))

        def component(at, name: str) -> str:
            return " ".join(json.loads(e.proto.json) for e in at.get("bidi_component")
                            if e.proto.component_name == name)

        # --- Band, steps, one primary button ---
        at = open_page()
        clean(at, "empty watchlist")
        html = badge_html(at)
        captions = [c.value for c in at.main.caption]
        check("band: heading as the page title, league label, model status 'Offline mode' (no key)",
              [t.value for t in at.title] == ["Find the player who fits your system"]
              and '<span class="tf-band-label">FRAUEN-BUNDESLIGA · 2023/24</span>' in html
              and '<span class="tf-band-status">Offline mode</span>' in html)
        check("band: the meta line from the database",
              f"{counts[0]} players · {counts[1]} clubs · {counts[2]} matches · StatsBomb open data" in captions,
              str(captions[:2]))
        check("band: no trust badges (no badge of any kind on the page)",
              'class="tf-badge"' not in html and "Goals match every final score" not in html
              and "Reports fact-checked" not in html)
        check("one primary button on the page: 'Find players' (no tool cards, no scope tiles)",
              [b.label for b in at.main.button if b.proto.type == "primary"] == ["Find players"]
              and not at.main.metric and "panel_tool" not in html)
        steps = [c for c in captions if c.startswith(":material/") and "arrow_forward" not in c]
        check("how it works: three steps with Material icons, one line each",
              steps == [":material/edit_note: Describe the player",
                        ":material/leaderboard: Code ranks every player in that position",
                        ":material/fact_check: AI writes a fact-checked report"], str(steps))

        # --- Briefs: the cards ---
        cards = component(at, "overview_briefs")
        brief_keys = re.findall(r'<button type="button" class="tf-brief" data-brief="(\w+)"', cards)
        check("four brief cards (buttons), each with chip, title, its weighted metrics (dots) and a mini pitch",
              brief_keys == [b["key"] for b in overview.BRIEFS]
              and all(f'>{POSITION_CODES[b["group"]]}</span><span class="tf-brief-title">{b["title"]}</span>' in cards
                      and all(SHORT_METRIC_NAMES[m] in cards for m in b["weights"]) for b in overview.BRIEFS)
              and cards.count('<span class="tf-dot"') == sum(len(b["weights"]) for b in overview.BRIEFS)
              and cards.count('<svg class="tf-mini-pitch"') == 4, str(brief_keys))
        pitches = re.findall(r'<svg class="tf-mini-pitch".*?</svg>', cards)
        check("each mini pitch highlights exactly its group's zone(s)",
              all(svg.count(f'fill="{SELECTED_FILL}"') == len(ZONES[b["group"]])
                  for svg, b in zip(pitches, overview.BRIEFS)))
        from src.fit import ALLOWED_METRICS
        check("brief weights use ALLOWED_METRICS keys and slider values 1-5",
              all(set(b["weights"]) <= set(ALLOWED_METRICS) and all(1 <= v <= 5 for v in b["weights"].values())
                  for b in overview.BRIEFS))

        # --- Leaders ---
        leaders_html = html[html.index('<div class="tf-leaders">'):].split("</div></div></div>")[0]
        shown = []
        for tile in leaders_html.split('<div class="tf-leader" data-leader="')[1:]:  # one chunk per tile
            value = re.search(r'<div class="tf-leader-value">([^<]+)', tile)[1]
            link = re.search(r'href="player_profile\?player=(\d+)" target="_self">([^<]+)</a>', tile)
            shown.append((tile.split('"', 1)[0], value, int(link[1]), unescape(link[2]),
                          unescape(re.search(r'<div class="tf-leader-club">([^<]+)', tile)[1]),
                          "tf-leader-tied" in tile.split('<a class="tf-leader-name"')[0]))
        check("season leaders equal the database: goals, assists (season totals), pass accuracy (season %, one decimal)",
              shown == expected_leaders and re.fullmatch(r"\d+\.\d%", expected_leaders[2][1]),
              f"{shown} vs {expected_leaders}")
        labels = re.findall(r'<div class="tf-leader-label">(.*?)</div>', leaders_html)
        check("leader labels: 'Goals · season total', 'Assists · season total', 'Pass accuracy · season' with its "
              "group-colour dot; no rank pill on any tile",
              [re.sub(r"<[^>]+>", "", label) for label in labels]
              == ["Goals · season total", "Assists · season total", "Pass accuracy · season"]
              and '<span class="tf-dot"' in labels[2] and "tf-dot" not in labels[0] + labels[1]
              and "tf-pill" not in leaders_html and "tf-leader-rank" not in leaders_html, str(labels))

        # Ties, in an in-memory copy (player_season_p90 is a view over player_match).
        with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as source:
            copy = sqlite3.connect(":memory:")
            source.backup(copy)
        source.close()

        def player(name: str) -> int:
            return copy.execute("SELECT player_id FROM players WHERE player_name = ?", (name,)).fetchone()[0]

        # Goals: Alexandra Popp gets the missing goals in one of her matches.
        popp = player("Alexandra Popp")
        popp_goals = copy.execute("SELECT goals FROM player_season_p90 WHERE player_id = ?", (popp,)).fetchone()[0]
        copy.execute("UPDATE player_match SET goals = goals + ? WHERE player_id = ? AND match_id = "
                     "(SELECT MIN(match_id) FROM player_match WHERE player_id = ?)",
                     (int(expected_leaders[0][1]) - int(popp_goals), popp, popp))
        # Pass accuracy: Glódís Perla Viggósdóttir gets the leader's exact completed and attempted totals
        # (all in one match), so SUM(completed) * 100.0 / SUM(attempted) is bit-identical.
        completed, attempted = copy.execute(
            "SELECT SUM(passes_completed), SUM(passes_attempted) FROM player_match WHERE player_id = ?",
            (expected_leaders[2][2],)).fetchone()
        glodis = player("Glódís Perla Viggósdóttir")
        copy.execute("UPDATE player_match SET passes_completed = 0, passes_attempted = 0 WHERE player_id = ?", (glodis,))
        copy.execute("UPDATE player_match SET passes_completed = ?, passes_attempted = ? WHERE player_id = ? AND "
                     "match_id = (SELECT MIN(match_id) FROM player_match WHERE player_id = ?)",
                     (completed, attempted, glodis, glodis))
        tied_goals, _, tied_passing = overview.season_leaders(copy)
        copy.close()
        check(f"ties show 'tied' and the first by name: Alexandra Popp before {expected_leaders[0][3]} (goals), "
              f"Glódís Perla Viggósdóttir before {expected_leaders[2][3]} (pass accuracy)",
              tied_goals["tied"] and tied_goals["name"] == "Alexandra Popp"
              and tied_goals["value"] == expected_leaders[0][1]
              and tied_passing["tied"] and tied_passing["name"] == "Glódís Perla Viggósdóttir"
              and tied_passing["value"] == expected_leaders[2][1]
              and overview.leader_tiles_html([tied_passing], "x?player=").count(
                  '<span class="tf-leader-tied">tied</span>') == 1, f"{tied_goals} {tied_passing}")

        # --- Did you know? ---
        chosen = at.session_state["overview_finding"]
        check("did you know: one finding per session, shown with the link to Explore the data",
              chosen in overview.FINDING_IDS and any(m.value == findings[chosen] for m in at.main.markdown)
              and any(p.proto.label == "Explore the data →" for p in at.main.get("page_link")))
        from src.explore import FINDING_SECTIONS
        check("did you know: the link lands on the matching Explore section (?section=...)",
              any(p.proto.label == "Explore the data →" and p.proto.query_string == f"section={FINDING_SECTIONS[chosen]}"
                  for p in at.main.get("page_link")),
              str([p.proto.query_string for p in at.main.get("page_link")]))
        wanted = {"confounding": eda_numbers["confounding"][:2],
                  "pooling_hides_links": eda_numbers["pooling_hides_links"][:2],
                  "threshold": [eda_numbers["threshold"][i] for i in (3, 5, 8, 9, 10, 11)],
                  "team_level": [eda_numbers["team_level"][i] for i in (0, 1, 8)]}
        for fid, text in findings.items():
            plain = text.replace("−", "-")
            check(f"finding '{fid}': its numbers equal scripts/run_eda.py's ({', '.join(wanted[fid])})",
                  all(re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", plain) for n in wanted[fid]), text)
        check("finding texts as agreed ('simply' dropped; 600 and 900 minutes; top two and bottom two clubs)",
              "simply" not in findings["confounding"] and "strikers shoot more and pass less" in findings["confounding"]
              and "full backs lead one, attacking midfielders the other" in findings["pooling_hides_links"]
              and "so the app keeps 600 and marks the less dependable metrics" in findings["threshold"]
              and "without the top two and bottom two clubs" in findings["team_level"])
        at.session_state["overview_finding"] = "team_level"
        at.run()
        check("a session keeps its finding across reruns",
              any(m.value == findings["team_level"] for m in at.main.markdown))

        # --- Watchlist, empty ---
        check("empty watchlist: one short note pointing to the ☆, no list, no 'See all'",
              "No saved players yet. Use the ☆ on a player's profile or in the Fit finder shortlist to watch her."
              in notes(at) and not component(at, "fit_finder_shortlist") and not at.info
              and not any(p.proto.label.startswith("See all") for p in at.main.get("page_link")))
        search = at.selectbox(key="overview_search")
        check("search: one empty box over the whole pool, 'Find a player or club'",
              search.value is None and len(search.options) == counts[0] and search.proto.placeholder == "Find a player or club")

        # --- Hand-off: the request text ---
        at.main.button[0].click().run()
        clean(at, "empty request")
        check("an empty request stays on the Overview with a short hint",
              [t.value for t in at.title] == ["Find the player who fits your system"]
              and overview.EMPTY_REQUEST in [c.value for c in at.main.caption])
        text = "a pressing striker who gets lots of shots"
        at.text_input(key="overview_request").input(text)
        at.main.button[0].click().run()
        clean(at, "request hand-off")
        outcome = at.session_state["outcome"]
        pid = at.session_state["parse_id"]
        check("the request arrives in the Fit finder's text box and is parsed there (offline rules, no model call)",
              [t.value for t in at.title] == ["Fit finder"] and at.text_area(key="request_text").value == text
              and outcome.status == "ok" and outcome.source == "offline"
              and at.session_state["parsed_text"] == text and at.session_state[f"group_{pid}"] == "Striker"
              and at.session_state["profile_source"] == ff.BASIS_REQUEST
              and len(component(at, "fit_finder_shortlist")) > 0, f"{outcome.status} {outcome.source}")

        # --- Hand-off: every brief ---
        for item in overview.BRIEFS:
            at.switch_page("views/overview.py").run()
            at.session_state[BRIEF_CLICKED] = item["key"]  # what the card's click callback stores
            at.run()
            clean(at, f"brief '{item['title']}'")
            state = at.session_state
            pid = state["parse_id"]
            check(f"brief '{item['title']}' opens the Fit finder with {item['group']} and its weights, by hand",
                  [t.value for t in at.title] == ["Fit finder"]
                  and state[f"group_{pid}"] == item["group"] and at.selectbox(key=f"group_{pid}").value == item["group"]
                  and state[f"metrics_{pid}"] == list(item["weights"])
                  and all(at.slider(key=f"w_{pid}_{m}").value == v for m, v in item["weights"].items())
                  and at.slider(key=f"min_{pid}").value == 600
                  and state["profile_source"] == BASIS_MANUAL and "outcome" not in state and "parsed" not in state
                  and not at.text_area(key="request_text").value
                  and len(component(at, "fit_finder_shortlist")) > 0,
                  str({k: state[k] for k in (f"group_{pid}", f"metrics_{pid}")}))
        check("a brief after a text search: the request and its outcome are cleared, the report basis is manual",
              ff.report_basis(at.session_state["parsed"] if "parsed" in at.session_state else None, None)
              == BASIS_MANUAL)

        # --- Watchlist, filled ---
        recent = [pid for pid, *_ in pool[:7]]  # seven players, in the order added
        watchlist.save_watchlist(recent)
        at = open_page()
        clean(at, "seven watched players")
        table = component(at, "fit_finder_shortlist")
        row_ids = [int(i) for i in re.findall(r'<tr data-player-id="(\d+)"', table)]
        check("watchlist: the 5 most recently added players, newest first", row_ids == recent[::-1][:5], str(row_ids))
        clubs_of = {pid: display_teams(teams) for pid, _, _, teams, *_ in pool}
        names_of = {pid: name for pid, name, *_ in pool}
        check("each row: small position chip with the group as tooltip, name linking to her profile with her club "
              "on a second line in the same wrapping cell (no Club column), ★ button",
              all(f'<span class="tf-chip is-small" title="{group_of[pid]}"' in table
                  and f'>{POSITION_CODES[group_of[pid]]}</span>' in table
                  and f'<td data-col="Player" class="tf-stack"><a href="player_profile?player={pid}" target="_self">'
                      f'{names_of[pid]}</a><span class="tf-stack-sub">{clubs_of[pid]}</span></td>' in unescape(table)
                  and f'class="tf-star is-on" data-watch="{pid}"' in table for pid in row_ids)
              and table.count('class="tf-star is-on"') == 5
              and re.findall(r'<th data-col="(\w+)"', table) == ["Pos", "Player", "Watch"])
        links = [p.proto for p in at.main.get("page_link") if p.proto.label.startswith("See all")]
        check("'See all (7) →' links to the Watchlist page",
              len(links) == 1 and links[0].label == "See all (7) →" and links[0].page.endswith("watchlist"),
              str([link.label for link in links]))

        # --- Search ---
        lea = next(pid for pid, name, *_ in pool if name == "Lea Schüller")
        at.selectbox(key="overview_search").select(lea).run()
        clean(at, "search")
        check("picking a player opens her profile with her position group",
              [t.value for t in at.title] == ["Player profiles"]
              and at.selectbox(key="profile_player").value == lea
              and at.selectbox(key="profile_group").value == group_of[lea])
        at.switch_page("views/overview.py").run()
        clean(at, "back to the Overview")
        check("back on the Overview: it stays there and the search is empty",
              [t.value for t in at.title] == ["Find the player who fits your system"]
              and at.selectbox(key="overview_search").value is None)


def check_about_page() -> None:
    print("17. About the data: goals and assists, the assist definition, reliability tiers (AppTest, offline mode)")
    import inspect

    from streamlit.testing.v1 import AppTest

    from src import eda, metrics
    from src.explore import SECTION_IDS
    from src.fit import ALLOWED_METRICS

    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls):
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=120).run()
        at.switch_page("views/about.py").run()
        check("about: no exception or error", not at.exception and not at.error,
              "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))
        markdown = " ".join(m.value for m in at.markdown)
        goals = ("Goals and assists are shown on the player cards and profiles, but they are not used in the fit "
                 "score: over one season they depend a lot on luck. **npxG** is the main measure of goal threat.")
        check("about: the goals and assists sentence replaces 'no goals or conversion metric'",
              goals in markdown and "conversion metric" not in markdown and "closest measure of goal threat" not in markdown)
        check("about: goals and assists really are outside the fit score (not in ALLOWED_METRICS)",
              "goals" not in ALLOWED_METRICS and "assists" not in ALLOWED_METRICS)
        assists = ("Assists follow StatsBomb's definition: the pass that directly sets up the goal-scoring shot, "
                   "from the event data.")
        definition = next(d.definition for d in metrics.DISPLAY_TOTALS if d.name == "assists")
        check("about: the assist sentence is on the page, under the goals sentence",
              assists in markdown and markdown.index(assists) > markdown.index(goals))
        check("about: assists are counted as StatsBomb's goal-assist passes (src/metrics.py)",
              "pass_goal_assist" in definition
              and 'assists=is_pass & player_events["pass_goal_assist"].eq(True)'
              in inspect.getsource(metrics.player_match_stats))
        with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
            goals_total, assists_total = conn.execute("SELECT SUM(goals), SUM(assists) FROM player_match").fetchone()
        conn.close()
        check("about: at most one assist per goal in the data", 0 < assists_total <= goals_total,
              f"{assists_total} assists, {goals_total} goals")

        table = at.dataframe[0].value if at.dataframe else None
        labels = list(table["Reliability"]) if table is not None else []
        check("about: the tier table carries the cut-offs from src/eda.py (high from 0.70, moderate 0.55 to 0.70, "
              "low below 0.55)",
              (eda.HIGH_RELIABILITY, eda.MODERATE_RELIABILITY) == (0.70, 0.55)
              and labels[:2] == ["High (from 0.70)", "Moderate (0.55 to 0.70)"]
              and len(labels) == 3 and labels[2].startswith("Lower (below 0.55, marked "), str(labels))
        tiers = reliability_tiers_for_check()
        check("about: each tier lists the metrics in that tier (metric_reliability at 600)",
              table is not None and all(
                  set(filter(None, row["Metrics"].split(", "))) == {ff.SHORT_METRIC_NAMES[m] for m in ff.SHORT_METRIC_NAMES
                                                                   if tiers.get(m) == tier}
                  for tier, (_, row) in zip(("high", "moderate", "low"), table.iterrows())))
        links = [p.proto for p in at.main.get("page_link")]
        reliability_links = [l for l in links if l.query_string == "section=reliability"]
        check("about: a link to the Reliability section of Explore the data (?section=reliability)",
              len(reliability_links) == 1 and reliability_links[0].page.removesuffix(".py").endswith("explore")
              and reliability_links[0].label == "Reliability against minutes in Explore the data →"
              and "reliability" in SECTION_IDS, str([(l.label, l.page, l.query_string) for l in links]))

        # Following the link: Explore with ?section=reliability scrolls to that section.
        at.switch_page("views/explore.py")
        at.query_params["section"] = "reliability"
        at.run()
        scrolls = [c for c in at.get("bidi_component")
                   if c.proto.component_name == "explore_scroll" and json.loads(c.proto.json) == "reliability"]
        check("about: the link lands on Explore's Reliability section", not at.exception and len(scrolls) == 1
              and "Reliability vs minutes" in [h.value for h in at.header])


def reliability_tiers_for_check() -> dict[str, str]:
    """Return each metric's tier at 600 minutes, as the About page's table uses it (src/eda.metric_reliability)."""
    from src import eda

    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        table = eda.metric_reliability(conn, 600)
    conn.close()
    return dict(zip(table["metric"], table["tier"]))


def check_start_page() -> None:
    print("16. The app starts on the Overview (AppTest, offline mode)")
    from streamlit.testing.v1 import AppTest

    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls):
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=120).run()  # no page chosen
        check("first load: no exception or error", not at.exception and not at.error,
              "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))
        pages = {page["page_name"]: page for page in at._registered_pages.values()}
        check("with no page chosen the Overview runs: its title, and the page that ran is the Overview",
              [t.value for t in at.title] == ["Find the player who fits your system"]
              and at._finished_page_script_hash == pages["Overview"]["page_script_hash"])
        check("the Overview is the default page: served at the bare URL '/', every other page at its own path",
              pages["Overview"]["url_pathname"] == ""
              and all(page["url_pathname"] for name, page in pages.items() if name != "Overview"), str(
                  {name: page["url_pathname"] for name, page in pages.items()}))


def check_heading_anchors() -> None:
    print("15. No heading anchor links on any page (AppTest, offline mode)")
    from streamlit.testing.v1 import AppTest

    from app.shared import BRIEF_CLICKED

    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER")}
    with mock.patch.dict(os.environ, environment, clear=True), \
            mock.patch.object(llm, "SECRETS_PATH", PROJECT_ROOT / "no-such-dir" / "secrets.toml"), \
            mock.patch.object(llm, "call_llm", no_model_calls), \
            mock.patch.object(parser_module, "call_llm", no_model_calls), \
            mock.patch.object(report_module, "call_llm", no_model_calls):
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=120).run()

        def headings() -> list:
            return [*at.title, *at.header, *at.subheader]

        def no_anchors(label: str, expected: list[str]) -> None:
            found = headings()
            texts = [h.value for h in found]
            check(f"{label}: no exception or error", not at.exception and not at.error,
                  "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))
            check(f"{label}: every heading has its anchor link hidden ({len(found)} headings)",
                  found and all(h.proto.hide_anchor for h in found) and all(e in texts for e in expected),
                  str([h.value for h in found if not h.proto.hide_anchor] or texts)[:300])

        at.switch_page("views/overview.py").run()
        no_anchors("Overview", ["Find the player who fits your system", "Start from a scouting brief",
                                "Season leaders", "Did you know?", "Player search", "Watchlist"])
        at.session_state[BRIEF_CLICKED] = "pressing_striker"  # a brief: the Fit finder with a shortlist
        at.run()
        at.switch_page("views/fit_finder.py").run()  # AppTest reruns its own page, so stay on the Fit finder
        [b for b in at.button if b.label == "Write scouting report"][0].click().run()
        no_anchors("Fit finder with a shortlist and a report",
                   ["Fit finder", "Shortlist: top 10 strikers", "Scouting report"])
        check("Fit finder: the report's name header and its section subheaders are among them",
              len(at.header) >= 1 and len(at.subheader) > 2)
        at.switch_page("views/player_profile.py").run()
        with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
            lea = conn.execute("SELECT player_id FROM player_season_p90 WHERE player_name = 'Lea Schüller'").fetchone()[0]
        conn.close()
        at.selectbox(key="profile_player").set_value(lea).run()
        no_anchors("Player profile with a player", ["Player profiles", "Lea Schüller"])
        for page, title in (("views/watchlist.py", "Watchlist"), ("views/explore.py", "Explore the data"),
                            ("views/about.py", "About the data")):
            at.switch_page(page).run()
            no_anchors(title, [title])


def main() -> None:
    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        check_controls()
        check_edits()
        check_display(conn)
        check_parse_rules()
        check_reports(conn)
    conn.close()
    check_pitch()
    check_time_budget()
    check_manual_start()
    check_profile_page()
    check_explore_page()
    check_watch_links()
    check_watchlist_page()
    check_overview_page()
    check_heading_anchors()
    check_start_page()
    check_about_page()
    check_page()
    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        sys.exit(1)
    print("All app checks passed.")


if __name__ == "__main__":
    main()

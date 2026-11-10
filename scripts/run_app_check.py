"""Check the app's logic (src/fit_finder.py, src/pitch.py) and smoke-test the page offline.

No real API calls: model calls are replaced by simulated replies or by a
function that fails the check if it is ever called. The page smoke test uses
streamlit.testing.v1.AppTest with no API key configured.

Run from the project root with: python scripts/run_app_check.py
"""

import json
import os
import sqlite3
import sys
from dataclasses import replace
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


def check_display(conn) -> None:
    print("3. Labels, flags, breakdown")
    check("teams after a move", ff.format_teams("VfL Wolfsburg WFC,Köln") == "VfL Wolfsburg WFC / Köln"
          and ff.format_teams("Köln") == "Köln")
    check("fit summary", ff.fit_summary(78.69, 1, 23, "Striker") == "Strong fit · #1 of 23 strikers · 78.7/100")
    check("label agrees with the one-decimal score", ff.fit_summary(84.96, 2, 23, "Striker").startswith("Excellent fit")
          and "85.0/100" in ff.fit_summary(84.96, 2, 23, "Striker"))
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
    flagged = set(table.loc[table["Flag"] == "Limited minutes", "Player"])
    expected = set(result.table.loc[result.table["minutes"] < 900, "player"])
    check("limited-minutes flag matches minutes < 900", flagged == expected and "Fenna Kalma" in flagged, str(flagged))
    parts = ff.breakdown(result)
    sums = parts.groupby("player")["contribution"].sum()
    scores = result.table.set_index("player")["fit_score"]
    check("breakdown segments add up to each fit score",
          all(abs(sums[p] - scores[p]) < 1e-9 for p in scores.index) and len(parts) == 40)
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
    check("badge and source label", ff.grounding_badge(report) == ("Fact check: verified", "green")
          and ff.report_source_label(report) == "Offline template")
    grounded = json.dumps(report.sections)
    with mock.patch.object(report_module, "call_llm", side_effect=[grounded]) as call, \
            mock.patch.object(report_module, "active_model", return_value=("gemini", "test-model")):
        report = ff.write_report(conn, "pressing striker", result, player_id, has_key=True, timeout=18)
    check("with a key: model report, timeout passed", report.source == "llm"
          and call.call_args.kwargs.get("timeout") == 18
          and ff.report_source_label(report) == "AI model (gemini, test-model)")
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

        def clean(label):
            check(f"{label}: no exception or error", not at.exception and not at.error,
                  "; ".join([e.value for e in at.exception] + [e.value for e in at.error]))

        clean("first load")
        check("sidebar says offline mode", any("Offline mode" in c.value for c in at.sidebar.caption))
        check("title", [t.value for t in at.title] == ["Tactical-Fit Finder"])

        at.button[0].click().run()
        clean("empty search")
        check("empty search gives a friendly message", any("Type a short description" in i.value for i in at.info))

        at.button[1].click().run()  # first example
        clean("example search")
        check("example fills the text box", at.text_area(key="request_text").value == ff.EXAMPLE_REQUESTS[0])
        check("offline badge and note", any("Offline keyword rules" in m.value for m in at.markdown)
              and any(ff.OFFLINE_MODE_NOTE[:40] in m.value for m in at.markdown))
        check("shortlist of 10 strikers", len(at.dataframe) == 1 and len(at.dataframe[0].value) == 10
              and any("Shortlist: top 10 strikers" == s.value for s in at.subheader))

        pid = at.session_state["parse_id"]
        first = at.dataframe[0].value["Player"].tolist()
        at.slider(key=f"w_{pid}_pressures").set_value(1).run()
        clean("weight change")
        check("the shortlist updates when a weight changes", at.dataframe[0].value["Player"].tolist() != first)
        check("edited weights: report will use the weights",
              any("report will describe the profile from the weights" in c.value for c in at.caption))

        at.slider(key=f"min_{pid}").set_value(1200).run()
        clean("minutes 1200")
        check("minutes 1200 still lists players", len(at.dataframe[0].value) > 0
              and (at.dataframe[0].value["Minutes"] >= 1200).all())

        at.selectbox(key=f"group_{pid}").set_value("Center Back").run()
        clean("group change")
        check("group dropdown switches the shortlist", any("center backs" in s.value for s in at.subheader))

        report_button = [b for b in at.button if b.label == "Write scouting report"][0]
        report_button.click().run()
        clean("offline report")
        check("report: six sections shown", sum(m.value.startswith("#### ") for m in at.markdown) == 6)
        check("report: offline template and verified badge",
              any("Offline template" in m.value for m in at.markdown)
              and any("Fact check: verified" in m.value for m in at.markdown))

        at.multiselect(key=f"metrics_{pid}").set_value([]).run()
        clean("no metrics")
        check("no metrics: readable warning", any("at least one metric" in w.value for w in at.warning))

        at.text_area(key="request_text").input("We need a goalkeeper who is good with her feet").run()
        [b for b in at.button if b.label == "Find players"][0].click().run()
        clean("goalkeeper")
        check("goalkeeper: clear rejection, no shortlist",
              any("Goalkeepers are excluded" in w.value for w in at.warning) and not at.dataframe)


def main() -> None:
    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        check_controls()
        check_edits()
        check_display(conn)
        check_parse_rules()
        check_reports(conn)
    conn.close()
    check_pitch()
    check_page()
    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        sys.exit(1)
    print("All app checks passed.")


if __name__ == "__main__":
    main()

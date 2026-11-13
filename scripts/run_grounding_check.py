"""Check src/grounding.py: no false alarms, and every rule catches its error.

1. Every offline report (one per player in the reference pool, under a
   requirement for her group) must come out "verified".
2. Simulated bad reports, each made by changing one thing in Fenna Kalma's
   offline report for a pressing number 9, must be caught by the right rule.
3. generate_report with simulated model replies: a grounded draft is kept,
   a failed draft is regenerated once with the problems fed back, a second
   failure falls back to the offline template, and the first draft's check
   is always kept as first_grounding.

Run from the project root with: python scripts/run_grounding_check.py
"""

import copy
import json
import sqlite3
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import fit  # noqa: E402
from src import report as report_module  # noqa: E402
from src.llm import LLMError  # noqa: E402
from src.fit import METRIC_NAMES  # noqa: E402
from src.grounding import check_grounding, metrics_named  # noqa: E402
from src.report import NO_CAVEATS, build_fact_sheet, complete_reliability_caveat, offline_report  # noqa: E402

DB_PATH = PROJECT_ROOT / "data" / "scouting.db"
REQUEST_TEXT = "A pressing number 9 who works hard off the ball and gets plenty of shots away"
STRIKER = {"pressures": 5, "npxg": 4, "np_shots": 4, "ball_recoveries": 3}
REQUIREMENTS = {
    "Striker": STRIKER,
    "Center Back": {"aerial_duels_won": 2, "progressive_passes": 1, "pass_completion_pct": 1},
    "Full Back/Wing Back": {"progressive_carries": 1, "xa": 1, "tackles_interceptions": 1},
    "Defensive/Central Midfield": {"passes_completed": 1, "ball_recoveries": 1},
    "Attacking Midfield/Winger": {"xa": 1, "key_passes": 1, "successful_dribbles": 1},
}

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'ok' if condition else 'FAIL'}] {label}{f': {detail}' if detail else ''}")
    if not condition:
        failures.append(label)


def check_offline_reports(conn: sqlite3.Connection) -> None:
    print("1. Offline reports (no false alarms)")
    statuses, numbers = Counter(), 0
    phrase_counts, phrase_total = Counter(), [0]
    for group, weights in REQUIREMENTS.items():
        result = fit.fit_scores(conn, {"position_group": group, "weights": weights}, top_n=500)
        for player_id, player in zip(result.table["player_id"], result.table["player"]):
            report = offline_report(build_fact_sheet(conn, result, int(player_id)))
            grounding = check_grounding(report)
            statuses[grounding.status] += 1
            numbers += grounding.numbers_checked
            # Each phrase on its own, one per bullet, as a model copying it would write it.
            sheet = report.fact_sheet
            phrases = [e["phrase"] for k in ("weighted_metrics", "strengths", "weaknesses") for e in sheet[k]]
            alone = replace(report, sections={**report.sections, "playing_style": [f"{p}." for p in phrases]})
            phrase_check = check_grounding(alone)
            phrase_counts[phrase_check.status] += 1
            phrase_total[0] += len(phrases)
            if phrase_check.status != "verified":
                print(f"    {player} phrases: {phrase_check.problems + phrase_check.warnings}")
            if grounding.status != "verified":
                print(f"    {player}: {grounding.problems + grounding.warnings}")
    check(
        f"every fact-sheet phrase verifies on its own ({phrase_total[0]} phrases in {sum(phrase_counts.values())} sheets)",
        set(phrase_counts) == {"verified"}, str(dict(phrase_counts)),
    )
    total = sum(statuses.values())
    check(
        f"all {total} offline reports are verified",
        statuses == Counter({"verified": total}),
        f"{dict(statuses)}, {numbers} numbers checked",
    )


def check_evaluation_cases(conn: sqlite3.Connection) -> None:
    print("1b. Offline reports for every eligible player in every evaluation report case")
    cases = json.loads((PROJECT_ROOT / "evaluation" / "report_cases.json").read_text(encoding="utf-8"))
    statuses, problems = Counter(), []
    for case in cases:
        requirement = {key: case[key] for key in ("position_group", "weights", "min_minutes")}
        result = fit.fit_scores(conn, requirement, top_n=500)
        for player_id, player in zip(result.table["player_id"], result.table["player"]):
            grounding = check_grounding(offline_report(build_fact_sheet(conn, result, int(player_id))))
            statuses[grounding.status] += 1
            if grounding.status != "verified":
                problems.append(f"{case['id']} {player}: {grounding.problems + grounding.warnings}")
    total = sum(statuses.values())
    for problem in problems[:5]:
        print(f"    {problem}")
    check(f"all {total} offline reports across the {len(cases)} cases verify (900 and 1,200 minutes included)",
          statuses == Counter({"verified": total}), str(dict(statuses)))


def check_reliability_caveat(conn: sqlite3.Connection) -> None:
    print("4. Low-reliability caveat completed in code")
    good = kalma_report(conn)
    caveats = good.sections["caveats"]
    line = caveats[-1]
    check("Kalma's offline caveat line names the unflagged low-reliability metrics",
          line == "Low reliability at 600 minutes: successful dribbles, tackles + interceptions.", line)
    check("the display name is 'tackles + interceptions', and both wordings are recognised",
          METRIC_NAMES["tackles_interceptions"] == "tackles + interceptions"
          and metrics_named("Tackles + interceptions: 0.66 per 90.") == {"tackles_interceptions"}
          and metrics_named("tackles won and interceptions") == {"tackles_interceptions"}
          and metrics_named("tackles and interceptions") == {"tackles_interceptions"}
          and metrics_named("successful dribbles, tackles + interceptions") == {"successful_dribbles",
                                                                               "tackles_interceptions"})
    stripped = {**good.sections, "caveats": caveats[:3]}
    completed = complete_reliability_caveat(stripped, good.fact_sheet)
    check("a missing line is added", completed["caveats"][-1] == line)
    check("after completion the warning no longer fires",
          check_grounding(replace(good, sections=completed)).status == "verified")
    partial = {**good.sections, "caveats": caveats[:3] + ["Low reliability at 600 minutes: successful dribbles."]}
    completed = complete_reliability_caveat(partial, good.fact_sheet)
    check("an existing line is completed, without duplicates", completed["caveats"][-1] == line, completed["caveats"][-1])
    check("nothing missing: unchanged", complete_reliability_caveat(good.sections, good.fact_sheet) is good.sections)
    model_style = {**good.sections, "caveats": caveats[:3] + [
        "Successful dribbles and tackles won and interceptions also have low reliability."]}
    check("metrics the model already named (in the old wording) are not repeated",
          complete_reliability_caveat(model_style, good.fact_sheet) is model_style)
    single = {**good.sections, "caveats": NO_CAVEATS}
    sheet = {**good.fact_sheet, "caveats": []}
    completed = complete_reliability_caveat(single, sheet)
    check("the fixed no-limitations sentence is kept and the line follows it",
          completed["caveats"][0] == NO_CAVEATS and completed["caveats"][1].startswith("Low reliability at 600 minutes:"),
          str(completed["caveats"]))
    full = {**good.sections, "caveats": caveats[:3] + ["An extra model caveat."]}
    completed = complete_reliability_caveat(full, good.fact_sheet)
    check("with 4 bullets already, the line joins the last bullet", len(completed["caveats"]) == 4
          and completed["caveats"][-1].endswith(line), completed["caveats"][-1])

    result = fit.fit_scores(conn, {"position_group": "Striker", "weights": STRIKER}, top_n=500)
    player_id = int(result.table.loc[result.table["player"] == "Fenna Kalma", "player_id"].iloc[0])
    draft = json.dumps(stripped)
    with mock.patch.object(report_module, "call_llm", side_effect=[draft]), \
            mock.patch.object(report_module, "active_model", return_value=("gemini", "gemini-test")):
        produced = report_module.generate_report(conn, REQUEST_TEXT, result, player_id)
    check("model draft without the caveat: completed before the fact check, so no warning on either check",
          produced.source == "llm" and produced.first_grounding.status == "verified"
          and produced.grounding.status == "verified" and produced.sections["caveats"][-1] == line)


def kalma_report(conn: sqlite3.Connection):
    result = fit.fit_scores(conn, {"position_group": "Striker", "weights": STRIKER}, top_n=500)
    player_id = int(result.table.loc[result.table["player"] == "Fenna Kalma", "player_id"].iloc[0])
    return offline_report(build_fact_sheet(conn, result, player_id))


def edited(report, **changes):
    """Return a copy of the report with some sections replaced."""
    sections = copy.deepcopy(report.sections)
    sections.update(changes)
    return replace(report, sections=sections)


def replaced(report, section: str, old: str, new: str):
    """Return a copy with old replaced by new in one section (paragraph or bullets)."""
    value = report.sections[section]
    if isinstance(value, list):
        assert any(old in item for item in value), (section, old)
        value = [item.replace(old, new) for item in value]
    else:
        assert old in value, (section, old)
        value = value.replace(old, new)
    return edited(report, **{section: value})


def expect(label: str, report, status: str, needle: str, in_warnings: bool = False) -> None:
    """Check the grounding status and that some problem (or warning) contains needle."""
    grounding = check_grounding(report)
    messages = grounding.warnings if in_warnings else grounding.problems
    hit = [m for m in messages if needle in m]
    check(label, grounding.status == status and bool(hit), f"{grounding.status}: {hit[0] if hit else messages}")


def check_bad_reports(conn: sqlite3.Connection) -> None:
    print("2. Simulated bad reports, one per rule")
    good = kalma_report(conn)
    check("Kalma's offline report is verified", check_grounding(good).status == "verified")
    strengths = good.sections["strengths"]
    shots, aerial = strengths[0], strengths[2]

    expect(
        "1 numbers: a wrong value",
        replaced(good, "strengths", "4.33 per 90", "4.38 per 90"),
        "failed",
        '"4.38"',
    )
    swapped = [shots.replace("4.33", "3.28"), strengths[1], aerial.replace("3.28", "4.33")]
    expect(
        "2 attribution: two metrics' values swapped",
        edited(good, strengths=swapped),
        "failed",
        "belongs to another metric",
    )
    fit_text = good.sections["fit_for_profile"]
    expect(
        "2 attribution: one metric's weight on another",
        edited(good, fit_for_profile=fit_text + " Pressures carry 25% of the score."),
        "failed",
        "gives 25% for pressures",
    )
    expect(
        "2 attribution: another metric's rank phrase",
        edited(good, playing_style="Her pressures are best of 23 strikers."),
        "failed",
        "rank phrase that belongs to another metric",
    )
    expect(
        "3 rank phrases: an invented phrase",
        replaced(good, "strengths", "better than 20 of 22 other strikers", "better than 19 of 22 other strikers"),
        "failed",
        "does not match any rank phrase",
    )
    expect(
        "2+3: a real rank phrase on the wrong metric",
        replaced(good, "strengths", "better than 20 of 22 other strikers", "better than 21 of 22 other strikers"),
        "failed",
        "rank phrase that belongs to another metric",
    )
    expect(
        "3 rank phrases: 'other' dropped",
        replaced(good, "strengths", "better than 20 of 22 other strikers", "better than 20 of 22 strikers"),
        "failed",
        "does not match any rank phrase",
    )
    caveats = good.sections["caveats"]
    expect(
        "4 caveats: one left out",
        edited(good, caveats=caveats[1:]),
        "failed",
        "The Limitations section is missing the limitation",
    )
    expect(
        "5 weighted metrics: one left out of fit_for_profile",
        edited(good, fit_for_profile="Her pressures, npxG and non-penalty shots fit the request."),
        "failed",
        "does not name the weighted metric ball recoveries",
    )
    expect(
        "6 warnings: a quoted percentile",
        edited(good, playing_style=good.sections["playing_style"] + " Her shooting is in the 95th percentile."),
        "failed",
        "quotes a percentile",
        in_warnings=True,
    )
    expect(
        "6 warnings: an ordinal (the number itself is in the fact sheet)",
        replaced(good, "summary", "She ranks 1 of 23", "She ranks 1st of 23"),
        "warnings",
        'ordinal "1st"',
        in_warnings=True,
    )
    expect(
        "7 warnings: an invented age",
        edited(good, playing_style=good.sections["playing_style"] + " At her age she can still improve."),
        "warnings",
        '"age"',
        in_warnings=True,
    )
    expect(
        "7 warnings + 1 numbers: an invented age with a number",
        edited(good, summary=good.sections["summary"] + " She is 25 years old."),
        "failed",
        '"25"',
    )
    expect(
        "8 warnings: a low-reliability metric not named in the caveats",
        edited(good, caveats=caveats[:3]),
        "warnings",
        "successful dribbles has low reliability and is mentioned, but the Limitations section does not name it",
        in_warnings=True,
    )
    expect(
        "messages call the caveats section 'Limitations'",
        edited(good, caveats=list(good.sections["caveats"]) + ["This rests on 33 matches."]),
        "failed",
        'The number "33" in Limitations is not in the fact sheet.',
    )

    def with_level(report, metric: str, level: str):
        """Return a copy whose fact sheet gives a strongest/weakest area another level."""
        sheet = copy.deepcopy(report.fact_sheet)
        for key in ("strengths", "weaknesses"):
            for entry in sheet[key]:
                if entry["metric"] == metric:
                    entry["level"] = level
        return replace(report, fact_sheet=sheet)

    middle = "around the middle of the group"
    # Reports whose bullets already describe these areas as mid-table.
    mid_dribbles = replaced(good, "weaknesses", "0.13 per 90, lowest of 23 strikers, below the group",
                            "0.13 per 90, lowest of 23 strikers, one of her lowest-ranked areas but around the middle "
                            "of the group")
    mid_aerial = replaced(good, "strengths", "better than 20 of 22 other strikers, above the group",
                          "better than 20 of 22 other strikers, one of her highest-ranked areas but around the middle "
                          "of the group")
    expect(
        "levels: 'below the group' for a mid-table weakest area",
        with_level(good, "successful_dribbles", middle),
        "failed",
        "says successful dribbles is below the group, but it is around the middle of the group",
    )
    expect(
        "levels: 'a weakness' for a mid-table weakest area",
        with_level(edited(mid_dribbles, playing_style="Successful dribbles are a clear weakness."),
                   "successful_dribbles", middle),
        "warnings",
        "calls successful dribbles a weakness",
        in_warnings=True,
    )
    expect(
        "levels: 'a strength' for a mid-table strongest area",
        with_level(edited(mid_aerial, playing_style="Aerial duels won are a real strength."), "aerial_duels_won", middle),
        "warnings",
        "calls aerial duels won a strength",
        in_warnings=True,
    )
    honest = with_level(mid_aerial, "aerial_duels_won", middle)
    check("levels: a mid-table area described by its own level verifies", check_grounding(honest).status == "verified",
          str(check_grounding(honest).problems + check_grounding(honest).warnings))
    expect(
        "internals: mentioning the fact sheet",
        edited(good, summary=good.sections["summary"] + " The fact sheet lists no injuries."),
        "warnings",
        'mentions "fact sheet"',
        in_warnings=True,
    )

    print("   Fit verdicts against match fields")
    cases = json.loads((PROJECT_ROOT / "evaluation" / "report_cases.json").read_text(encoding="utf-8"))
    r02 = [c for c in cases if c["id"] == "R02"][0]
    result = fit.fit_scores(conn, {k: r02[k] for k in ("position_group", "weights", "min_minutes")}, top_n=3)
    schuller = offline_report(build_fact_sheet(conn, result, int(result.table.iloc[1]["player_id"])))
    weighted = {e["metric"]: e["match"] for e in schuller.fact_sheet["weighted_metrics"]}
    check("Schüller: aerial duels is a 'no match', npxG a 'clear match'",
          schuller.sections and weighted == {"aerial_duels_won": "no match", "npxg": "clear match"}, str(weighted))
    phrases = [f"{e['phrase'][0].upper()}{e['phrase'][1:]}." for e in schuller.fact_sheet["weighted_metrics"]]
    model_fit = " ".join(phrases + [
        "She clearly meets the requirement for getting on the end of good chances, but she meets the aerial "
        "duels requirement only partly."])
    expect("Schüller: 'only partly' for a 'no match' metric (the model's wording in the last example)",
           edited(schuller, fit_for_profile=model_fit), "failed",
           'describes aerial duels won as only partly met, but its match is "no match"')
    copied = " ".join(phrases + [schuller.fact_sheet["verdict"]])
    check("Schüller: the copied verdict verifies", check_grounding(edited(schuller, fit_for_profile=copied)).status
          == "verified", schuller.fact_sheet["verdict"])
    expect("'clearly meets' for a 'no match' metric",
           edited(schuller, fit_for_profile=" ".join(phrases + ["She clearly meets the request on aerial duels won."])),
           "failed", "describes aerial duels won as clearly met")
    expect("'not met' for a 'clear match' metric",
           edited(schuller, fit_for_profile=" ".join(phrases + [
               "She does not meet the request on non-penalty expected goals (npxG)."])),
           "failed", "describes non-penalty expected goals (npxG) as not met")
    kalma_fit = good.sections["fit_for_profile"]
    check("Kalma: the verdict with a partial match verifies (clear, partly)", check_grounding(good).status == "verified"
          and good.fact_sheet["verdict"] in str(kalma_fit), good.fact_sheet["verdict"])
    expect("'clearly meets' for a 'partial match' metric",
           edited(good, fit_for_profile=str(kalma_fit) + " She clearly meets the request on pressures."),
           "failed", "describes pressures as clearly met")
    check("phrases have no double brackets", all("(" + e["weight"] not in e["phrase"] and
                                                  f", {e['weight']} of the score: " in e["phrase"]
                                                  for e in schuller.fact_sheet["weighted_metrics"]),
          schuller.fact_sheet["weighted_metrics"][1]["phrase"])

    print("   Sources the check allows")
    with_request = replace(
        edited(good, summary=good.sections["summary"] + " She suits the request for a pressing number 9."),
        request=REQUEST_TEXT,
    )
    check("a number from the scout's request is allowed", check_grounding(with_request).status == "verified")
    check(
        "the same number without the request is not",
        check_grounding(replace(with_request, request=None)).status == "failed",
    )
    season = edited(good, summary=good.sections["summary"] + " This covers the 2023/24 season.")
    check("the season named in the system prompt is allowed", check_grounding(season).status == "verified")
    percentile_number = good.fact_sheet["weighted_metrics"][0]["percentile"]
    quoted = edited(good, summary=good.sections["summary"] + f" Pressing: {percentile_number}.")
    check(
        f"a percentile field ({percentile_number}) is not a source",
        check_grounding(quoted).status == "failed",
    )


def check_regeneration(conn: sqlite3.Connection) -> None:
    print("3. Fact check inside generate_report (simulated replies)")
    result = fit.fit_scores(conn, {"position_group": "Striker", "weights": STRIKER}, top_n=500)
    player_id = int(result.table.loc[result.table["player"] == "Fenna Kalma", "player_id"].iloc[0])
    good = kalma_report(conn)
    grounded = json.dumps(good.sections)
    wrong = json.dumps(replaced(good, "strengths", "4.33 per 90", "4.38 per 90").sections)
    ordinal = json.dumps(replaced(good, "summary", "She ranks 1 of 23", "She ranks 1st of 23").sections)

    def run(replies):
        with (
            mock.patch.object(report_module, "call_llm", side_effect=replies) as call,
            mock.patch.object(report_module, "active_model", return_value=("gemini", "gemini-test")),
        ):
            produced = report_module.generate_report(conn, REQUEST_TEXT, result, player_id)
        return produced, call

    def status(grounding):
        return None if grounding is None else grounding.status

    produced, call = run([grounded])
    check(
        "grounded first draft is kept",
        (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
        == ("llm", 1, "verified", "verified"),
    )
    produced, call = run([ordinal])
    check(
        "warnings only: kept without regenerating",
        (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
        == ("llm", 1, "warnings", "warnings"),
    )
    produced, call = run([wrong, grounded])
    feedback = call.call_args_list[1].args[1]
    check(
        "failed, then grounded: regenerated once",
        (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
        == ("llm", 2, "failed", "verified")
        and produced.sections == good.sections
        and produced.notes[0].startswith("The first draft failed the fact check (1 problem(s))"),
        produced.notes[0],
    )
    check("the failed first draft is kept as first_sections",
          "4.38 per 90" in " ".join(produced.first_sections["strengths"])
          and "4.38 per 90" not in " ".join(produced.sections["strengths"]))
    check(
        "the regeneration request feeds back the problem and the draft",
        "failed the fact check" in feedback
        and 'The number "4.38" in strengths is not in the fact sheet.' in feedback
        and "4.38 per 90" in feedback
        and REQUEST_TEXT in feedback,
    )
    produced, call = run([wrong, wrong])
    check(
        "failed twice: offline template, first check kept",
        (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
        == ("offline", 2, "failed", "verified")
        and produced.provider is None
        and produced.notes[0].startswith(
            "Used the offline report template. Reason: The model's report failed the fact check twice"
        ),
        produced.notes[0],
    )
    produced, call = run([wrong, LLMError("The model did not respond within 30 seconds.")])
    check(
        "failed, then model unavailable: offline, first check kept",
        (produced.source, call.call_count, status(produced.first_grounding)) == ("offline", 2, "failed")
        and "did not respond" in produced.notes[0],
    )
    produced, call = run([wrong, "not json"])
    check(
        "failed, then unusable JSON: offline, first check kept",
        (produced.source, call.call_count, status(produced.first_grounding)) == ("offline", 2, "failed"),
        produced.notes[0],
    )
    produced, call = run(["not json", wrong, grounded])
    check(
        "bad JSON, failed draft, then grounded: 3 calls",
        (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
        == ("llm", 3, "failed", "verified"),
    )
    produced, call = run([LLMError("The model returned an empty reply.")])
    check(
        "model unavailable at once: offline, no first check",
        (produced.source, call.call_count, produced.first_grounding, status(produced.grounding))
        == ("offline", 1, None, "verified"),
    )


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        check_offline_reports(conn)
        check_evaluation_cases(conn)
        check_bad_reports(conn)
        check_regeneration(conn)
        check_reliability_caveat(conn)
    conn.close()
    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        sys.exit(1)
    print("All grounding checks passed.")


if __name__ == "__main__":
    main()

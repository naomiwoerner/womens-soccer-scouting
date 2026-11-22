"""Check src/grounding.py: no false alarms, and every rule catches its error.

1. Every offline report (one per player in the reference pool, under a
   requirement for her group) must come out "verified".
2. Simulated bad reports, each made by adding one statement to Fenna Kalma's
   offline report for a pressing number 9, must be caught by the right rule;
   2b. the stricter rules for the written text (direction, comparisons,
   names, numbers, and the model-only style rules), each with a case that
   must pass.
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
from src.report import (  # noqa: E402
    build_fact_sheet,
    build_limitations,
    offline_report,
    with_limitations,
)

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

# A model-style draft for Fenna Kalma that passes every rule (the same as in run_report_check.py).
CLEAN_DRAFT = {
    'verdict': 'Fenna Kalma gets into good scoring positions and shoots more than anyone in her group. The trade-off is her ball-carrying and her defending in duels, both clear gaps for a striker.',
    'player_type': 'Kalma is a penalty-box striker who finishes moves rather than building them. Her aerial duels won, among the very best in the group, give her side a target for longer balls.',
    'fit_for_profile': 'Non-penalty shots and non-penalty expected goals (npxG) are where she clearly meets the request. On pressures and ball recoveries she meets it only partly. Compared with Ramona Maier, Kalma is ahead on shooting volume but behind on pressures.',
    'systems': "She suits a side that plays into the box and keeps her close to goal, rather than one that needs its striker to drop deep. She played less than half of her club's league minutes, so her role was a smaller one.",
    'weaknesses': 'Progressive carries, successful dribbles and tackles + interceptions are clear weaknesses, but they matter little for a penalty-box striker. The dribbling and tackling numbers also vary a lot over one season, so that judgement is less certain.',
}

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'ok' if condition else 'FAIL'}] {label}{f': {detail}' if detail else ''}")
    if not condition:
        failures.append(label)


def check_offline_reports(conn: sqlite3.Connection) -> None:
    print("1. Offline reports (no false alarms)")
    statuses, numbers = Counter(), 0
    phrase_counts, phrase_total, other = Counter(), [0], []
    expected_only = ("is a rank number", "is a metric value", "is a weight percentage", "numbers; at most")
    for group, weights in REQUIREMENTS.items():
        result = fit.fit_scores(conn, {"position_group": group, "weights": weights}, top_n=500)
        for player_id, player in zip(result.table["player_id"], result.table["player"]):
            report = offline_report(build_fact_sheet(conn, result, int(player_id)))
            grounding = check_grounding(report)
            statuses[grounding.status] += 1
            numbers += grounding.numbers_checked
            # Each fact-sheet phrase on its own, one per point, as a model copying it would write it:
            # now caught by the rank and value bans, and by nothing else (attribution still agrees).
            sheet = report.fact_sheet
            phrases = [e["phrase"] for k in ("weighted_metrics", "strengths", "weaknesses") for e in sheet[k]]
            alone = replace(report, sections=with_limitations(
                {**report.sections, "systems": " ".join(f"{p[:1].upper()}{p[1:]}." for p in phrases)}, sheet))
            phrase_check = check_grounding(alone)
            phrase_counts[phrase_check.status] += 1
            phrase_total[0] += len(phrases)
            other += [m for m in phrase_check.problems + phrase_check.warnings
                      if not any(needle in m for needle in expected_only)]
            if grounding.status != "verified":
                print(f"    {player}: {grounding.problems + grounding.warnings}")
    check(
        f"every fact-sheet phrase copied into the text is caught by the rank and value bans only "
        f"({phrase_total[0]} phrases in {sum(phrase_counts.values())} sheets)",
        set(phrase_counts) == {"failed"} and not other, f"{dict(phrase_counts)}; other problems: {other[:3]}",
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
    print("4. Limitations built in code")
    good = kalma_report(conn)
    sheet = good.fact_sheet
    caveats = good.sections["caveats"]
    share = next(c for c in sheet["caveats"] if c.startswith("Most of the fit score ("))
    check("Kalma: the share caveat reads as specified", share == (
        "Most of the fit score (69%) rests on statistics that vary a lot over one season: "
        "non-penalty expected goals (npxG), non-penalty shots and ball recoveries."), share)
    check("the fact-sheet caveats (with the 69%) appear word for word", caveats[:len(sheet["caveats"])]
          == sheet["caveats"] and "69%" in share)
    cited = caveats[-1]
    check("one line names which of her cited strengths vary a lot over one season, then other cited ones",
          cited.startswith("Of her strengths cited here, ") and "vary a lot over one season" in cited
          and cited.endswith("Successful dribbles and tackles + interceptions, also cited, vary a lot over one season "
                             "too."), cited)
    check("cited strengths are top-third metrics only",
          all(e["standing"] in ("best in group", "top three", "top third")
              for e in sheet["metrics"] if e["name"] in cited.split(". ")[0] and e["reliability"] == "low"))
    check("the display name is 'tackles + interceptions', and both wordings are recognised",
          METRIC_NAMES["tackles_interceptions"] == "tackles + interceptions"
          and metrics_named("Tackles + interceptions: 0.66 per 90 minutes.") == {"tackles_interceptions"}
          and metrics_named("tackles won and interceptions") == {"tackles_interceptions"}
          and metrics_named("tackles and interceptions") == {"tackles_interceptions"}
          and metrics_named("successful dribbles, tackles + interceptions") == {"successful_dribbles",
                                                                               "tackles_interceptions"})
    written = {**good.sections, "caveats": ["Note that npxG has low reliability."] * 6}
    rebuilt = with_limitations(written, sheet)
    check("a model's own limitations are replaced by the code-built ones", rebuilt["caveats"] == caveats)
    body = {k: v for k, v in good.sections.items() if k != "caveats"}
    quiet = {k: "She fits." for k in body}
    check("nothing cited: only the fact-sheet caveats", build_limitations(quiet, sheet) == sheet["caveats"])
    alone = {**sheet, "caveats": []}
    check("nothing applies and nothing cited: Limitations is empty (no fixed sentence)",
          build_limitations(quiet, alone) == [])
    one = build_limitations({**quiet, "player_type": "Her ball recoveries are clearly above most of the group."},
                            alone)
    check("one cited strength: singular wording", one == [
        "Of her strengths cited here, ball recoveries varies a lot over one season, so read it as a rough "
        "indication."], str(one))
    check("no jargon or retired wording in the limitations", not any(
        word in " ".join(caveats).lower() for word in ("percentile", "sample size", "reliability", "less dependable",
                                                       "no limitations were flagged", "applies to every player")))

    result = fit.fit_scores(conn, {"position_group": "Striker", "weights": STRIKER}, top_n=500)
    player_id = int(result.table.loc[result.table["player"] == "Fenna Kalma", "player_id"].iloc[0])
    clean = {k: v for k, v in CLEAN_DRAFT.items()}
    expected = with_limitations(clean, sheet)["caveats"]
    for label, draft in (("model draft without Limitations", clean),
                         ("model draft with its own Limitations", {**clean, "caveats": ["Mine."] * 6})):
        with mock.patch.object(report_module, "call_llm", side_effect=[json.dumps(draft)]), \
                mock.patch.object(report_module, "active_model", return_value=("gemini", "gemini-test")):
            produced = report_module.generate_report(conn, REQUEST_TEXT, result, player_id)
        check(f"{label}: Limitations built in code before the fact check, no warning",
              produced.source == "llm" and produced.first_grounding.status == "verified"
              and produced.grounding.status == "verified" and produced.sections["caveats"] == expected,
              str(produced.grounding.problems if produced.grounding else ""))

def tied_report(conn: sqlite3.Connection):
    """Return an offline report for the first center back with a tied rank on some metric."""
    result = fit.fit_scores(conn, {"position_group": "Center Back", "weights": {"aerial_duels_won": 1}}, top_n=500)
    for player_id in result.table["player_id"]:
        report = offline_report(build_fact_sheet(conn, result, int(player_id)))
        if any(e["rank"].startswith("tied ") for e in report.fact_sheet["metrics"]):
            return report
    raise AssertionError("no tied rank among center backs")


def kalma_report(conn: sqlite3.Connection):
    result = fit.fit_scores(conn, {"position_group": "Striker", "weights": STRIKER}, top_n=500)
    player_id = int(result.table.loc[result.table["player"] == "Fenna Kalma", "player_id"].iloc[0])
    return offline_report(build_fact_sheet(conn, result, player_id))


def edited(report, **changes):
    """Return a copy of the report with some sections replaced."""
    sections = copy.deepcopy(report.sections)
    sections.update(changes)
    return replace(report, sections=sections)


def added(report, section: str, sentence: str):
    """Return a copy with a sentence added to a prose section (or a point to a list section)."""
    value = report.sections[section]
    value = [*value, sentence] if isinstance(value, list) else f"{value} {sentence}"
    changed = edited(report, **{section: value})
    # Limitations are rebuilt for the new text, as generate_report does.
    return edited(changed, caveats=with_limitations(changed.sections, report.fact_sheet)["caveats"])


def model_report(report, **changes):
    """Return Kalma's clean model-style draft (source "llm"), with some sections replaced."""
    sections = with_limitations({**CLEAN_DRAFT, **changes}, report.fact_sheet)
    return replace(report, sections=sections, source="llm", provider="gemini", model="gemini-test")


def expect(label: str, report, status: str, needle: str, in_warnings: bool = False) -> None:
    """Check the grounding status and that some problem (or warning) contains needle."""
    grounding = check_grounding(report)
    messages = grounding.warnings if in_warnings else grounding.problems
    hit = [m for m in messages if needle in m]
    check(label, grounding.status == status and bool(hit), f"{grounding.status}: {hit[0] if hit else messages}")


def expect_style(label: str, report, needle: str) -> None:
    """Check a style rule: listed in style_problems, never a fact failure (the status stays verified)."""
    grounding = check_grounding(report)
    hit = [m for m in grounding.style_problems if needle in m]
    check(label, grounding.status == "verified" and bool(hit) and not any(needle in m for m in grounding.problems),
          f"{grounding.status}: {hit[0] if hit else grounding.style_problems + grounding.problems}")


def expect_verified(label: str, report) -> None:
    grounding = check_grounding(report)
    check(label, grounding.status == "verified", str(grounding.problems + grounding.warnings))


def check_bad_reports(conn: sqlite3.Connection) -> None:
    print("2. Simulated bad reports, one per rule (each adds one statement to Kalma's offline report)")
    good = kalma_report(conn)
    check("Kalma's offline report is verified", check_grounding(good).status == "verified")
    role = "player_type"

    expect("1 numbers: a wrong value", added(good, role, "She takes 4.38 non-penalty shots per 90 minutes."),
           "failed", '"4.38"')
    expect("2 attribution: another metric's value",
           added(good, role, "She takes 3.28 non-penalty shots per 90 minutes."), "failed", "belongs to another metric")
    expect("2 attribution: one metric's weight on another",
           added(good, "fit_for_profile", "Pressures carry 25% of the score."), "failed", "gives 25% for pressures")
    expect("2 attribution: another metric's rank phrase", added(good, role, "Her pressures are #1 of 23 strikers."),
           "failed", "rank phrase that belongs to another metric")
    expect("3 rank phrases: an invented phrase", added(good, role, "Her non-penalty shots are #6 of 23 strikers."),
           "failed", "does not match any rank phrase")
    expect("2+3: a real rank phrase on the wrong metric",
           added(good, role, "Her non-penalty shots are #2 of 23 strikers."), "failed",
           "rank phrase that belongs to another metric")
    expect("3 rank phrases: the group dropped", added(good, role, "Her non-penalty shots are #1 of 23."),
           "failed", "does not match any rank phrase")
    expect("3 rank phrases: an old-style phrase is not in the fact sheet",
           added(good, role, "Her non-penalty shots are better than 20 of 22 other strikers."), "failed",
           "does not match any rank phrase")
    tied_case = tied_report(conn)
    tied = next(e for e in tied_case.fact_sheet["metrics"] if e["rank"].startswith("tied "))
    tied_sentence = f"Her {tied['name']} rank is {tied['rank']}."
    tied_check = check_grounding(added(tied_case, role, tied_sentence))
    check(f"a real tied rank ({tied['rank']}) matches the fact sheet; only the rank ban fails it",
          tied_check.status == "failed" and not any("does not match" in m for m in tied_check.problems)
          and any("rank number" in m for m in tied_check.problems), str(tied_check.problems))
    expect("3 rank phrases: 'tied' dropped",
           added(tied_case, role, tied_sentence.replace(tied["rank"], tied["rank"][len("tied "):])),
           "failed", "rank phrase")
    shortlist_rank = good.fact_sheet["shortlist"]["rank_text"]
    real = check_grounding(added(good, "verdict", f"She ranks {shortlist_rank}."))
    check(f"the real shortlist rank ({shortlist_rank}) matches, but the text may no longer state it",
          real.status == "failed" and not any("does not match" in m for m in real.problems)
          and any("rank number" in m for m in real.problems), str(real.problems))
    expect("an invented shortlist rank fails", added(good, "verdict", "She ranks #2 of 23 on the shortlist."),
           "failed", "does not match any rank phrase")
    caveats = good.sections["caveats"]
    expect("4 caveats: one left out", edited(good, caveats=caveats[1:]), "failed",
           "The Limitations section is missing the limitation")
    expect("5 weighted metrics: one left out of fit_for_profile",
           edited(good, fit_for_profile="Her pressures, npxG and non-penalty shots fit the request."), "failed",
           "does not name the weighted metric ball recoveries")
    expect("6 warnings: a quoted percentile", added(good, role, "Her shooting is in the 95th percentile."),
           "failed", "quotes a percentile", in_warnings=True)
    expect("6 warnings: an ordinal (the number itself is in the fact sheet)",
           added(good, "verdict", "She ranks 1st of 23 strikers."), "warnings", 'ordinal "1st"', in_warnings=True)
    expect("7 warnings: an invented age", added(good, role, "At her age she can still improve."), "warnings",
           '"age"', in_warnings=True)
    expect("7 warnings + 1 numbers: an invented age with a number", added(good, "verdict", "She is 25 years old."),
           "failed", '"25"')
    expect("8 warnings: a low-reliability metric not named in the caveats",
           edited(good, caveats=list(good.fact_sheet["caveats"])), "warnings",
           "tackles + interceptions has low reliability and is mentioned, but the Limitations section does not name it",
           in_warnings=True)
    expect("messages call the caveats section 'Limitations'",
           edited(good, caveats=list(good.sections["caveats"]) + ["This rests on 33 matches."]), "failed",
           'The number "33" in Limitations is not in the fact sheet.')

    def with_level(report, metric: str, level: str, standing: str | None = None):
        """Return a copy whose fact sheet gives a metric another level (and standing)."""
        sheet = copy.deepcopy(report.fact_sheet)
        for key in ("strengths", "weaknesses", "metrics"):
            for entry in sheet[key]:
                if entry["metric"] == metric:
                    entry["level"] = level
                    if standing:
                        entry["standing"] = standing
        return replace(report, fact_sheet=sheet)

    middle = "around the middle of the group"
    expect("levels: 'below the group' for a mid-table metric",
           with_level(added(good, role, "Successful dribbles are below the group."), "successful_dribbles", middle),
           "failed", "says successful dribbles is below the group, but it is around the middle of the group")
    expect("levels: 'a weakness' for a mid-table metric (now also a direction failure)",
           with_level(added(good, role, "Successful dribbles are a clear weakness."), "successful_dribbles", middle,
                      "middle third"), "failed", "calls successful dribbles a weakness", in_warnings=True)
    expect("levels: 'a strength' for a mid-table metric (now also a direction failure)",
           with_level(added(good, role, "Aerial duels won are a real strength."), "aerial_duels_won", middle,
                      "middle third"), "failed", "calls aerial duels won a strength", in_warnings=True)
    expect_verified("levels: a mid-table metric described by its own level verifies",
                    with_level(edited(good, player_type="Aerial duels won sit around the middle of the group."),
                               "aerial_duels_won", middle, "middle third"))
    expect("internals: mentioning the fact sheet", added(good, "verdict", "The fact sheet lists no injuries."),
           "warnings", 'mentions "fact sheet"', in_warnings=True)

    print("   Fit verdicts against match fields")
    cases = json.loads((PROJECT_ROOT / "evaluation" / "report_cases.json").read_text(encoding="utf-8"))
    r02 = [c for c in cases if c["id"] == "R02"][0]
    result = fit.fit_scores(conn, {k: r02[k] for k in ("position_group", "weights", "min_minutes")}, top_n=3)
    schuller = offline_report(build_fact_sheet(conn, result, int(result.table.iloc[1]["player_id"])))
    weighted = {e["metric"]: e["match"] for e in schuller.fact_sheet["weighted_metrics"]}
    check("Schüller: aerial duels is a 'no match', npxG a 'clear match'",
          weighted == {"aerial_duels_won": "no match", "npxg": "clear match"}, str(weighted))
    expect("Schüller: 'only partly' for a 'no match' metric (the model's wording in an earlier example)",
           edited(schuller, fit_for_profile="She clearly meets the request on non-penalty expected goals (npxG), "
                                            "but she meets the aerial duels requirement only partly."),
           "failed", 'describes aerial duels won as only partly met, but its match is "no match"')
    expect_verified("Schüller: the verdict sentence verifies", edited(schuller, fit_for_profile=schuller.fact_sheet["verdict"]))
    expect("'clearly meets' for a 'no match' metric",
           edited(schuller, fit_for_profile="She clearly meets the request on aerial duels won and on non-penalty "
                                            "expected goals (npxG)."), "failed", "describes aerial duels won as clearly met")
    expect("'not met' for a 'clear match' metric",
           edited(schuller, fit_for_profile="She does not meet the request on non-penalty expected goals (npxG) "
                                            "or aerial duels won."), "failed",
           "describes non-penalty expected goals (npxG) as not met")
    check("Kalma: the verdict with a partial match verifies (clear, partly)", check_grounding(good).status == "verified"
          and good.fact_sheet["verdict"] in str(good.sections["fit_for_profile"]), good.fact_sheet["verdict"])
    expect("'clearly meets' for a 'partial match' metric",
           added(good, "fit_for_profile", "She clearly meets the request on pressures."), "failed",
           "describes pressures as clearly met")
    check("phrases have no double brackets", all("(" + e["weight"] not in e["phrase"] and
                                                  f", {e['weight']} of the score: " in e["phrase"]
                                                  for e in schuller.fact_sheet["weighted_metrics"]))

    print("   Sources the check allows")
    request = "A pressing striker for a 343 system"
    with_request = replace(added(good, "verdict", "She suits the request for a 343 system."), request=request)
    check("a number from the scout's request is allowed", check_grounding(with_request).status == "verified")
    check("the same number without the request is not",
          check_grounding(replace(with_request, request=None)).status == "failed")
    expect_verified("the season named in the system prompt is allowed",
                    added(good, "verdict", "This covers the 2023/24 season."))
    percentile_number = good.fact_sheet["weighted_metrics"][0]["percentile"]
    check(f"a percentile field ({percentile_number}) is not a source",
          check_grounding(added(good, "verdict", f"Pressing sits at {percentile_number}.")).status == "failed")


def check_new_rules(conn: sqlite3.Connection) -> None:
    print("2b. Stricter rules for the written text")
    good = kalma_report(conn)
    role = "player_type"
    clean = model_report(good)
    expect_verified("Kalma's clean model-style draft verifies", clean)

    print("   Overstatement, reliability, tone and openings (this batch)")
    expect("'excels' needs the top three (ball recoveries is top third)",
           added(good, role, "She excels at ball recoveries."), "failed", 'near the top wording ("excels")')
    expect_verified("'excels' on a top-three metric", added(good, role, "She excels in aerial duels won."))
    expect("'dominant' needs the top three", added(good, role, "Her ball recoveries are dominant."), "failed",
           'near the top wording ("dominant")')
    expect("'remarkably' needs the top three", added(good, role, "Her pass completion is remarkably high."), "failed", 'near the top wording ("remarkably")')
    expect_verified("'least dominant' is middling wording",
                    added(good, role, "Pressures are her least dominant requested area."))
    for word in ("reliability", "low-reliability", "stability", "top third", "best in group", "bottom three"):
        expect_style(f"style: '{word}' is banned in the model's text",
                     model_report(good, systems=CLEAN_DRAFT["systems"] + f" One note on {word} here."),
                     f'"{word.replace("low-", "")}"')
    expect_style("style: 'availability' is banned", model_report(good, systems=CLEAN_DRAFT["systems"] + " Her "
                 "availability was limited."), '"availability"')
    expect_style("style: a question", model_report(good, systems="Does she suit a high press for her side?"),
                 "asks a question")
    expect_style("style: a to-do point", model_report(good, systems="Verify on video how she defends set pieces."),
                 'write an assessment, not a to-do')
    expect_style("style: two hedges in one section",
                 model_report(good, systems="She probably suits a side that crosses early. A compact block might suit "
                                            "her too."), "hedges 2 times")
    expect("an unmeasured quality stated as a fact",
           model_report(good, systems="Her pace makes her a threat behind a high line for her side."), "failed",
           'states "pace" as a fact')
    expect_verified("an unmeasured quality as a hedged inference",
                    model_report(good, systems="Her runs into the box most likely rely on timing and pace, and "
                                               "she suits a side that crosses early."))
    expect_style("style: the verdict's second sentence starts with 'However'",
                 model_report(good, verdict=CLEAN_DRAFT["verdict"].replace("The trade-off is",
                                                                           "However, the trade-off is")),
                 'starts with "However"')
    expect_style("style: Player type opens with an -ing phrase",
                 model_report(good, player_type="Operating as a penalty-box striker, she finishes moves rather than "
                                                "building them."), "opens with an -ing phrase")
    expect_style("style: a formation number", model_report(good, systems="She suits a 4-3-3 with wide forwards."),
                 '"4-3-3" is a formation number')
    expect("fact: 'durability' stated as a fact (an unmeasured quality, any report)",
           added(good, "systems", "Her durability is a real asset."), "failed", 'states "durability" as a fact')
    expect("fact: an unmeasured quality fails the template too",
           added(good, "systems", "Her pace makes her a threat behind a high line."), "failed", 'states "pace" as a fact')
    expect_verified("bug fix: 'though' starts a new verdict clause (no partial match pulled onto npxG)",
                    added(good, "fit_for_profile", "Her non-penalty expected goals (npxG) stand out, though "
                                                   "pressures are a partial match."))
    expect("the fix keeps the verdict check: 'though' clause still checked on its own",
           added(good, "fit_for_profile", "Her pressures stand out, though non-penalty shots are only a partial match."),
           "failed", "describes non-penalty shots as only partly met")

    print("   Weaknesses (code decides what counts)")
    expect_style("style: the Weaknesses section should name every clear weakness",
                 model_report(good, weaknesses="Progressive carries and successful dribbles are clear weaknesses, "
                                               "but they matter little for a penalty-box striker."),
                 "does not name tackles + interceptions, a clear weakness")
    for word in ("a weakness", "a weak spot", "a problem", "a concern", "a flaw", "a liability", "a shortcoming",
                 "a drawback", "an issue"):
        expect(f"'{word}' on a top-third metric fails", added(good, "weaknesses", f"Ball recoveries are {word}."),
               "failed", "negative wording")
    expect("'a weakness' on a middle-third metric fails", added(good, "weaknesses", "Pressures are a weakness."),
           "failed", "negative wording")
    expect_verified("'a weakness' on a bottom-third metric is fine",
                    added(good, "weaknesses", "Progressive passes are a weakness too."))

    print("   False alarms fixed after the J samples (each stays a real check)")
    expect_verified("'carries' as a verb is not progressive carries; 'no' negates",
                    added(good, "weaknesses", "Her profile carries no genuine flaws for this role."))
    expect("'her carries' still means progressive carries", added(good, role, "Her carries are strong."), "failed",
           "describes progressive carries with positive wording")
    expect_verified("'among the best in the group' needs the top three, not best in group",
                    added(good, role, "Her non-penalty expected goals (npxG) rank among the best in the group."))
    expect_verified("next to a compared player, 'leads' is a comparison",
                    added(good, "fit_for_profile", "Ramona Maier records higher pressures, though Kalma leads on "
                                                   "non-penalty expected goals (npxG)."))
    expect("... and a wrong 'leads' comparison still fails",
           added(good, "fit_for_profile", "Ramona Maier trails, while Kalma leads on pressures."), "failed",
           "on pressures, but on pressures Ramona Maier is higher")
    expect_verified("'matter little' is not a claim about a metric",
                    added(good, "weaknesses", "These gaps matter little for her chance creation."))
    expect_verified("'falls short of the highest tier' is not negative wording",
                    added(good, role, "Ball recoveries fall short of the highest tier."))
    expect("'falls short' on its own still is", added(good, role, "Ball recoveries fall short."), "failed",
           'negative wording ("fall short")')

    # Passes the direction check; the existing strength-word warning (unchanged) still flags "stand out".
    expect("'stands out as a clear weakness' passes the direction check (existing strength-word warning only)",
           added(good, "weaknesses", "Successful dribbles stand out as a clear weakness."), "warnings",
           "calls successful dribbles a strength", in_warnings=True)
    expect("... and it still fails on a top-third metric",
           added(good, "weaknesses", "Ball recoveries stand out as her main weakness."), "failed", "negative wording")
    expect("'stands out as a clear deficiency' passes the direction check (existing strength-word warning only)",
           added(good, "weaknesses", "Her shortfall in successful dribbles stands out as a clear deficiency."),
           "warnings", "calls successful dribbles a strength", in_warnings=True)
    expect_verified("an intensifier before a negative word is negative ('exceptionally scarce')",
                    added(good, "weaknesses", "Her tackles + interceptions are exceptionally scarce."))
    expect("... and still fails on a top-third metric",
           added(good, "weaknesses", "Her ball recoveries are exceptionally scarce."), "failed", "near the bottom wording")
    expect_verified("an item with its own verb does not take the next item's word",
                    added(good, role, "Non-penalty expected goals (npxG) reach the upper tier, and non-penalty shots "
                                      "lead the group."))
    expect("... but a bare list item still shares it",
           added(good, role, "Non-penalty expected goals (npxG) and non-penalty shots lead the group."), "failed",
           "describes non-penalty expected goals (npxG) with a superlative wording")
    expect_verified("'despite' starts a new clause",
                    added(good, role, "Her progressive passes stay low despite heavy involvement in completed passes."))

    expect_verified("'rather than' starts a new clause, and what follows it is not claimed",
                    added(good, "weaknesses", "For a striker relying on aerial strength rather than high-block "
                                              "harrying, this low defensive engagement volume matters little."))
    expect_verified("'rather than elite' denies, not claims",
                    added(good, role, "Her pressing is ordinary rather than elite for a pressing scheme."))
    expect_verified("an 'and' item without its own metric does not pass its word back",
                    added(good, role, "There is a trade-off between her non-penalty shots and her modest defending."))
    expect("... but a relative clause still does", added(good, role, "Ball recoveries, where she is modest, matter."),
           "failed", 'negative wording ("modest")')
    expect("her first name is her ('Fenna outperforms Ramona Maier on pressures' fails)",
           added(good, "fit_for_profile", "Ramona Maier trails, though Fenna outperforms her on pressures."), "failed",
           "on pressures, but on pressures Ramona Maier is higher")
    expect_verified("a claim about teams is not about her",
                    added(good, "systems", "Teams wanting heavy progressive passes should look elsewhere."))

    expect_verified("'rare' before a noun is praise, not a claim ('rare creativity')",
                    added(good, role, "Her non-penalty expected goals (npxG) confirm rare finishing instincts."))
    expect("... but 'rare' as a predicate is still negative",
           added(good, role, "Her ball recoveries are rare."), "failed", 'negative wording ("rare")')
    expect_verified("'systems requiring heavy pressing' is about the system, not her",
                    added(good, "systems", "Systems requiring heavy pressures may not suit her."))
    expect_verified("bug fix: ', and' starts a new verdict clause",
                    added(good, "fit_for_profile", "Non-penalty shots lead her group, and pressures meet expectations "
                                                   "only partly."))
    expect("... and each ', and' clause is still checked",
           added(good, "fit_for_profile", "Pressures lead her group, and non-penalty shots meet expectations only "
                                          "partly."), "failed", "describes non-penalty shots as only partly met")

    expect_verified("'carrying' as a verb is not progressive carries",
                    added(good, role, "Her pressures sit around the middle while carrying moderate weight."))
    expect_verified("'among the absolute best' and 'among the leading' need the top three, not best in group",
                    added(good, role, "Aerial duels won stands among the absolute best in her position group, and "
                                      "her non-penalty expected goals (npxG) are among the leading figures."))
    expect_verified("an item with its own adjective keeps its own claim ('elite A and dynamic B')",
                    added(good, role, "Her value is elite non-penalty shots and dynamic aerial duels won."))
    expect("... a bare item still shares it ('elite A and B')",
           added(good, role, "Her value is elite non-penalty shots and ball recoveries."), "failed",
           'describes ball recoveries with near the top wording ("elite")')

    print("   Reading the game (needs top-third ball recoveries or tackles + interceptions)")
    cb_weights = {"passes_completed": 0.2, "pass_completion_pct": 0.15, "ball_recoveries": 0.2,
                  "aerial_duels_won": 0.25, "tackles_interceptions": 0.2}
    cb_result = fit.fit_scores(conn, {"position_group": "Center Back", "weights": cb_weights, "min_minutes": 600},
                               top_n=10)
    hegering = offline_report(build_fact_sheet(conn, cb_result, int(cb_result.table["player_id"].iloc[0])))
    expect_verified("Hegering: 'She reads the game well.' passes", added(hegering, "player_type", "She reads the game well."))
    from src.grounding import UNMEASURED
    check("'reads the game' and 'anticipation' are no longer unmeasured qualities; pace and vision still are",
          not UNMEASURED.search("She reads the game; her anticipation is good.")
          and UNMEASURED.search("her pace") and UNMEASURED.search("her vision"))
    st_result = fit.fit_scores(conn, {"position_group": "Striker", "weights": {"pressures": 5, "npxg": 4},
                                      "min_minutes": 600}, top_n=500)
    karczewska_id = int(st_result.table.loc[st_result.table["player"] == "Nikola Karczewska", "player_id"].iloc[0])
    karczewska = offline_report(build_fact_sheet(conn, st_result, karczewska_id))
    standing = {e["metric"]: e["standing"] for e in karczewska.fact_sheet["metrics"]}
    check("Karczewska is in the bottom third on ball recoveries and tackles + interceptions",
          standing["ball_recoveries"] in ("bottom third", "bottom three")
          and standing["tackles_interceptions"] in ("bottom third", "bottom three"), str(standing))
    expect("Karczewska: 'She reads the game well.' fails", added(karczewska, "player_type", "She reads the game well."),
           "failed", "says she reads the game")
    expect("Karczewska: 'her anticipation' fails the same way",
           added(karczewska, "player_type", "Her anticipation wins her side the ball."), "failed", "says she reads the game")
    expect_verified("Karczewska: a negated claim makes none", added(karczewska, "player_type", "She does not read the game "
                                                                     "as a defender would, and does not need to."))

    # A player with no metric in her bottom third (Janina Minge, CB, the J4 sample).
    cb = {"passes_completed": 0.2, "pass_completion_pct": 0.15, "ball_recoveries": 0.2, "aerial_duels_won": 0.25,
          "tackles_interceptions": 0.2}
    result = fit.fit_scores(conn, {"position_group": "Center Back", "weights": cb, "min_minutes": 600}, top_n=10)
    minge_id = int(result.table.loc[result.table["player"] == "Janina Minge", "player_id"].iloc[0])
    minge = offline_report(build_fact_sheet(conn, result, minge_id))
    check("Minge has no metric in her bottom third", not any(e["weakness"] for e in minge.fact_sheet["metrics"]))
    text = minge.sections["weaknesses"]
    from src.grounding import _direction_matches, _metric_mentions
    attached = [w for w in _direction_matches(text, []) if w[2] in ("negative", "near_bottom", "neg_superlative")]
    check("no-weakness player: the offline Weaknesses section says so and attaches no weakness word to a metric",
          text.startswith("The data shows no real weakness.") and check_grounding(minge).status == "verified"
          and not (attached and _metric_mentions(text, paraphrases=True)), text)
    for sentence in ("Her pass completion is a weakness.", "Pressures are a concern for her.",
                     "Her lowest area, progressive carries, is a problem."):
        expect(f"no-weakness player: \"{sentence}\" fails", added(minge, "weaknesses", sentence), "failed",
               "negative wording")
    print("   Direction (top third positive, bottom third negative, middle third middling, best for superlatives)")
    expect("positive wording on a middle-third metric", added(good, role, "Her pressures are high."), "failed",
           'describes pressures with positive wording ("high")')
    expect("negative wording on a top-third metric", added(good, role, "Her ball recoveries are low."), "failed",
           'describes ball recoveries with negative wording ("low")')
    expect("middling wording on a top-three metric", added(good, role, "Her aerial duels won are only average."),
           "failed", "middling wording")
    expect("a superlative on a top-three metric", added(good, role, "No one wins more aerial duels than Kalma."),
           "failed", "superlative wording")
    expect("'among the very best' on a top-third metric",
           added(good, role, "Her ball recoveries are among the very best in the group."), "failed",
           "near the top wording")
    expect("a paraphrase is checked too ('her tackling' for tackles + interceptions)",
           added(good, role, "Her tackling is strong."), "failed",
           'describes tackles + interceptions with positive wording ("strong")')
    expect("a shared list: one metric of two does not fit",
           added(good, role, "She is among the very best in the group on non-penalty shots and pressures."),
           "failed", "describes pressures with near the top wording")
    expect_verified("a superlative on a best-in-group metric", added(good, role, "She leads the group in non-penalty shots."))
    expect_verified("negated wording makes no claim", added(good, role, "Her pressures are not high."))
    expect_verified("negative wording on a bottom-three metric", added(good, role, "She rarely completes successful dribbles."))
    expect_verified("'high press' and 'low reliability' are not standings",
                    added(good, role, "Her pressures fit a high press, though ball recoveries have low reliability."))
    expect_verified("a claim about the club is not a claim about her",
                    added(good, role, "Wolfsburg's game is heavy on progressive passes."))

    print("   Comparisons with the players next to her")
    expect_verified("a correct comparison", added(good, "fit_for_profile",
                    "Compared with Ramona Maier, Kalma is ahead on non-penalty shots but behind on pressures."))
    expect("a wrong comparison", added(good, "fit_for_profile", "Kalma is ahead of Ramona Maier on pressures."),
           "failed", "on pressures, but on pressures Ramona Maier is higher")
    expect("a wrong comparison with the other player as subject",
           added(good, "fit_for_profile", "Ramona Maier is ahead of Kalma on non-penalty shots."), "failed",
           "Ramona Maier is lower")
    expect("the compared player's standing is hers, not Kalma's",
           added(good, "fit_for_profile", "Ramona Maier is near the bottom on pressures."), "failed",
           "but Ramona Maier is top three on pressures")
    expect("a compared player called a teammate at another club",
           added(good, "fit_for_profile", "Her teammate Ramona Maier presses more."), "failed", "calls Ramona Maier a teammate")

    print("   Names")
    expect("a player not in the fact sheet", added(good, role, "Unlike Lena Oberdorf, she rarely tackles."), "failed",
           '"Lena" is not a player or club')
    expect("a club not in the fact sheet", added(good, role, "She would suit Leverkusen's possession game."), "failed",
           '"Leverkusen" is not a player or club')
    expect("a raw StatsBomb club name", added(good, role, "She played for VfL Wolfsburg WFC."), "failed",
           '"WFC" is not a player or club')
    expect_verified("short names of players and clubs in the fact sheet are fine",
                    added(good, role, "At Wolfsburg, Kalma and Maier play different roles."))

    print("   Numbers")
    expect("a metric value in the text", added(good, role, "She takes 4.33 non-penalty shots per 90 minutes."),
           "failed", "is a metric value")
    expect("a rank number", added(good, role, "She is #4 for pass completion."), "failed", "is a rank number")
    expect("a percentile, even without a number", added(good, role, "Her shooting sits in a high percentile."),
           "failed", "mentions percentiles")
    expect("a weight percentage", added(good, "fit_for_profile", "Pressures make up 31% of the score."), "failed",
           "is a weight percentage")
    expect("more than three numbers",
           added(good, "verdict", "Across 687 minutes and 20 matches she was compared with 23 strikers with 600 minutes."),
           "failed", "use 4 numbers")
    expect_verified("three numbers are fine", added(good, "verdict", "She played 687 minutes in 20 matches among 23 strikers."))
    expect_verified("a club name with digits is not a number",
                    replace(added(good, role, "Compared with a side like 1. FC Köln, Kalma shoots often."),
                            request="Bayer 04 Leverkusen and 1. FC Köln"))

    print("   Style (the model's text only)")
    expect_style("style: a metric named three times",
                 model_report(good, player_type=CLEAN_DRAFT["player_type"] + " Pressures are not her game."),
                 "pressures is named 3 times")
    expect_style("style: two colons in one sentence",
                 model_report(good, systems="Pressing: how often she joins in: the first minutes show it."),
                 "more than one colon")
    expect_style("style: two sentences with the same opening words",
                 model_report(good, player_type=CLEAN_DRAFT["player_type"].replace("Kalma is a", "Fenna Kalma is a")),
                 'start with "fenna kalma"')
    expect_style("style: a banned phrase",
                 model_report(good, player_type=CLEAN_DRAFT["player_type"] + " Her numbers suggest a target."),
                 '"her numbers suggest"')
    expect_style("style: an old level phrase is banned",
                 model_report(good, player_type=CLEAN_DRAFT["player_type"] + " Her passing is above the group."),
                 '"above the group"')
    offline_style = replace(model_report(good, player_type=CLEAN_DRAFT["player_type"] + " Pressures are not her game."),
                            source="offline")
    expect_verified("style rules do not apply to the offline template", offline_style)
    check("... and the template has no style problems at all", check_grounding(offline_style).style_problems == [])

    from src.grounding import BANNED_PHRASES, DIRECTION_WORDS, OUTSIDE_TERMS
    check("the word lists are built in code", all(DIRECTION_WORDS[k] for k in DIRECTION_WORDS) and BANNED_PHRASES
          and len(OUTSIDE_TERMS) == 27)  # unchanged: no term removed
    football = ["set pieces", "pressing", "positional", "transition", "build-up", "high line", "target forward",
                "rest defence", "half-spaces", "overlap"]
    flagged = [w for w in football if check_grounding(added(good, role, f"Check her {w}.")).warnings]
    check("football words do not trigger the outside-knowledge warning", not flagged, str(flagged))


def check_regeneration(conn: sqlite3.Connection) -> None:
    print("3. Fact check inside generate_report (simulated replies)")
    result = fit.fit_scores(conn, {"position_group": "Striker", "weights": STRIKER}, top_n=500)
    player_id = int(result.table.loc[result.table["player"] == "Fenna Kalma", "player_id"].iloc[0])
    good = kalma_report(conn)
    expected_sections = with_limitations(CLEAN_DRAFT, good.fact_sheet)
    grounded = json.dumps(CLEAN_DRAFT)
    wrong_draft = {**CLEAN_DRAFT, "player_type": CLEAN_DRAFT["player_type"] + " She takes 4.38 shots per 90 minutes."}
    wrong = json.dumps(wrong_draft)
    ordinal = json.dumps({**CLEAN_DRAFT, "verdict": CLEAN_DRAFT["verdict"] + " She ranks 1st of 23 strikers."})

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
    check("grounded first draft is kept",
          (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
          == ("llm", 1, "verified", "verified"), str(produced.grounding.problems))
    produced, call = run([ordinal])
    check("warnings only: kept without regenerating",
          (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
          == ("llm", 1, "warnings", "warnings"), str(produced.grounding.problems))
    produced, call = run([wrong, grounded])
    feedback = call.call_args_list[1].args[1]
    check("failed, then grounded: regenerated once",
          (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
          == ("llm", 2, "failed", "verified")
          and produced.sections == expected_sections
          and produced.notes[0].startswith("The first draft failed the fact check ("), produced.notes[0])
    check("the failed first draft is kept as first_sections",
          "4.38" in produced.first_sections["player_type"] and "4.38" not in produced.sections["player_type"])
    check("the regeneration request feeds back the problem and the draft",
          "failed the fact check" in feedback
          and 'The number "4.38" in player_type is not in the fact sheet.' in feedback
          and "4.38 shots" in feedback and REQUEST_TEXT in feedback)
    produced, call = run([wrong, wrong])
    check("failed twice: offline template, first check kept",
          (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
          == ("offline", 2, "failed", "verified")
          and produced.provider is None
          and produced.notes[0].startswith(
              "Used the offline report template. Reason: The model's report failed the fact check twice"),
          produced.notes[0])
    produced, call = run([wrong, LLMError("The model did not respond within 30 seconds.")])
    check("failed, then model unavailable: offline, first check kept",
          (produced.source, call.call_count, status(produced.first_grounding)) == ("offline", 2, "failed")
          and "did not respond" in produced.notes[0])
    produced, call = run([wrong, "not json"])
    check("failed, then unusable JSON: offline, first check kept",
          (produced.source, call.call_count, status(produced.first_grounding)) == ("offline", 2, "failed"),
          produced.notes[0])
    produced, call = run(["not json", wrong, grounded])
    check("bad JSON, failed draft, then grounded: 3 calls",
          (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
          == ("llm", 3, "failed", "verified"))
    print("   Style problems (soft): one rewrite, then shown; never the template for style alone")
    styled = json.dumps({**CLEAN_DRAFT, "player_type": CLEAN_DRAFT["player_type"] + " Her numbers suggest a target."})
    styled_again = json.dumps({**CLEAN_DRAFT, "systems": CLEAN_DRAFT["systems"] + " Does she suit a high press?"})
    produced, call = run([styled, grounded])
    feedback = call.call_args_list[1].args[1]
    check("style-only draft -> rewrite -> the clean rewrite is shown",
          (produced.source, call.call_count, status(produced.first_grounding), status(produced.grounding))
          == ("llm", 2, "verified", "verified")
          and bool(produced.first_grounding.style_problems) and not produced.grounding.style_problems
          and produced.notes[0].startswith(report_module.STYLE_REWRITE_PREFIX)
          and "Its facts check out, but it broke the style rules" in feedback and "her numbers suggest" in feedback,
          produced.notes[0])
    produced, call = run([styled, styled_again])
    check("style problems twice -> the rewrite is shown with its style problems recorded (no template)",
          (produced.source, call.call_count, status(produced.grounding)) == ("llm", 2, "verified")
          and any("asks a question" in m for m in produced.grounding.style_problems)
          and "style problem(s) remain" in produced.notes[0], produced.notes[0])
    produced, call = run([styled, wrong])
    check("style problems, then a rewrite with a fact problem -> the factually sound first draft is shown",
          (produced.source, call.call_count, status(produced.grounding)) == ("llm", 2, "verified")
          and produced.sections["player_type"].endswith("Her numbers suggest a target.")
          and "it is shown as written" in produced.notes[0], produced.notes[0])
    produced, call = run([styled, "not json"])
    check("style problems, then an unusable reply -> the first draft is shown",
          (produced.source, call.call_count) == ("llm", 2) and "it is shown as written" in produced.notes[0])
    produced, call = run([wrong, wrong])
    check("a fact problem twice -> template (unchanged)",
          (produced.source, call.call_count, status(produced.grounding)) == ("offline", 2, "verified"))
    produced, call = run([wrong, styled])
    check("a fact problem, then a rewrite with only style problems -> the rewrite is shown",
          (produced.source, call.call_count, status(produced.grounding)) == ("llm", 2, "verified")
          and bool(produced.grounding.style_problems)
          and produced.notes[0].startswith(report_module.FACT_REWRITE_PREFIX), produced.notes[0])

    produced, call = run([LLMError("The model returned an empty reply.")])
    check("model unavailable at once: offline, no first check",
          (produced.source, call.call_count, produced.first_grounding, status(produced.grounding))
          == ("offline", 1, None, "verified"))


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        check_offline_reports(conn)
        check_evaluation_cases(conn)
        check_bad_reports(conn)
        check_new_rules(conn)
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

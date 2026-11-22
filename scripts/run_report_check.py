"""Check the report's display helpers and fact sheets against the database.

1. rank_phrase / players_ranked_below: for every player and every allowed
   metric, the count derived from PERCENT_RANK must equal the number of
   players in her group with a strictly lower raw value, counted here in
   Python from player_season_p90.
2. fit_label at and around each cutoff.
3. build_fact_sheet for every player in the reference pool, under a
   requirement for her group: formatted numbers, shortlist rank, strengths,
   weaknesses and caveats, standings, key numbers, flagged patterns, the two
   compared players, team context and display club names, each recomputed
   independently; and the model's view of the sheet (no phrases, ranks,
   percentiles, verdict or weight percentages).
4. offline_report for every fact sheet: the five sections well formed, every
   caveat quoted, no values, ranks or percentiles in the written text.
5. generate_report with simulated model replies: valid, fenced, one retry
   with the problem fed back, offline fallback, and the request description
   built from the weights when no text is given; the system prompt.

Run from the project root with: python scripts/run_report_check.py
"""

import json
import re
import sqlite3
import sys
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src import fit  # noqa: E402
from src.eda import metric_reliability  # noqa: E402
from src import report  # noqa: E402
from src.llm import LLMError  # noqa: E402
from src.report import build_fact_sheet, offline_report  # noqa: E402

DB_PATH = PROJECT_ROOT / "data" / "scouting.db"
REQUEST_TEXT = "A pressing number 9 who works hard off the ball and gets plenty of shots away"
# One requirement per group: the striker example from try_report plus a simple profile.
REQUIREMENTS = {
    "Striker": {"pressures": 5, "npxg": 4, "np_shots": 4, "ball_recoveries": 3},
    "Center Back": {"aerial_duels_won": 2, "progressive_passes": 1, "pass_completion_pct": 1},
    "Full Back/Wing Back": {"progressive_carries": 1, "xa": 1, "tackles_interceptions": 1},
    "Defensive/Central Midfield": {"passes_completed": 1, "ball_recoveries": 1},
    "Attacking Midfield/Winger": {"xa": 1, "key_passes": 1, "successful_dribbles": 1},
}

failures: list[str] = []


def fail(message: str) -> None:
    failures.append(message)
    if len(failures) <= 20:
        print(f"  FAIL {message}")


def expected_phrase(below: int, level: int, n: int, label: str) -> str:
    """The wording rule, written out again independently of src/fit.py.

    below is how many players have a strictly lower raw value; level is how
    many other players share her value.
    """
    if below == n - 1:
        return f"best of {n} {label}"
    if below == 0:
        return f"{'tied for lowest' if level > 0 else 'lowest'} of {n} {label}"
    return f"better than {below} of {n - 1} other {label}"


def raw_counts(values, value) -> tuple[int, int]:
    """Return (players strictly below, other players level) for one raw value."""
    return int((values < value).sum()), int((values == value).sum()) - 1


def check_rank_phrases(conn: sqlite3.Connection) -> None:
    print("1. Rank phrases against raw values")
    season = pd.read_sql_query("SELECT * FROM player_season_p90", conn)
    pctl = pd.read_sql_query("SELECT * FROM player_percentiles", conn).set_index("player_id")
    checked = outright_lowest = tied_lowest = tied_best = 0
    for group, players in season.groupby("position_group"):
        n, label = len(players), fit.GROUP_LABELS[group]
        for metric in fit.ALLOWED_METRICS:
            column = fit.SEASON_COLUMNS[metric]
            values = players[column].to_numpy()
            for player_id, value in zip(players["player_id"], values):
                below, level = raw_counts(values, value)
                percentile = pctl.at[player_id, f"{column}_pctl"]
                derived = fit.players_ranked_below(percentile, n)
                phrase = fit.rank_phrase(percentile, n, label, tied_for_lowest=below == 0 and level > 0)
                if derived != below:
                    fail(f"{group} {metric} {player_id}: derived {derived}, counted {below}")
                if phrase != expected_phrase(below, level, n, label):
                    fail(f"{group} {metric} {player_id}: phrase {phrase!r}")
                outright_lowest += below == 0 and level == 0
                tied_lowest += below == 0 and level > 0
                tied_best += below + level == n - 1 and level > 0
                checked += 1
    print(f"  {checked} player-metric pairs checked across {season['position_group'].nunique()} groups")
    ranked = tied = agrees = 0
    for group, players in season.groupby("position_group"):
        n, label = len(players), fit.GROUP_LABELS[group]
        ranks = report.rank_texts(conn, group)
        for metric in fit.ALLOWED_METRICS:
            column = fit.SEASON_COLUMNS[metric]
            values = players[column].to_numpy()
            for player_id, value in zip(players["player_id"], values):
                better = int((values > value).sum())
                level = int((values == value).sum()) - 1
                expected = f"{'tied ' if level else ''}#{better + 1} of {n} {label}"
                text = ranks[int(player_id)][metric]
                if text != expected:
                    fail(f"{group} {metric} {player_id}: rank {text!r} != {expected!r}")
                below = fit.players_ranked_below(pctl.at[player_id, f"{column}_pctl"], n)
                if not level:
                    agrees += better + 1 == n - below
                    if better + 1 != n - below:
                        fail(f"{group} {metric} {player_id}: #{better + 1} disagrees with better than {below} of {n - 1}")
                tied += bool(level)
                ranked += 1
                if ORDINAL.search(text):
                    fail(f"{group} {metric} {player_id}: ordinal in {text!r}")
    print(f"  {ranked} plain ranks ('#k of N') match raw values; {agrees} untied ones agree with the percentile "
          f"(k = N - players below); {tied} are ties ('tied #k of N')")
    print(f"  {outright_lowest} pairs are outright 'lowest', {tied_lowest} are 'tied for lowest'")
    print(f"  {tied_best} pairs are tied at the top, so none of them is called 'best'")
    if not outright_lowest or not tied_lowest:
        fail("the data should contain both outright and tied lowest values")
    for bad in (0.3, 1.5, -0.1):
        try:
            fit.players_ranked_below(bad, 23)
            fail(f"percentile {bad} for n=23 was accepted")
        except ValueError:
            pass


def check_fit_labels() -> None:
    print("2. Fit labels")
    cases = {
        100: "Excellent fit", 85: "Excellent fit", 84.96: "Excellent fit", 84.94: "Strong fit",
        84.9: "Strong fit", 70: "Strong fit", 69.94: "Moderate fit", 69.9: "Moderate fit",
        55: "Moderate fit", 54.9: "Limited fit", 0: "Limited fit",
    }
    for score, label in cases.items():
        if fit.fit_label(score) != label:
            fail(f"fit_label({score}) = {fit.fit_label(score)!r}, expected {label!r}")
    print(f"  {len(cases)} boundary scores checked")


def check_fact_sheets(conn: sqlite3.Connection) -> list[dict]:
    print("3. Fact sheets for every player in the reference pool")
    season = pd.read_sql_query("SELECT * FROM player_season_p90", conn).set_index("player_id")
    pctl = pd.read_sql_query("SELECT * FROM player_percentiles", conn).set_index("player_id")
    reliability = metric_reliability(conn, 600)
    tiers = dict(zip(reliability["metric"], reliability["tier"]))
    sheets, all_sheets = 0, []
    caveat_counts = {"minutes": 0, "reliability": 0, "pool": 0, "transfer": 0}
    entry_counts = {"tied": 0}
    for group, weights in REQUIREMENTS.items():
        result = fit.fit_scores(conn, {"position_group": group, "weights": weights}, top_n=500)
        table = result.table
        total = sum(weights.values())
        group_rows = season[season["position_group"] == group]
        n, label = len(group_rows), fit.GROUP_LABELS[group]
        for row in table.itertuples(index=False):
            sheet = build_fact_sheet(conn, result, row.player_id)
            all_sheets.append(sheet)
            s, p = season.loc[row.player_id], pctl.loc[row.player_id]
            sheets += 1
            where = f"{row.player}"

            if sheet["player"]["minutes"] != str(int(round(s["minutes"]))):
                fail(f"{where}: minutes {sheet['player']['minutes']}")
            if sheet["shortlist"]["rank"] != str(row.rank) or sheet["fit"]["score"] != f"{row.fit_score:.1f}":
                fail(f"{where}: rank or score")
            if sheet["shortlist"]["reference_pool"] != str(len(table)):
                fail(f"{where}: pool size")

            def check_entry(entry: dict) -> None:
                metric = entry["metric"]
                column = fit.SEASON_COLUMNS[metric]
                raw = s[column]
                value = f"{raw:.1f}%" if metric == "pass_completion_pct" else f"{raw:.2f}"
                if entry["value"] != value:
                    fail(f"{where} {metric}: value {entry['value']} != {value}")
                if entry["percentile"] != str(int(round(p[f"{column}_pctl"] * 100))):
                    fail(f"{where} {metric}: percentile {entry['percentile']}")
                if entry["reliability"] != tiers[metric]:
                    fail(f"{where} {metric}: tier")
                phrase = entry.get("phrase", "")
                own = [entry["name"], entry["value"], entry["unit"], entry["rank"]]
                if not all(part in phrase for part in own) or not phrase.startswith(entry["name"]):
                    fail(f"{where} {metric}: phrase {phrase!r} lacks its own name, value or rank")
                entry_counts["phrases"] = entry_counts.get("phrases", 0) + 1
                below, level = raw_counts(group_rows[column].to_numpy(), raw)
                expected_rank = f"{'tied ' if level else ''}#{n - below - level} of {n} {label}"
                if entry["rank"] != expected_rank:
                    fail(f"{where} {metric}: rank {entry['rank']!r}")
                entry_counts["tied"] += entry["rank"].startswith("tied #")

            for entry in sheet["weighted_metrics"]:
                check_entry(entry)
                share = f"{weights[entry['metric']] / total * 100:.0f}%"
                if entry["weight"] != share:
                    fail(f"{where} {entry['metric']}: weight {entry['weight']} != {share}")
                if f", {entry['weight']} of the score: " not in entry["phrase"] or "(" + entry["weight"] in entry["phrase"]:
                    fail(f"{where} {entry['metric']}: weighted phrase should read 'name, x% of the score: ...'")
                column = fit.SEASON_COLUMNS[entry["metric"]]
                below, _ = raw_counts(group_rows[column].to_numpy(), s[column])
                match = (
                    "clear match" if 4 * below >= 3 * (n - 1)
                    else "partial match" if 2 * below >= n - 1
                    else "no match"
                )
                if entry["match"] != match:
                    fail(f"{where} {entry['metric']}: match {entry['match']!r} != {match!r}")
                entry_counts[match] = entry_counts.get(match, 0) + 1
            pct = {m: p[f"{fit.SEASON_COLUMNS[m]}_pctl"] for m in fit.ALLOWED_METRICS}
            top = sorted(pct.values(), reverse=True)[:3]
            bottom = sorted(pct.values())[:3]
            got_top = [pct[e["metric"]] for e in sheet["strengths"]]
            got_bottom = [pct[e["metric"]] for e in sheet["weaknesses"]]
            if got_top != top or got_bottom != bottom:
                fail(f"{where}: strengths or weaknesses are not the 3 highest / lowest")
            for entry in sheet["strengths"] + sheet["weaknesses"]:
                check_entry(entry)
                column = fit.SEASON_COLUMNS[entry["metric"]]
                below, _ = raw_counts(group_rows[column].to_numpy(), s[column])
                level = (
                    "below the group" if 3 * below < n - 1
                    else "above the group" if 3 * below > 2 * (n - 1)
                    else "around the middle of the group"
                )
                if entry.get("level") != level:
                    fail(f"{where} {entry['metric']}: level {entry.get('level')!r} != {level!r}")
                if not entry["phrase"].endswith(level):
                    fail(f"{where} {entry['metric']}: area phrase does not end with its level")
                entry_counts["level: " + level] = entry_counts.get("level: " + level, 0) + 1
            if any("level" in entry for entry in sheet["weighted_metrics"]):
                fail(f"{where}: weighted metrics should not carry a level")

            caveats = " ".join(sheet["caveats"])
            low_share = sum(weights[m] for m in weights if tiers[m] == "low") / total
            expected = {
                "minutes": s["minutes"] < 900,
                "reliability": low_share > 0.5,
                "pool": len(table) < 30,
                "transfer": "," in s["teams"],
            }
            present = {
                "minutes": "Based on limited playing time" in caveats,
                "reliability": "Most of the fit score (" in caveats and "rests on statistics that vary a lot over one season" in caveats,
                "pool": "Small comparison group" in caveats,
                "transfer": "mid-season move" in caveats,
            }
            for name in expected:
                if expected[name] != present[name]:
                    fail(f"{where}: caveat {name} expected {expected[name]}")
                caveat_counts[name] += present[name]
            jargon = [word for word in ("percentile", "sample size", "reliability tier", "reliability")
                      if word in " ".join(sheet["caveats"]).lower()]
            if jargon:
                fail(f"{where}: limitation wording uses jargon {jargon}")
            if any(e["unit"] == "per 90" for k in ("weighted_metrics", "strengths", "weaknesses") for e in sheet[k]):
                fail(f"{where}: unit should read 'per 90 minutes'")
            verdict_clear = [e["name"] for e in sheet["weighted_metrics"] if e["match"] == "clear match"]
            if verdict_clear and not sheet["verdict"].startswith("She clearly meets the request on"):
                fail(f"{where}: verdict should start with the clearly met metrics")
            if not verdict_clear and "clearly meets the request" in sheet["verdict"]:
                fail(f"{where}: verdict claims a clear match that no metric has")
            if not str(offline_report(sheet).sections["fit_for_profile"]).startswith(sheet["verdict"]):
                fail(f"{where}: the offline report should open Fit to the request with the verdict")
            if not any(expected.values()) and sheet["caveats"] != []:
                fail(f"{where}: no caveat applies, so the caveats should be empty (no fixed sentence)")
            if any("No limitations were flagged" in c or "applies to every player" in c for c in sheet["caveats"]):
                fail(f"{where}: retired limitation wording")
            check_new_fields(conn, sheet, result, s, season, pctl, group_rows, tiers, n, label, weights, entry_counts)
            if any(expected.values()) and len(sheet["caveats"]) != sum(expected.values()):
                fail(f"{where}: {len(sheet['caveats'])} caveats")
    print(f"  {sheets} fact sheets checked; caveats raised: {caveat_counts}")
    print(f"  {entry_counts['tied']} fact-sheet entries are ties ('tied #k of N'), each confirmed from raw values")
    matches = {k: v for k, v in entry_counts.items() if k not in ('tied', 'phrases') and not k.startswith('level')}
    print(f"  {entry_counts.get('phrases', 0)} phrases contain their own name, value, rank and weight or level")
    levels = {k[7:]: v for k, v in entry_counts.items() if k.startswith('level')}
    print(f"  strongest/weakest area levels confirmed from raw counts: {levels}")
    print(f"  weighted-metric match labels confirmed from raw counts: {matches}")
    print(f"  standings confirmed from raw counts (and inside their level's third): "
          f"{ {k[9:]: v for k, v in entry_counts.items() if k.startswith('standing:')} }")
    print(f"  {entry_counts.get('patterns', 0)} flagged patterns, {entry_counts.get('comparisons', 0)} compared players, "
          f"{entry_counts.get('teams', 0)} team contexts, {entry_counts.get('movers', 0)} movers without team context, "
          f"{entry_counts.get('weak pills', 0)} weak-spot pills: all recomputed")
    for key in ("patterns", "comparisons", "teams", "movers", "weak pills"):
        if not entry_counts.get(key):
            fail(f"no fact sheet exercised {key}")
    if not entry_counts["tied"]:
        fail("no fact sheet exercised the 'tied #k of N' wording")
    return all_sheets


POSITIVE = {"best in group", "top three", "top third"}
NEGATIVE = {"bottom third", "bottom three"}
THIRD = {"above the group": "top third", "around the middle of the group": "middle third",
         "below the group": "bottom third"}
PER_GROUP_PATTERNS = {"np_shots_defender": ("Center Back", "Full Back/Wing Back"),
                      "attack": ("Striker", "Attacking Midfield/Winger")}


def expected_standing(values, value, level_text) -> str:
    """The standing rule, written out again from raw values."""
    better, below = int((values > value).sum()), int((values < value).sum())
    tied = int((values == value).sum()) > 1
    if better == 0 and not tied:
        return "best in group"
    if level_text == "above the group" and better < 3:
        return "top three"
    if level_text == "below the group" and below < 3:
        return "bottom three"
    return THIRD[level_text]


def check_new_fields(conn, sheet, result, s, season, pctl, group_rows, tiers, n, label, weights, counts) -> None:
    """Standings, metrics list, key numbers, patterns, comparison, team context, club names, model view."""
    from src.clubs import CLUB_NAMES, club_name

    where = sheet["player"]["name"]
    if [e["metric"] for e in sheet["metrics"]] != list(fit.ALLOWED_METRICS):
        fail(f"{where}: metrics list is not all 14 in order")
    standings = {}
    for entry in sheet["metrics"]:
        column = fit.SEASON_COLUMNS[entry["metric"]]
        values = group_rows[column].to_numpy()
        below, _ = raw_counts(values, s[column])
        level_text = ("below the group" if 3 * below < n - 1 else "above the group" if 3 * below > 2 * (n - 1)
                      else "around the middle of the group")
        expected = expected_standing(values, s[column], level_text)
        standings[entry["metric"]] = expected
        if entry["standing"] != expected or entry["level"] != level_text:
            fail(f"{where} {entry['metric']}: standing {entry['standing']!r} != {expected!r}")
        if THIRD[level_text] != {"best in group": "top third", "top three": "top third",
                                 "bottom three": "bottom third"}.get(entry["standing"], entry["standing"]):
            fail(f"{where} {entry['metric']}: standing outside its level's third")
        if entry["rank_pill"] != entry["rank"].replace(" of ", " / ").split(f" {label}")[0]:
            fail(f"{where} {entry['metric']}: rank pill {entry['rank_pill']!r}")
        counts["standing:" + expected] = counts.get("standing:" + expected, 0) + 1
        mark = "clear weakness" if expected == "bottom three" else "weakness" if expected == "bottom third" else None
        if entry["weakness"] != mark:
            fail(f"{where} {entry['metric']}: weakness mark {entry['weakness']!r} != {mark!r}")
    for entry in sheet["weighted_metrics"]:
        if entry["standing"] != standings[entry["metric"]]:
            fail(f"{where} {entry['metric']}: weighted standing differs")
    # Weight order in words.
    top, low = max(weights.values()), min(weights.values())
    for entry in sheet["weighted_metrics"]:
        w = weights[entry["metric"]]
        word = ("equal weight" if top == low else "most weight" if w == top else "least weight" if w == low
                else "middle weight")
        if word not in entry["weight_order"]:
            fail(f"{where} {entry['metric']}: weight order {entry['weight_order']!r}, expected {word}")
    # Key numbers: requested metrics by weight, then bottom-third weakest areas not requested.
    by_weight = sorted(weights, key=lambda m: -weights[m])
    asked = set(weights)
    lowest = [e["metric"] for e in sheet["weaknesses"]]
    weak = [m for m in lowest if standings[m] in NEGATIVE and m not in asked]
    got = [(k["metric"], k["kind"]) for k in sheet["key_numbers"]]
    if got != [(m, "requested") for m in by_weight] + [(m, "weakness") for m in weak]:
        fail(f"{where}: key numbers {got}")
    counts["weak pills"] = counts.get("weak pills", 0) + len(weak)
    # Patterns, recomputed from the standings.
    rules = [
        (("ball_recoveries", POSITIVE), ("pressures", NEGATIVE), None),
        (("pressures", POSITIVE), ("ball_recoveries", NEGATIVE), None),
        (("tackles_interceptions", POSITIVE), ("pressures", NEGATIVE), None),
        (("np_shots", POSITIVE), None, PER_GROUP_PATTERNS["np_shots_defender"]),
        (("passes_completed", POSITIVE), ("pass_completion_pct", NEGATIVE | {"middle third"}), None),
        (("pass_completion_pct", POSITIVE), ("progressive_passes", NEGATIVE), None),
        (("progressive_passes", POSITIVE), ("pass_completion_pct", NEGATIVE), None),
        (("progressive_carries", POSITIVE), ("successful_dribbles", POSITIVE), None),
        (("aerial_duels_won", POSITIVE), ("tackles_interceptions", NEGATIVE), None),
        (("npxg", POSITIVE), ("np_shots", NEGATIVE | {"middle third"}), PER_GROUP_PATTERNS["attack"]),
        (("np_shots", POSITIVE), ("npxg", NEGATIVE | {"middle third"}), PER_GROUP_PATTERNS["attack"]),
        (("key_passes", POSITIVE), ("xa", NEGATIVE | {"middle third"}), None),
        (("xa", POSITIVE), ("key_passes", NEGATIVE | {"middle third"}), None),
    ]
    expected_patterns = []
    group = sheet["player"]["position_group"]
    for first, second, groups in rules:
        pair = [first] + ([second] if second else [])
        metrics = [m for m, _ in pair]
        if groups and group not in groups:
            continue
        if any(m in used for used in expected_patterns for m in metrics):
            continue
        if all(standings[m] in allowed for m, allowed in pair):
            expected_patterns.append(metrics)
    if [p["metrics"] for p in sheet["patterns"]] != expected_patterns[:3]:
        fail(f"{where}: patterns {[p['metrics'] for p in sheet['patterns']]} != {expected_patterns[:3]}")
    counts["patterns"] = counts.get("patterns", 0) + len(sheet["patterns"])
    # Comparison: the players directly above and below on the shortlist (first: next two; last: two above).
    order = [int(p) for p in result.table["player_id"]]
    pid = order[int(sheet["shortlist"]["rank"]) - 1]
    i = order.index(pid)
    expected_ids = ([order[1], order[2]] if i == 0 else [order[i - 1], order[i - 2]] if i == len(order) - 1
                    else [order[i - 1], order[i + 1]])
    if [c["player_id"] for c in sheet["comparison"]] != expected_ids:
        fail(f"{where}: comparison {[c['player_id'] for c in sheet['comparison']]} != {expected_ids}")
    for other in sheet["comparison"]:
        o = season.loc[other["player_id"]]
        if other["name"] != o["player_name"] or other["clubs"] != [club_name(t) for t in o["teams"].split(",")]:
            fail(f"{where}: comparison name or clubs for {other['name']}")
        for item in other["requested_metrics"]:
            column = fit.SEASON_COLUMNS[item["metric"]]
            relation = "higher" if o[column] > s[column] else "lower" if o[column] < s[column] else "level"
            if item["compared_with_her"] != relation:
                fail(f"{where}: {other['name']} {item['metric']} {item['compared_with_her']} != {relation}")
        counts["comparisons"] = counts.get("comparisons", 0) + 1
    # Club names: display names only; team context only for one club.
    teams = s["teams"].split(",")
    if sheet["player"]["teams"] != [club_name(t) for t in teams]:
        fail(f"{where}: club names {sheet['player']['teams']}")
    raw_names = {k for k, v in CLUB_NAMES.items() if k != v}
    text = json.dumps(sheet, ensure_ascii=False)
    if any(f'"{name}"' in text for name in raw_names) or "Wolfsburg WFC" in text:
        fail(f"{where}: a StatsBomb club name in the fact sheet")
    if len(teams) > 1:
        counts["movers"] = counts.get("movers", 0) + 1
        if sheet["team"] is not None or "share_of_club_minutes" in sheet["player"]:
            fail(f"{where}: a mid-season mover should have no team context")
    else:
        counts["teams"] = counts.get("teams", 0) + 1
        per_match = dict(conn.execute(
            "SELECT t.team_name, SUM(pm.passes_completed) * 1.0 / COUNT(DISTINCT pm.match_id) FROM player_match pm "
            "JOIN teams t ON t.team_id = pm.team_id GROUP BY t.team_name").fetchall())
        mine = per_match[teams[0]]
        better = sum(v > mine for v in per_match.values())
        below = sum(v < mine for v in per_match.values())
        others = len(per_match) - 1
        third = "bottom" if 3 * below < others else "top" if 3 * below > 2 * others else "middle"
        expected = ("most in the league" if better == 0 else f"top three in the league" if third == "top" and better < 3
                    else "bottom three in the league" if third == "bottom" and below < 3
                    else f"{third} third of the league")
        if sheet["team"] != {"club": club_name(teams[0]), "completed_passes_per_match": expected}:
            fail(f"{where}: team context {sheet['team']} != {expected}")
        if "availability" in sheet["player"].get("share_of_club_minutes", "availability"):
            fail(f"{where}: minutes share phrase missing or says 'availability'")
    # The model's view: no phrases, ranks, percentiles, verdict, fit score or weight percentages.
    view = report.model_fact_sheet(sheet)
    view_text = json.dumps(view, ensure_ascii=False)
    banned_keys = ("phrase", "percentile", "rank", "rank_text", "rank_pill", "verdict", "level", "fit", "shortlist",
                   "key_numbers", "caveats", "player_id", "metric")
    found = [k for k in banned_keys if f'"{k}":' in view_text]
    weights_text = [e["weight"] for e in sheet["weighted_metrics"]]
    if found or "#" in view_text or any(f'"{w}"' in view_text for w in weights_text) or sheet["verdict"] in view_text:
        fail(f"{where}: the model's view leaks {found or 'a rank, weight or the verdict'}")
    if [m["name"] for m in view["requested_metrics"]] != [fit.METRIC_NAMES[m] for m in by_weight]:
        fail(f"{where}: the model's requested metrics are not in weight order")
    if {m["standing"] for m in view["requested_metrics"] + view["other_metrics"]} - set(standings.values()):
        fail(f"{where}: the model's view has an unknown standing")
    expected_weak = sorted(((fit.METRIC_NAMES[m], "clear weakness" if st == "bottom three" else "weakness",
                             m in asked, tiers[m]) for m, st in standings.items() if st in NEGATIVE),
                           key=lambda w: (w[1] != "clear weakness", list(fit.METRIC_NAMES.values()).index(w[0])))
    got_weak = sorted(((w["name"], w["weakness"], w["requested"], w["reliability"]) for w in view["weaknesses"]),
                      key=lambda w: (w[1] != "clear weakness", list(fit.METRIC_NAMES.values()).index(w[0])))
    if got_weak != expected_weak:
        fail(f"{where}: the model's weaknesses {got_weak} != {expected_weak}")
    if [w["weakness"] for w in view["weaknesses"]] != sorted((w["weakness"] for w in view["weaknesses"]),
                                                            key=lambda w: w != "clear weakness"):
        fail(f"{where}: clear weaknesses should come first")
    if (len(teams) > 1) != bool(view["player"].get("moved_clubs_mid_season")):
        fail(f"{where}: the mid-season move flag is wrong")
    counts["weak marks"] = counts.get("weak marks", 0) + len(view["weaknesses"])


ORDINAL = re.compile(r"\b\d+(?:st|nd|rd|th)\b")
RANK_COUNT = re.compile(r"^better than (\d+) of (\d+) other ")


def share_from_percentile(entry: dict, pool_size: int) -> float:
    """Return the share of other players she ranks above, from the entry's percentile string.

    Independent of the rank text and match label under test. With fewer than
    101 players, rounding back to a multiple of 1 / (n - 1) recovers the exact count.
    """
    others = pool_size - 1
    return round(int(entry["percentile"]) / 100 * others) / others


def join_names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def check_offline_reports(sheets: list[dict]) -> None:
    print("4. Offline reports for every fact sheet")
    verdict_counts = {"clear": 0, "partly": 0, "not": 0}
    for sheet in sheets:
        name = sheet["player"]["name"]
        sections = offline_report(sheet).sections
        if tuple(sections) != report.SECTIONS:
            fail(f"{name}: offline sections {tuple(sections)}")
        for section, value in sections.items():
            if section == "caveats":
                ok = isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value)
            else:
                ok = isinstance(value, str) and bool(value.strip())
            if not ok:
                fail(f"{name}: offline section {section} is malformed")
        text = json.dumps(sections, ensure_ascii=False)
        caveat_text = json.dumps(sections["caveats"], ensure_ascii=False)
        written = json.dumps({k: v for k, v in sections.items() if k != "caveats"}, ensure_ascii=False)
        mentioned = [e for e in sheet["metrics"] if e["name"] in written]
        unflagged = {
            e["name"] for e in mentioned if e["reliability"] == "low" and e["name"] not in " ".join(sheet["caveats"])
        }
        expected_caveats = list(sheet["caveats"])
        for caveat in expected_caveats:
            if json.dumps(caveat, ensure_ascii=False)[1:-1] not in caveat_text:
                fail(f"{name}: caveat missing from offline report")
        for metric_name in unflagged:
            if metric_name.lower() not in caveat_text.lower() or "vary a lot over one season" not in caveat_text.lower() \
                    and "varies a lot over one season" not in caveat_text.lower():
                fail(f"{name}: low-reliability {metric_name} not named in the caveats")
        if "less dependable" in text.lower() or "No limitations were flagged" in text:
            fail(f"{name}: retired wording in the offline report")
        if "fact sheet" in text.lower():
            fail(f"{name}: offline report mentions the fact sheet")
        # Caveats may mention percentiles as a concept; the template's own wording may not.
        own_text = json.dumps({k: v for k, v in sections.items() if k != "caveats"}, ensure_ascii=False)
        if "percentile" in own_text:
            fail(f"{name}: offline report mentions percentiles outside the caveats")
        # Exact values, ranks and weights are in the key numbers only; every weighted metric is named.
        for entry in sheet["metrics"]:
            if entry["value"] in own_text or entry["rank"] in own_text:
                fail(f"{name}: offline text repeats {entry['metric']}'s value or rank")
        for entry in sheet["weighted_metrics"]:
            if entry["weight"] in own_text or entry["name"] not in json.dumps(sections["fit_for_profile"]):
                fail(f"{name}: offline text gives {entry['metric']}'s weight or leaves it out of the fit")
        plain = own_text.replace("2023/24", "")
        for club in sheet["player"]["teams"] + [c for o in sheet["comparison"] for c in o["clubs"]]:
            plain = plain.replace(club, "the club")  # "1. FC Köln" is a name, not a number
        if re.search(r"\d", plain):
            fail(f"{name}: offline written text contains a number")
        if ORDINAL.search(text):
            fail(f"{name}: offline report uses an ordinal")
        fit_text = json.dumps(sections["fit_for_profile"], ensure_ascii=False)
        verdicts = {"clear": [], "partly": [], "not": []}
        for entry in sheet["weighted_metrics"]:
            share = share_from_percentile(entry, int(sheet["shortlist"]["reference_pool"]))
            key = "clear" if share >= 0.75 else "not" if share < 0.5 else "partly"
            verdicts[key].append(entry["name"])
            verdict_counts[key] += 1
        clauses = {
            "clear": "clearly meets the request on {}",
            "partly": "only partly on {}",
            "not": "not on {}" if (verdicts["clear"] or verdicts["partly"]) else "does not meet the request on {}",
        }
        if "three quarters" in fit_text or "lower half" in fit_text or "better than" in fit_text:
            fail(f"{name}: the fit sentence still uses rank or percentile wording")
        group = fit.GROUP_LABELS[sheet["player"]["position_group"]]
        for key, names in verdicts.items():
            if names and clauses[key].format(join_names(names), group=group) not in fit_text:
                fail(f"{name}: fit_for_profile does not say {key} for {names}")
        if not verdicts["clear"] and "does not" not in fit_text:
            fail(f"{name}: fit_for_profile should say no quality is clearly met")
    print(f"  {len(sheets)} offline reports: five well-formed sections, every caveat quoted, no numbers, values, "
          "ranks, weights or percentiles in the written text")
    print(f"  fit sentence matches the match labels without rank wording; verdicts per weighted metric: "
          f"{verdict_counts}")
    check_offline_weaknesses(sheets)


def check_offline_weaknesses(sheets: list[dict]) -> None:
    """Offline Weaknesses: every bottom-three metric named; no weakness wording without a weakness."""
    none, with_weak = 0, 0
    for sheet in sheets:
        name = sheet["player"]["name"]
        text = offline_report(sheet).sections["weaknesses"]
        weak = [e for e in sheet["metrics"] if e["weakness"]]
        for entry in weak:
            if entry["standing"] == "bottom three" and entry["name"] not in text:
                fail(f"{name}: offline Weaknesses leaves out the clear weakness {entry['name']}")
        if weak:
            with_weak += 1
            continue
        none += 1
        if not text.startswith("The data shows no real weakness.") or re.search(r"weakness(?!\.)|weak spot|problem|concern",
                                                                                text.split(".", 1)[1]):
            fail(f"{name}: offline Weaknesses with no bottom-third metric: {text!r}")
    print(f"  offline Weaknesses: {with_weak} name every clear weakness; {none} with no bottom-third metric say so "
          "and call nothing a weakness")
    if not none:
        fail("no fact sheet without a bottom-third metric was checked")


# A grounded model-style draft for Fenna Kalma (the top striker below), written to pass every
# rule for the model's text, so these cases test only the JSON handling. Grounding paths are
# covered in run_grounding_check.py.
CLEAN_DRAFT = {
    'verdict': 'Fenna Kalma gets into good scoring positions and shoots more than anyone in her group. The trade-off is her ball-carrying and her defending in duels, both clear gaps for a striker.',
    'player_type': 'Kalma is a penalty-box striker who finishes moves rather than building them. Her aerial duels won, among the very best in the group, give her side a target for longer balls.',
    'fit_for_profile': 'Non-penalty shots and non-penalty expected goals (npxG) are where she clearly meets the request. On pressures and ball recoveries she meets it only partly. Compared with Ramona Maier, Kalma is ahead on shooting volume but behind on pressures.',
    'systems': "She suits a side that plays into the box and keeps her close to goal, rather than one that needs its striker to drop deep. She played less than half of her club's league minutes, so her role was a smaller one.",
    'weaknesses': 'Progressive carries, successful dribbles and tackles + interceptions are clear weaknesses, but they matter little for a penalty-box striker. The dribbling and tackling numbers also vary a lot over one season, so that judgement is less certain.',
}
VALID_REPORT: dict = {}


def run_generator(conn, result, player_id, replies, request_text=REQUEST_TEXT):
    """Run generate_report with simulated model replies (strings or exceptions)."""
    with (
        mock.patch.object(report, "call_llm", side_effect=replies) as call,
        mock.patch.object(report, "active_model", return_value=("gemini", "gemini-test")),
    ):
        produced = report.generate_report(conn, request_text, result, player_id)
    return produced, call


def check_generator(conn: sqlite3.Connection) -> None:
    print("5. Report generator with simulated model replies")
    requirement = {"position_group": "Striker", "weights": REQUIREMENTS["Striker"], "min_minutes": 600}
    result = fit.fit_scores(conn, requirement, top_n=1)
    player_id = int(result.table["player_id"].iloc[0])
    sheet = build_fact_sheet(conn, result, player_id)
    if sheet["player"]["name"] != "Fenna Kalma":
        fail(f"the clean draft is written for Fenna Kalma, not {sheet['player']['name']}")
    VALID_REPORT.clear()
    VALID_REPORT.update(report.with_limitations(CLEAN_DRAFT, sheet))
    valid = json.dumps(CLEAN_DRAFT)
    bad_json, missing = "not json", json.dumps({k: v for k, v in CLEAN_DRAFT.items() if k != "verdict"})
    empty_list = json.dumps({**CLEAN_DRAFT, "weaknesses": ""})
    extra_key = json.dumps({**CLEAN_DRAFT, "rating": "A"})
    non_string = json.dumps({**CLEAN_DRAFT, "weaknesses": ["One.", 2]})
    bullets_as_prose = json.dumps({**CLEAN_DRAFT, "player_type": ["One.", "Two."]})
    old_section = json.dumps({**{k: v for k, v in CLEAN_DRAFT.items() if k != "systems"},
                              "what_to_check": ["One.", "Two."]})

    def expect(label, replies, source, calls, check_extra=None, request_text=REQUEST_TEXT):
        produced, call = run_generator(conn, result, player_id, replies, request_text)
        ok = produced.source == source and call.call_count == calls
        if source == "llm":
            ok = ok and (produced.provider, produced.model) == ("gemini", "gemini-test")
            ok = ok and produced.sections == VALID_REPORT
        else:
            ok = ok and (produced.provider, produced.model) == (None, None)
            ok = ok and produced.sections == offline_report(produced.fact_sheet).sections
        if check_extra is not None:
            ok = ok and check_extra(produced, call)
        print(f"  [{'ok' if ok else 'FAIL'}] {label}: {produced.source}, {call.call_count} call(s)")
        if not ok:
            fail(f"generator: {label}")
        return produced, call

    def sends_request_and_sheet(produced, call):
        system, message = call.call_args_list[0].args
        sheet = json.dumps(report.model_fact_sheet(produced.fact_sheet), indent=2, ensure_ascii=False)
        full = json.dumps(produced.fact_sheet, indent=2, ensure_ascii=False)
        return (system == report.SYSTEM_PROMPT and REQUEST_TEXT in message and sheet in message
                and full not in message and '"phrase"' not in message and '"percentile"' not in message)

    def retry_explains(problem):
        def check(produced, call):
            retry = call.call_args_list[1].args[1]
            return "Your previous reply" in retry and problem in retry and REQUEST_TEXT in retry
        return check

    def fallback_note(reason):
        def check(produced, call):
            return produced.notes[0].startswith(f"Used the offline report template. Reason: {reason}")
        return check

    expect("valid reply", [valid], "llm", 1, sends_request_and_sheet)
    expect("fenced reply", [f"```json\n{valid}\n```"], "llm", 1)
    expect("invalid JSON, then valid", [bad_json, valid], "llm", 2, retry_explains("not valid JSON"))
    expect("missing section, then valid", [missing, valid], "llm", 2, retry_explains("Missing section(s): verdict"))
    expect("unexpected key, then valid", [extra_key, valid], "llm", 2, retry_explains("Unexpected key(s): rating"))
    expect("a list with a non-string, then valid", [non_string, valid], "llm", 2,
           retry_explains('"weaknesses" must be a non-empty string'))
    expect("prose section as a list, then valid", [bullets_as_prose, valid], "llm", 2,
           retry_explains('"player_type" must be a non-empty string'))
    expect("the dropped 'What to check' section instead of systems, then valid", [old_section, valid], "llm", 2,
           retry_explains("Missing section(s): systems"))
    expect(
        "empty section twice: offline",
        [empty_list, empty_list],
        "offline",
        2,
        fallback_note("The model's reply could not be used"),
    )
    expect(
        "model unavailable: offline",
        [LLMError("The model did not respond within 30 seconds.")],
        "offline",
        1,
        fallback_note("The model did not respond within 30 seconds."),
    )
    expect(
        "model unavailable on the retry: offline",
        [bad_json, LLMError("The model returned an empty reply.")],
        "offline",
        2,
        fallback_note("The model returned an empty reply."),
    )
    description = "Striker; weights: pressures 31%, npxG 25%, non-penalty shots 25%, ball recoveries 19%; at least 600 minutes"

    def uses_description(produced, call):
        message = call.call_args_list[0].args[1]
        return f"Scout's request:\n{description}\n" in message and description in produced.notes[0]

    expect("no request text: description from weights", [valid], "llm", 1, uses_description, request_text=None)
    expect("blank request text: description from weights", [valid], "llm", 1, uses_description, request_text="  ")
    prompt = report.SYSTEM_PROMPT
    from src.grounding import BANNED_PHRASES
    prompt_ok = all(f'"{name}"' in prompt for name in report.MODEL_SECTIONS) and (
        '"caveats"' not in prompt
        and "do not write them" in prompt
        and all(standing in prompt for standing in report.STANDINGS)
        and "facts to interpret, not words to quote" in prompt
        and "Name every requested metric at least once" in prompt
        and "at most three numbers" in prompt
        and "at most twice" in prompt
        and "never write ranks, rank numbers, percentiles or weights as numbers" in prompt
        and "Do not mention the fact sheet" in prompt
        and "No two sentences may start with the same two words" in prompt
        and "Translate standings into plain football language" in prompt
        and "hedge only genuine inferences, at most once per section" in prompt
        and "No questions and no to-do points" in prompt
        and "never formation numbers" in prompt
        and "Never invent a weakness" in prompt
        and "pace, stamina, positioning or leadership" in prompt
        and "at most say that something varies a lot over one season" in prompt
        # Banned wording is enforced in code, not listed in the prompt.
        and 'Do not start the second sentence with "However"' in prompt
        and "not with a word ending in -ing" in prompt
        and not re.search(r"\b(?:verify|assess|examine)\b", prompt, re.IGNORECASE)
        # The one line naming what to avoid (the rest of the banned wording stays in code only).
        and all(word in prompt for word in ('"reliability"', '"stability"', '"availability"', '"durability"',
                                            "a word ending in -ing", "best in group, top three, top third, "
                                            "middle third, bottom third, bottom three"))
        # No prescribed wording: no example sentences, phrases to copy or banned phrases listed.
        and "For example:" not in prompt and '"phrase"' not in prompt and "word for word" not in prompt
        and not any(p in prompt.lower() for p in BANNED_PHRASES if p.startswith(("her ", "the numbers", "the data")))
        and not any(text in prompt for text in report.STANDING_TEXT.values())
    )
    print(f"  [{'ok' if prompt_ok else 'FAIL'}] system prompt names the five model sections (Limitations and key "
          "numbers built in code), explains standings and weaknesses as data, gives no phrases or example sentences "
          "to copy, bans values, ranks, percentiles and weights, and states the tone, number, naming and opener rules")
    if not prompt_ok:
        fail("system prompt")


def check_position_minutes(conn: sqlite3.Connection, sheets: list[dict]) -> None:
    print("6. Positions played (data/position_minutes.csv)")
    import csv
    path = PROJECT_ROOT / "data" / "position_minutes.csv"
    if not path.exists():
        fail("data/position_minutes.csv is missing (run scripts/build_position_minutes.py)")
        return
    totals: dict[int, float] = {}
    with path.open(encoding="utf-8") as rows:
        for row in csv.DictReader(rows):
            totals[int(row["player_id"])] = totals.get(int(row["player_id"]), 0.0) + float(row["minutes"])
    season = dict(conn.execute("SELECT player_id, minutes FROM player_season_p90").fetchall())
    missing = [pid for pid in season if pid not in totals]
    diffs = {pid: abs(totals[pid] - minutes) for pid, minutes in season.items() if pid in totals}
    worst = max(diffs, key=diffs.get)
    print(f"  {len(diffs)} players: position minutes vs database minutes, max difference "
          f"{diffs[worst]:.2f} min (player {worst})")
    if missing or diffs[worst] > 3:
        fail(f"position minutes: {len(missing)} players missing, max difference {diffs[worst]:.2f} > 3 minutes")
    spans = movers = 0
    for sheet in sheets:
        name = sheet["player"]["name"]
        clubs = sheet["player"]["positions"]
        if [c["club"] for c in clubs] != sheet["player"]["teams"]:
            fail(f"{name}: positions not split by her clubs in season order")
        movers += len(clubs) > 1
        for club in clubs:
            shares = [int(item["share"].rstrip("%")) for item in club["positions"]]
            if not club["positions"] or any(sh < 10 for sh in shares) or shares != sorted(shares, reverse=True):
                fail(f"{name}: positions at {club['club']} {club['positions']}")
            for item in club["positions"]:
                word = "mainly" if int(item["share"].rstrip("%")) >= 60 else "regularly" if int(
                    item["share"].rstrip("%")) >= 25 else "occasionally"
                # Rounding: a share just under a bound may print as the bound.
                if item["frequency"] != word and abs(int(item["share"].rstrip("%")) - {"mainly": 60, "regularly": 25,
                                                                                        "occasionally": 10}[word]) > 1:
                    fail(f"{name}: {item['position']} {item['share']} is {item['frequency']!r}, expected {word!r}")
        view = report.model_fact_sheet(sheet)["player"]
        groups = {item["group"] for club in clubs for item in club["positions"]}
        if bool(view.get("positions_span_groups")) != (len(groups) > 1):
            fail(f"{name}: positions_span_groups is wrong")
        spans += len(groups) > 1
        if "%" in json.dumps(view["positions_played"]):
            fail(f"{name}: the model's positions should be words, not shares")
    print(f"  {len(sheets)} fact sheets: positions with at least 10% of her minutes, whole-percentage shares, the "
          f"model's words (mainly / regularly / occasionally); {spans} span two position groups, {movers} split by club")
    if not spans or not movers:
        fail("no fact sheet exercised spanning position groups or a club split")


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        check_rank_phrases(conn)
        check_fit_labels()
        sheets = check_fact_sheets(conn)
        check_offline_reports(sheets)
        check_generator(conn)
        check_position_minutes(conn, sheets)
    conn.close()
    print()
    if failures:
        print(f"{len(failures)} check(s) failed.")
        sys.exit(1)
    print("All report checks passed.")


if __name__ == "__main__":
    main()

"""Check the Player Profile logic (src/player_profile.py) against the database. No API calls.

1. The pizza has the 14 allowed metrics in the fixed order (the explainer
   tabs' order) with one colour per group.
2. For all 168 players in the reference pool: slice values equal
   player_percentiles, every metric is "higher is better" (as the view
   ranks them), table ranks equal rank_texts, levels equal the shared level
   rule, and the pizza and a radar build without error.
3. Comparison options hold only players from the same group, never the
   player herself; a choice that is no longer valid resets to None.
4. Hover and table texts contain no "%" outside pass completion, no
   "percentile" and no ordinals.
5. Clubs: the display-name mapping covers all 12 teams; the club filter
   includes mid-season transfers under either club; the "all clubs" logic
   and labels; players sorted A-Z by first name ignoring accents; the start
   table and its caption. The Player dropdown for club first then player
   (every position, code in the label), club + group, group first, and
   clearing the group.
8. Season metric charts, for every player and metric: bars add up to the
   season totals, the average line is total / matches (pass accuracy
   pooled), same plot box as the minutes chart, missed matches and the
   transfer marked, hover lines, defaults and the kept choice.
9. Mid-season moves: each club's matches split by the January transfer
   window, recomputed from the matches table for all five movers.
10. Dossier header for all 168 players: position chip (one code per
   group), Club / Nationality (flag) / Minutes / Matches, the minutes bar
   ("71% of minutes", "17 of 22 matches"), the transfer line only for
   movers, never the word "availability"; deep teal, or terracotta on the
   Compare view's second card; the two cards equal, stacked below 900 px.

Run from the project root with: python scripts/run_profile_check.py
"""

import re
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src import hover as hover_pad  # noqa: E402
from src import player_profile as pp  # noqa: E402
from src.eda import metric_reliability  # noqa: E402
from src.fit import ALLOWED_METRICS, GROUP_LABELS, OUTFIELD_GROUPS, SEASON_COLUMNS  # noqa: E402
from src.fit_finder import METRIC_CATEGORIES  # noqa: E402
from src.clubs import CLUB_NAMES, alphabetical_key, club_name  # noqa: E402
from src.metrics import METRICS  # noqa: E402
from src.report import rank_texts  # noqa: E402
from src.wording import LEVEL_BOUNDARIES, LEVELS, level  # noqa: E402

DB_PATH = PROJECT_ROOT / "data" / "scouting.db"
PASS_COMPLETION = "pass_completion_pct"
failures: list[str] = []
counts = {"players": 0, "slices": 0, "texts": 0, "comparisons": 0}


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'ok' if condition else 'FAIL'}] {label}{f': {detail}' if detail else ''}")
    if not condition:
        failures.append(label)


def fail(message: str) -> None:
    failures.append(message)
    if len(failures) <= 20:
        print(f"  FAIL {message}")


def check_order() -> None:
    print("1. Pizza order and colours")
    expected = tuple(m for ms in METRIC_CATEGORIES.values() for m in ms)
    check("14 slices, every allowed metric once, in the explainer's group order",
          pp.PIZZA_ORDER == expected and sorted(expected) == sorted(ALLOWED_METRICS) and len(expected) == 14)
    check("one colour per group, five distinct colours", tuple(pp.CATEGORY_COLORS) == tuple(METRIC_CATEGORIES)
          and len(set(pp.CATEGORY_COLORS.values())) == 5)
    from src.theme import CHART, METRIC_GROUP_COLORS
    check("group colours and their light versions match the theme's METRIC_GROUP_COLORS",
          {g: (pp.CATEGORY_COLORS[g], pp.LESS_DEPENDABLE_COLORS[g]) for g in pp.CATEGORY_COLORS}
          == {g: (c["color"], c["light"]) for g, c in METRIC_GROUP_COLORS.items()})
    check("comparison colours match the theme: teal #12808A, then terracotta #C0704A",
          pp.COMPARISON_COLORS == (CHART["primary"], CHART["comparison"]) == ("#12808A", "#C0704A"))
    direction = {m.name: m.higher_is_better for m in METRICS}
    check("every allowed metric is 'higher is better' (the view ranks ascending)",
          all(direction[m] for m in ALLOWED_METRICS))
    check("ring boundaries are the level rule's thirds", LEVEL_BOUNDARIES == (1 / 3, 2 / 3))


def as_pill(rank: str, pool: int, group: str) -> str:
    """Expected pill text for a rank: "tied #3 of 23 strikers" -> "tied #3 / 23" (pool and group checked)."""
    suffix = f" of {pool} {GROUP_LABELS[group]}"
    return rank[: -len(suffix)] + f" / {pool}" if rank.endswith(suffix) else f"<{rank!r} has the wrong pool>"


def without_pool(rank: str, pool: int, group: str) -> str | None:
    """Return a rank_texts rank minus its " of N <group>" ending, or None if it does not end that way."""
    ending = f" of {pool} {GROUP_LABELS[group]}"
    return rank[: -len(ending)] if rank.endswith(ending) else None


def check_players(conn: sqlite3.Connection, tiers: dict[str, str]) -> None:
    print("2. Every player in the reference pool")
    pctl = pd.read_sql_query("SELECT * FROM player_percentiles", conn).set_index("player_id")
    options = pp.player_options(conn)
    ranks = {group: rank_texts(conn, group) for group in OUTFIELD_GROUPS}
    pools = options["position_group"].value_counts().to_dict()
    check("168 players with at least 600 minutes", len(options) == 168 == len(pctl), str(len(options)))
    for player_id, group in zip(options["player_id"], options["position_group"]):
        player_id = int(player_id)
        profile = pp.load_profile(conn, player_id, tiers)
        counts["players"] += 1
        if [row["metric"] for row in profile["metrics"]] != list(pp.PIZZA_ORDER):
            fail(f"{player_id}: metrics not in pizza order")
        figure = pp.pizza_figure(profile)
        bars = [trace for trace in figure.data if trace.type == "barpolar"]
        if [trace.name for trace in bars] != list(pp.CATEGORY_COLORS):
            fail(f"{player_id}: group traces wrong")
        sliced = {theta: r for trace in bars for theta, r in zip(trace.theta, trace.r)}
        table = pp.metric_rows(profile)
        for index, row in enumerate(profile["metrics"]):
            metric = row["metric"]
            expected = pctl.at[player_id, f"{SEASON_COLUMNS[metric]}_pctl"]
            if sliced[row["short"]] != expected or row["percentile"] != expected:
                fail(f"{player_id} {metric}: slice {sliced[row['short']]} != percentile {expected}")
            shown_rank, full_rank = table[index]["Rank"], ranks[group][player_id][metric]
            if shown_rank != as_pill(full_rank, pools[group], group) or " of " in shown_rank \
                    or row["rank"] != full_rank or table[index]["metric"] != metric:
                fail(f"{player_id} {metric}: shown rank {shown_rank!r} vs rank_texts {full_rank!r}")
            if row["level"] != level(expected, pools[group]) or row["level"] not in LEVELS:
                fail(f"{player_id} {metric}: level {row['level']!r}")
            color = [c for trace in bars for t, c in zip(trace.theta, trace.marker.color) if t == row["short"]][0]
            palette = pp.LESS_DEPENDABLE_COLORS if tiers[metric] == "low" else pp.CATEGORY_COLORS
            if color != palette[row["category"]]:
                fail(f"{player_id} {metric}: colour {color} != {palette[row['category']]}")
            hover = pp.hover_text(row)
            if f"<b>{row['name']}</b>" not in hover or full_rank not in hover \
                    or (pp.HOVER_VARIES in hover) != (tiers[metric] == "low") \
                    or f"color:{pp.LEVEL_TEXT_COLORS[pp.LEVEL_KINDS[row['level']]]}" not in hover \
                    or table[index]["less_dependable"] != (tiers[metric] == "low"):
                fail(f"{player_id} {metric}: hover or table row content")
            texts = [hover, *[str(table[index][c]) for c in pp.TABLE_COLUMNS]]
            for problem in pp.text_problems(texts, allow_percent=metric == PASS_COMPLETION):
                fail(f"{player_id} {metric}: {problem}")
            counts["slices"] += 1
            counts["texts"] += len(texts)
        for problem in pp.text_problems(pp.header_captions(profile),
                                        allow_percent=False):
            fail(f"{player_id}: {problem}")
        other_options = pp.comparison_options(options, group, player_id)
        if other_options.empty:
            fail(f"{player_id}: nobody to compare with")
            continue
        other = pp.load_profile(conn, int(other_options["player_id"].iloc[0]), tiers)
        radar = pp.radar_figure(profile, other)
        shapes = [trace for trace in radar.data if trace.name in (profile["name"], other["name"])]
        if len(shapes) != 2 or any(trace.r[0] != trace.r[-1] or trace.theta[0] != trace.theta[-1]
                                   for trace in shapes) or shapes[0].line.color == shapes[1].line.color:
            fail(f"{player_id}: radar shapes not closed or not two colours")
        if list(shapes[0].theta[:-1]) != [r["short"] for r in profile["metrics"]]:
            fail(f"{player_id}: radar axes not in pizza order")
        side = pp.head_to_head_rows(profile, other)
        if [r["metric"] for r in side] != list(pp.PIZZA_ORDER) or [r["Metric"] for r in side] != [r["Metric"] for r in table]:
            fail(f"{player_id}: head-to-head rows not in pizza order")
        other_id = int(other["player_id"])
        for index, metric in enumerate(pp.PIZZA_ORDER):
            cells = {"a": (player_id, profile), "b": (other_id, other)}
            for who, (pid, who_profile) in cells.items():
                cell = side[index][who]
                if cell["rank"] != as_pill(ranks[group][pid][metric], pools[group], group) \
                        or cell["bar"] != pctl.at[pid, f"{SEASON_COLUMNS[metric]}_pctl"]:
                    fail(f"{player_id} vs {other_id} {metric}: head-to-head {who} {cell}")
            ka, kb = (int(re.search(r"#(\d+) ", ranks[group][pid][metric]).group(1)) for pid in (player_id, other_id))
            if (side[index]["a"]["better"], side[index]["b"]["better"]) != (ka < kb, kb < ka):
                fail(f"{player_id} vs {other_id} {metric}: better rank flags")
        counts["comparisons"] += 1
    print(f"  {counts['players']} players, {counts['slices']} slices and {counts['texts']} texts checked; "
          f"{counts['comparisons']} radars built")


def check_comparisons(conn: sqlite3.Connection) -> None:
    print("3. Comparison options")
    options = pp.player_options(conn)
    bad = 0
    for player_id, group in zip(options["player_id"], options["position_group"]):
        others = pp.comparison_options(options, group, int(player_id))
        if set(others["position_group"]) != {group} or player_id in set(others["player_id"]):
            bad += 1
        if len(others) != (options["position_group"] == group).sum() - 1:
            bad += 1
    check("same group only, never the player herself, everyone else in the group", bad == 0, f"{bad} problems")
    strikers = options[options["position_group"] == "Striker"]
    first, second = int(strikers["player_id"].iloc[0]), int(strikers["player_id"].iloc[1])
    others = pp.comparison_options(options, "Striker", first)
    check("a valid choice is kept", pp.valid_choice(second, others) == second)
    check("the player herself is reset", pp.valid_choice(first, others) is None)
    back = int(options[options["position_group"] == "Center Back"]["player_id"].iloc[0])
    check("a player from another group is reset", pp.valid_choice(back, others) is None)
    check("no choice stays None", pp.valid_choice(None, others) is None)
    check("the group filter only lists that group", set(pp.player_options(conn, "Striker")["position_group"])
          == {"Striker"} and len(pp.player_options(conn, "Striker")) == 23)
    transfers = options[options["label"].str.contains(" / ")]
    check("mid-season transfers show their combined clubs", len(transfers) == 4, ", ".join(transfers["label"]))
    check("an unknown player gives None", pp.load_profile(conn, -1, {}) is None)


def check_clubs(conn: sqlite3.Connection) -> None:
    print("5. Clubs, filter and sort order")
    teams = {row[0] for row in conn.execute("SELECT team_name FROM teams")}
    check("the display-name mapping covers all 12 teams, with 12 distinct names",
          set(CLUB_NAMES) == teams and len(teams) == 12 and len(set(CLUB_NAMES.values())) == 12,
          ", ".join(f"{k} -> {v}" for k, v in sorted(CLUB_NAMES.items())))
    choices = pp.club_choices(conn)
    shown = [club_name(team) for team in choices]
    check("club chips sorted A-Z by display name", shown == sorted(shown, key=alphabetical_key), ", ".join(shown))
    options = pp.player_options(conn)
    check("labels use display names only", not any(raw in label for label in options["label"]
                                                    for raw in ("WFC", "Bayern München W", "Hoffenheim W")))

    bad = 0
    for group in options["position_group"].unique():
        everyone = pp.filter_players(options, group, None)
        if len(everyone) != (options["position_group"] == group).sum():
            bad += 1
        for team in choices:
            picked = pp.filter_players(options, group, [team])
            expected = {pid for pid, g, ts in zip(options["player_id"], options["position_group"], options["teams"])
                        if g == group and team in ts}
            if set(picked["player_id"]) != expected:
                bad += 1
        pair = pp.filter_players(options, group, choices[:2])
        union = set(pp.filter_players(options, group, [choices[0]])["player_id"]) | set(
            pp.filter_players(options, group, [choices[1]])["player_id"])
        if set(pair["player_id"]) != union:
            bad += 1
    check("club filter: each club, and two clubs as a union, in every group", bad == 0, f"{bad} problems")
    agrez = options[options["name"] == "Sara Agrež"].iloc[0]
    in_both = [team for team in agrez["teams"]
               if agrez["player_id"] in set(pp.filter_players(options, agrez["position_group"], [team])["player_id"])]
    check("a mid-season transfer matches either of her clubs", sorted(in_both) == sorted(agrez["teams"])
          and len(in_both) == 2, ", ".join(in_both))

    check("all clubs: ticked, or no chip chosen", pp.selected_clubs(True, ["Köln"]) is None
          and pp.selected_clubs(False, []) is None and pp.selected_clubs(False, ["Köln"]) == ["Köln"])
    check("club button labels", (pp.clubs_label(True, []), pp.clubs_label(False, ["Köln"]),
                                 pp.clubs_label(False, ["Köln", "SC Freiburg", "Hoffenheim W"]))
          == ("All clubs", "1. FC Köln", "3 clubs"))

    names = list(options["name"])
    check("players sorted A-Z by first name, accents and case ignored", names == sorted(names, key=alphabetical_key))
    check("accent-aware order: Ü with U, č with c, é with e, ß as ss",
          alphabetical_key("Tina") < alphabetical_key("Ülla") < alphabetical_key("Vera")
          and alphabetical_key("Bruna") < alphabetical_key("čarna") < alphabetical_key("Dana")
          and alphabetical_key("Ada") < alphabetical_key("Amélie") < alphabetical_key("Amy")
          and alphabetical_key("Grosa") < alphabetical_key("Große") < alphabetical_key("Grosz"))
    check("byte order would differ (so the accent rule matters)", sorted(names) != names)

    strikers = pp.filter_players(options, "Striker", None)
    table = pp.start_table(strikers)
    check("start table: Player, Club, Minutes, Matches, Goals, Assists in the list's order",
          list(table.columns) == list(pp.TABLE_START) == ["Player", "Club", "Minutes", "Matches", "Goals", "Assists"]
          and list(table["Player"]) == list(strikers["name"]) and len(table) == 23)
    season = {name: (int(g), int(a)) for name, g, a in
              conn.execute("SELECT player_name, goals, assists FROM player_season_p90").fetchall()}
    check("start table: goals and assists are whole numbers from player_season_p90 (the same as the cards)",
          all((row.Goals, row.Assists) == season[row.Player] for row in table.itertuples())
          and str(table["Goals"].dtype).startswith("int") and str(table["Assists"].dtype).startswith("int"))
    check("start caption", pp.start_caption(23, "Striker", True, []) ==
          "23 strikers · all clubs · click a card to open her profile"
          and pp.start_caption(4, "Center Back", False, ["Köln"]).startswith("4 center backs · 1. FC Köln ·"))
    empty_club = next(team for team in choices if pp.filter_players(options, "Striker", [team]).empty) if any(
        pp.filter_players(options, "Striker", [team]).empty for team in choices) else None
    check("a club with no strikers gives a friendly message", empty_club is None or
          pp.no_players_message("Striker", False, [empty_club]).startswith("No strikers with at least 600 minutes"),
          club_name(empty_club) if empty_club else "every club has a striker")

    check_selector_flows(options, choices)


def check_selector_flows(options: pd.DataFrame, choices: list[str]) -> None:
    """The Player dropdown for each way through the filters (pp.player_choices; the page only adds
    the session state: a pick with no group fills in hers, valid_choice drops a player who no longer
    matches)."""
    bayern = next(team for team in choices if club_name(team) == "FC Bayern München")
    # Club first, then player: every position from that club, A-Z, the position code in each label.
    club_first = pp.player_choices(options, None, [bayern])
    expected = options[[bayern in teams for teams in options["teams"]]]
    check("club first: all positions from the club (600+ min), A-Z by name, as many as the club has",
          list(club_first["player_id"]) == list(expected["player_id"])
          and club_first["position_group"].nunique() > 1
          and list(club_first["name"]) == sorted(club_first["name"], key=alphabetical_key))
    naschenweng = club_first[club_first["name"] == "Katharina Naschenweng"].iloc[0]
    check("club first: label 'Katharina Naschenweng (FC Bayern München · FB)', a code on every label",
          naschenweng["label"] == "Katharina Naschenweng (FC Bayern München · FB)"
          and all(label.endswith(f" · {pp.POSITION_CODES[g]})")
                  for label, g in zip(club_first["label"], club_first["position_group"])), naschenweng["label"])
    agrez = pp.player_choices(options, None, None)
    check("no group, all clubs: all 168 players; a mover shows both clubs and her code",
          len(agrez) == 168 and "Sara Agrež (VfL Wolfsburg / 1. FC Köln · CB)" in set(agrez["label"]))
    group = naschenweng["position_group"]  # what picking her fills in
    check("club first: after the pick fills in her group, she still matches (the profile stays open)",
          pp.valid_choice(int(naschenweng["player_id"]), pp.player_choices(options, group, [bayern]))
          == int(naschenweng["player_id"]))
    # Club + group: only that group from the club, labels as before (no code); nobody -> the note.
    both = pp.player_choices(options, "Full Back/Wing Back", [bayern])
    check("club + group: that group from that club, labels without a code",
          list(both["player_id"]) == list(pp.filter_players(options, "Full Back/Wing Back", [bayern])["player_id"])
          and all(" · " not in label for label in both["label"]) and len(both) > 0)
    empty = [(g, team) for g in OUTFIELD_GROUPS for team in choices if pp.player_choices(options, g, [team]).empty]
    check("club + group with nobody at 600+ minutes: empty options, so the note replaces the dropdown",
          not empty or pp.no_players_message(empty[0][0], False, [empty[0][1]]).startswith(
              f"No {GROUP_LABELS[empty[0][0]]} with at least 600 minutes played for {club_name(empty[0][1])}"),
          f"{len(empty)} empty group/club pairs" + (f", e.g. {empty[0][0]} at {club_name(empty[0][1])}" if empty else ""))
    check("no group and clubs with nobody: the note names players",
          pp.no_players_message(None, False, [bayern]).startswith("No players with at least 600 minutes played for "
                                                                  "FC Bayern München"))
    # Group first (current flow): unchanged options and labels.
    check("group first: same players and labels as before (filter_players, 'First Last (Club)')",
          all(pp.player_choices(options, g, None)[["player_id", "label"]].equals(
              pp.filter_players(options, g, None)[["player_id", "label"]]) for g in OUTFIELD_GROUPS))
    # Clearing the group keeps her; switching to another group clears her.
    pid = int(naschenweng["player_id"])
    check("clearing the group keeps her (all positions from the clubs); another group clears her",
          pp.valid_choice(pid, pp.player_choices(options, None, [bayern])) == pid
          and pp.valid_choice(pid, pp.player_choices(options, "Striker", [bayern])) is None
          and pp.valid_choice(pid, pp.player_choices(options, "Striker", None)) is None)


# A top scorer with a penalty, a player with several penalties, one without a goal, and two-club players.
SEASON_PLAYERS = ("Ewa Pajor", "Dominique Johanna Anna Petrone Janssen", "Ingibjörg Sigurðardóttir",
                  "Lea Schüller", "Carlotta Wamser", "Sara Agrež")


def check_season_numbers(conn: sqlite3.Connection, tiers: dict[str, str]) -> None:
    check("the goals vs npxG help text", pp.GOALS_VS_NPXG_HELP == "Non-penalty goals minus non-penalty expected goals. "
          "Over one season this difference is largely luck.")
    print("6. Season numbers and the season timeline, against player_match")
    from src.theme import CHART

    check("timeline dark colour matches the theme's CHART['dark']", pp.TIMELINE_DARK == CHART["dark"])
    ids = dict(conn.execute("SELECT player_name, player_id FROM player_season_p90").fetchall())
    for name in SEASON_PLAYERS:
        pid = ids[name]
        # Recomputed here from the per-match rows, not through player_season_p90.
        minutes, goals, pens, assists, npxg, played = conn.execute(
            "SELECT SUM(minutes), SUM(goals), SUM(penalty_goals), SUM(assists), SUM(npxg), COUNT(*) "
            "FROM player_match WHERE player_id = ?", (pid,)).fetchone()
        per_goal = "–" if goals == 0 else str(round(minutes / goals))
        g90, a90 = f"{goals * 90 / minutes:.2f}", f"{assists * 90 / minutes:.2f}"
        diff = round((goals - pens) - npxg, 1)
        diff_text = ("+" if diff >= 0 else "\u2212") + f"{abs(diff):.1f}"
        expected = [("Goals", str(goals)), ("Assists", str(assists)),
                    ("Minutes per goal", per_goal), ("Goals per 90", g90), ("Assists per 90", a90),
                    ("Goals vs npxG", diff_text)]
        numbers = pp.season_numbers(pp.load_profile(conn, pid, tiers))
        check(f"{name}: {', '.join(f'{label} {value}' for label, value in expected)}",
              [(label, value) for label, value, *_ in numbers] == expected,
              "" if [(lb, v) for lb, v, *_ in numbers] == expected else str(numbers))
        check(f"{name}: goals vs npxG explains itself and the luck, nothing else has help",
              [h for _, _, h, _ in numbers] == [None, None, None, None, None, pp.GOALS_VS_NPXG_HELP])
        # Her rank on goals / assists per 90 in the group, recomputed here with pandas (same pool, ties share k).
        group = conn.execute("SELECT position_group FROM player_season_p90 WHERE player_id = ?", (pid,)).fetchone()[0]
        pool = pd.read_sql_query("SELECT player_id, goals, assists, minutes FROM player_season_p90 "
                                 "WHERE position_group = ?", conn, params=(group,)).set_index("player_id")
        want_ranks = []
        for column in ("goals", "assists"):
            per90 = pool[column] * 90 / pool["minutes"]
            k = int(per90.rank(method="min", ascending=False)[pid])
            tied = int((per90 == per90[pid]).sum()) > 1
            want_ranks.append(f"{'tied ' if tied else ''}#{k} of {len(pool)} {GROUP_LABELS[group]}")
        penalty_word = "penalty" if pens == 1 else "penalties"
        check(f"{name}: '{pens} {penalty_word}' under goals; per-90 ranks {want_ranks}",
              [u for *_, u in numbers] == [("text", f"{pens} {penalty_word}"), None, None, ("rank", want_ranks[0]),
                                           ("rank", want_ranks[1]), None], str([u for *_, u in numbers]))

        spells = pp.club_spells(conn, pid)
        figure = pp.timeline_figure(spells)
        dots = {trace.name: trace for trace in figure.data if trace.name in ("Goal", "Assist")}
        per_match = conn.execute(
            "SELECT m.match_week, pm.minutes, pm.goals, pm.assists FROM player_match AS pm "
            "JOIN matches AS m USING (match_id) WHERE pm.player_id = ?", (pid,)).fetchall()
        shown = {kind: len(dots[kind].x) if kind in dots else 0 for kind in ("Goal", "Assist")}
        check(f"{name}: one filled dot per goal ({goals}), one outlined dot per assist ({assists})",
              shown == {"Goal": goals, "Assist": assists}
              and all(dots[k].marker.symbol == sym for k, sym in (("Goal", "circle"), ("Assist", "circle-open"))
                      if k in dots), str(shown))
        at_matchday: dict[int, list[tuple[float, str]]] = {}
        for kind, trace in dots.items():
            for x, y in zip(trace.x, trace.y):
                at_matchday.setdefault(x, []).append((y, kind))
        problems = []
        for week, played_minutes, g, a in per_match:
            want = [(played_minutes + pp.MARKER_STEP * (i + 1), kind)
                    for i, kind in enumerate(["Goal"] * g + ["Assist"] * a)]
            got = sorted(at_matchday.get(week, []))
            if [(round(y, 9), k) for y, k in got] != [(round(y, 9), k) for y, k in want]:
                problems.append(f"matchday {week}: {got} != {want}")
        check(f"{name}: dots stack just above their own bar, goals first, then assists",
              not problems and len({week for week, *_ in per_match}) == len(per_match), "; ".join(problems[:2]))
        lines = [shape for shape in figure.layout.shapes if shape.y0 == shape.y1 and shape.line.dash == "dash"]
        notes = [a.text for a in figure.layout.annotations if a.text.startswith("avg ")]
        check(f"{name}: dashed average line at {minutes / played:.1f} min, labelled 'avg {minutes / played:.0f} min'",
              len(lines) == 1 and abs(lines[0].y0 - minutes / played) < 1e-9
              and lines[0].line.color == CHART["dark"] and notes == [f"avg {minutes / played:.0f} min"])
        check(f"{name}: the y-axis leaves room for the highest dot",
              all(y < figure.layout.yaxis.range[1] for trace in dots.values() for y in trace.y))
        missed = any(m[5] is None for spell in spells for m in spell["matches"])
        legend = [t.name for t in figure.data if t.showlegend is not False]
        want = ([spell["club"] for spell in spells] if len(spells) > 1 else []) \
            + (["Did not play"] if missed else []) + (["Goal"] if goals else []) + (["Assist"] if assists else []) \
            + [pp.AVERAGE_LEGEND]
        check(f"{name}: legend explains every marker once ({', '.join(want)})",
              figure.layout.showlegend is True and sorted(legend) == sorted(want), str(legend))
    profile = pp.load_profile(conn, ids["Lea Schüller"], tiers)
    other = pp.load_profile(conn, ids["Alexandra Popp"], tiers)
    pizza_text = [t for t in pp.pizza_figure(profile).data if t.type == "scatterpolar" and t.mode == "text"]
    radar_text = [t for t in pp.radar_figure(profile, other).data if t.type == "scatterpolar" and t.mode == "text"]
    check("pizza: no ring labels on the slices; the caption's tooltip names the three levels and the lighter slices",
          not pizza_text and all(word in pp.PIZZA_HELP for word in LEVELS)
          and pp.LESS_DEPENDABLE_CHART_CAPTION in pp.PIZZA_HELP and "." == pp.PIZZA_CAPTION[-1]
          and pp.PIZZA_CAPTION.count(".") == 1)
    pizza = pp.pizza_figure(profile)
    check("pizza hover: border in each slice's group colour; padded text (src/hover.py)",
          all(trace.hoverlabel.bordercolor == pp.CATEGORY_COLORS[trace.name]
              for trace in pizza.data if trace.type == "barpolar")
          and all(text.startswith(hover_pad.EDGE_LINE) and text.endswith(hover_pad.EDGE_LINE)
                  for trace in pizza.data if trace.type == "barpolar" for text in trace.customdata))
    radar = pp.radar_figure(profile, other)
    lea_trace = next(t for t in radar.data if t.name == profile["name"])
    check("radar hover: her name first in her line colour; each point's border in its metric's group colour",
          f"<span style='color:{pp.COMPARISON_COLORS[0]}'><b>{profile['name']}</b></span>" in lea_trace.customdata[0]
          and list(lea_trace.hoverlabel.bordercolor)
          == [pp.CATEGORY_COLORS[r["category"]] for r in profile["metrics"] + profile["metrics"][:1]])
    npxg = profile["metrics"][0]
    check("hover lines: dot and bold name, value, '#k of N group', level in its colour, 'varies a lot' for less dependable",
          pp.hover_lines(npxg) == [f"<span style='color:{pp.CATEGORY_COLORS['Shooting']}'>●</span> <b>{npxg['name']}</b>",
                                   f"{npxg['value']} {npxg['unit']}", npxg["rank"],
                                   f"<span style='color:#237447'>Above the group</span>",
                                   f"<span style='color:#5F6B6D'>{pp.HOVER_VARIES}</span>"], str(pp.hover_lines(npxg)))
    from src.theme import LEVEL_STYLES
    check("hover level colours are the theme's level badge text colours",
          pp.LEVEL_TEXT_COLORS == {kind: LEVEL_STYLES[kind]["fg"] for kind in ("above", "middle", "below")})
    check("pad_template keeps <extra></extra> at the end and pads each line",
          hover_pad.pad_template("<b>A</b><br>B<extra></extra>")
          == f"{hover_pad.EDGE_LINE}<br>\u00a0\u00a0<b>A</b>\u00a0\u00a0<br>\u00a0\u00a0B\u00a0\u00a0<br>{hover_pad.EDGE_LINE}<extra></extra>")
    page = pp.metric_table_html(profile)
    check("metric table HTML: 14 rows in pizza order, 'less dependable' tooltips (no tags) on the low-reliability names, pills, badges",
          re.findall(r'<tr data-metric="(\w+)">', page) == list(pp.PIZZA_ORDER)
          and page.count(f'title="{pp.LESS_DEPENDABLE_TOOLTIP}"') == sum(r["reliability"] == "low" for r in profile["metrics"]) == 7
          and pp.LESS_DEPENDABLE_TOOLTIP == "Less dependable: varies a lot over one season" and "tf-tag" not in page
          and all((f'title="{pp.LESS_DEPENDABLE_TOOLTIP}"' in row) == (r["reliability"] == "low")
                  for row, r in zip(re.findall(r'<tr data-metric="\w+">(.*?)</tr>', page, re.S), profile["metrics"]))
          and page.count('<span class="tf-pill">') == 14 and page.count('class="tf-badge"') == 14)
    from src.theme import _CSS as theme_css
    check("head-to-head bars keep a 3px stub, so a player who ranks last does not look like missing data",
          ".tf-h2h-bar span {" in theme_css and "min-width: 3px;" in theme_css.split(".tf-h2h-bar span {")[1].split("}")[0])
    h2h = pp.head_to_head_html(profile, other)
    check("head-to-head HTML: 14 rows, both names as headers, bold pills only for the better rank",
          re.findall(r'<tr data-metric="(\w+)">', h2h) == list(pp.PIZZA_ORDER)
          and f">{profile['name']}</th>" in h2h and f">{other['name']}</th>" in h2h
          and h2h.count("tf-pill is-strong") == sum(r["a"]["better"] + r["b"]["better"]
                                                     for r in pp.head_to_head_rows(profile, other)))
    check("radar keeps its ring labels", len(radar_text) == 1 and list(radar_text[0].text) == list(LEVELS))


def check_cards(conn: sqlite3.Connection) -> None:
    print("7. Landing cards: a watchlist star on every card, no initials")
    options = pp.player_options(conn)
    rows = pp.card_rows(conn, options)
    watched = frozenset({int(options["player_id"].iloc[0])})
    page = pp.cards_html(rows, watched, "&group=Striker")
    ids = [int(pid) for pid in options["player_id"]]
    check("one star link per card, to ?watch=<id> with the list's filters",
          page.count('class="pp-watch') == len(ids) == 168
          and all(f'href="?watch={pid}&amp;group=Striker"' in page for pid in ids))
    check("filled star only for watched players, with matching labels",
          page.count('class="pp-watch is-on"') == 1 and page.count("Remove from your watchlist:") == 1
          and page.count("Add to your watchlist:") == 167)
    check("the card still opens her profile; no initials circle",
          all(f'href="?player={pid}"' in page for pid in ids) and "pp-initials" not in page)
    check("stars are the ☆ / ★ characters (no svg, no icon masks), ★ only for watched players",
          "<svg" not in page.split("</style>")[-1] and "mask" not in pp.CARD_CSS
          and page.count(f'>{pp.STAR_ON}</a>') == 1 and page.count(f'>{pp.STAR_OFF}</a>') == 167)
    check("no fade-out on the sideways-scrolling rows and no teal bar along the card's top edge",
          "gradient" not in pp.CARD_CSS and "border-top" not in pp.CARD_CSS and "--accent" not in page
          and "overflow-x: auto" in pp.CARD_CSS)
    counts = {int(pid): (int(g), int(a)) for pid, g, a in
              conn.execute("SELECT player_id, goals, assists FROM player_season_p90").fetchall()}
    cards = [card for row in rows.values() for card in row]
    check("goals and assists on every card come from player_season_p90",
          len(cards) == 168 and all((card["goals"], card["assists"]) == counts[card["player_id"]] for card in cards))
    club_matches = pp.season_matches_per_club(conn)
    check("minutes bar: her minutes over one club's season (22 matches x 90, from the data), capped at 100%",
          club_matches == 22 and pp.minutes_share(990, 22) == 0.5 and pp.minutes_share(5000, 22) == 1.0
          and all(abs(card["minutes_share"] - min(1.0, float(card["minutes"]) / (22 * 90))) <= 0.5 / (22 * 90) + 1e-12
                  for card in cards))  # the card shows minutes rounded to whole numbers
    popp = next(card for card in cards if card["name"] == "Alexandra Popp")
    one = pp._card_html(popp, True)
    from src.theme import LEVEL_STYLES
    check("card: deep teal header (name; club · flag nationality), goals/assists, '1,367 min' and '19 matches'",
          '<div class="pp-head"><div class="pp-name">Alexandra Popp</div>'
          '<div class="pp-sub">VfL Wolfsburg · <span class="pp-nat">🇩🇪 Germany</span></div></div>' in one
          and "<b>7</b><span>goals</span>" in one and "<b>8</b><span>assists</span>" in one
          and "<span>1,367 min</span><span>19 matches</span>" in one and 'style="width:69.0%"' in one
          and "background: #0E3B43" in pp.CARD_CSS and "color: #9FCFD3" in pp.CARD_CSS, one[:400])
    check("strongest and weakest as level pills (theme colours) with up and down arrows",
          f'background:{LEVEL_STYLES["above"]["bg"]};color:{LEVEL_STYLES["above"]["fg"]}' in one
          and f'background:{LEVEL_STYLES["below"]["bg"]};color:{LEVEL_STYLES["below"]["fg"]}' in one
          and 'tf-icon-up" aria-hidden="true"></span>Shots</span>' in one
          and 'tf-icon-down" aria-hidden="true"></span>Pressures</span>' in one)
    moved = next(card for card in cards if " / " in card["clubs"] or "," in card["clubs"])
    check("long club names (players who changed clubs) wrap instead of being cut off",
          moved["clubs"] in pp._card_html(moved) and "text-overflow" not in pp.CARD_CSS.split(".pp-sub")[1].split("}")[0],
          moved["clubs"])
    head_css = pp.CARD_CSS.split(".pp-head {")[1].split("}")[0]
    check("equal headers: min-height fits a one-line name with two club lines, or a two-line name with one",
          "min-height: max(calc(12px + 11px + 15px * 1.3 + 3px + 2 * 12px * 1.35)," in head_css
          and "calc(12px + 11px + 2 * 15px * 1.3 + 3px + 12px * 1.35))" in head_css and "border-box" in head_css
          and '[class*="st-key-similar_"] [data-testid="stCaptionContainer"] p { min-height: 3lh; }' in pp.CARD_CSS)
    similar = pp.similar_card_html(popp)
    check("similar-players card: same card without the stretched link and the star",
          'class="pp-card is-static"' in similar and "pp-open" not in similar.split("</style>")[-1]
          and "pp-watch" not in similar.split("</style>")[-1] and "<b>7</b><span>goals</span>" in similar)
    check("no back query: plain ?watch=<id> links", f'href="?watch={ids[0]}"' in pp.cards_html(rows, watched))


def check_season_metrics(conn: sqlite3.Connection, tiers: dict[str, str]) -> None:
    print("8. Season metric charts, match by match, against player_season_p90")
    from src.hover import EDGE_LINE

    timeline = pp.timeline_figure(pp.club_spells(conn, conn.execute(
        "SELECT player_id FROM player_season_p90 WHERE player_name = 'Lea Schüller'").fetchone()[0]))
    labels = [a for a in timeline.layout.annotations if a.text.startswith("avg ")]
    check("minutes chart: the average label sits in the right margin, level with its line (clear of the bars)",
          len(labels) == 1 and labels[0].xref == "paper" and labels[0].x == 1 and labels[0].xanchor == "left"
          and labels[0].yref == "y" and timeline.layout.margin.r == pp.SEASON_MARGIN_RIGHT)
    season = pd.read_sql_query("SELECT * FROM player_season_p90", conn).set_index("player_id")
    problems: list[str] = []
    for pid in season.index:
        pid = int(pid)
        profile = pp.load_profile(conn, pid, tiers)
        spells = pp.club_spells(conn, pid)
        data = pp.season_match_data(conn, pid)
        played = [m for spell in spells for m in spell["matches"] if m[5] is not None]
        if len(played) != season.at[pid, "matches"] or set(m[0] for m in played) != set(data["values"]):
            problems.append(f"{pid}: matches on the charts != her matches")
        totals = {c: sum(v[c] for v in data["values"].values()) for c in pp.MATCH_COLUMNS}
        for row in profile["metrics"]:
            metric = row["metric"]
            figure = pp.metric_match_figure(spells, data, row)
            bars = next(t for t in figure.data if t.type == "bar")
            if metric == pp.PASS_ACCURACY:
                want = season.at[pid, "pass_completion_pct"]
                got = totals["passes_completed"] * 100 / totals["passes_attempted"]
            else:
                want, got = season.at[pid, metric], sum(bars.y)
            if abs(got - want) > 1e-6:
                problems.append(f"{pid} {metric}: bars {got} != season {want}")
            lines = [sh for sh in figure.layout.shapes if sh.y0 == sh.y1 and sh.line.dash == "dash"]
            average = pp.season_average(metric, list(data["values"].values()))
            expect_avg = want if metric == pp.PASS_ACCURACY else want / season.at[pid, "matches"]
            if len(lines) != 1 or abs(lines[0].y0 - expect_avg) > 1e-6 or abs(average - expect_avg) > 1e-6:
                problems.append(f"{pid} {metric}: average line")
            color = (pp.LESS_DEPENDABLE_COLORS if row["reliability"] == "low" else pp.CATEGORY_COLORS)[row["category"]]
            if bars.marker.color != color or bars.hoverlabel.bordercolor != pp.CATEGORY_COLORS[row["category"]]:
                problems.append(f"{pid} {metric}: bar or hover colour")
            if (list(figure.layout.xaxis.range) != list(timeline.layout.xaxis.range)
                    or (figure.layout.margin.l, figure.layout.margin.r) != (timeline.layout.margin.l, timeline.layout.margin.r)
                    or figure.layout.yaxis.automargin is not False):
                problems.append(f"{pid} {metric}: plot box differs from the minutes chart")
            hovered = [x for t in figure.data if t.type in ("bar", "scatter") for x in t.x]
            if sorted(hovered) != sorted(m[2] for spell in spells for m in spell["matches"]):
                problems.append(f"{pid} {metric}: not every club match has a bar, hover point or missed circle")
            missed = [t for t in figure.data if t.name == "Did not play"]
            want_missed = [sorted(m[2] for m in sp["matches"] if m[5] is None) for sp in spells]
            if [sorted(t.x) for t in missed] != [w for w in want_missed if w] \
                    or any(t.marker.symbol != "circle-open" for t in missed):
                problems.append(f"{pid} {metric}: missed-match circles")
            bands = [sh for sh in figure.layout.shapes if sh.type == "rect"]
            line = any(sh.x0 == sh.x1 == pp.transfer_x(spells) for sh in figure.layout.shapes)
            if len(spells) > 1 and not (line or bands):
                problems.append(f"{pid} {metric}: transfer not marked")
            if [(sh.x0 + sh.x1) / 2 for sh in bands] != pp.transfer_window_matchdays(spells):
                problems.append(f"{pid} {metric}: transfer-window bands")
            texts = [c for t in figure.data for c in (t.customdata or [])]
            if not all(c.startswith(EDGE_LINE) and c.endswith(EDGE_LINE) for c in texts):
                problems.append(f"{pid} {metric}: hover not padded")
            if metric != pp.PASS_ACCURACY and any("%" in c for c in texts):
                problems.append(f"{pid} {metric}: % in a count hover")
        defaults = pp.default_season_metrics(profile)
        percentile_of = {r["metric"]: r["percentile"] for r in profile["metrics"]}
        if defaults[0] != pp.strongest_first(percentile_of)[0] or defaults[-1] != pp.weakest_first(percentile_of)[0]:
            problems.append(f"{pid}: default metrics are not her strongest and weakest area")
        counts["season_players"] = counts.get("season_players", 0) + 1
    check(f"all {len(season)} players, 14 metrics each: bars add up to the season totals, average = total / matches "
          "(pass accuracy pooled), group colours, same plot box as the minutes chart, every club match shown, "
          "missed circles, transfer line, padded hovers, defaults = strongest and weakest area",
          not problems, "; ".join(problems[:5]))

    ids = dict(conn.execute("SELECT player_name, player_id FROM player_season_p90").fetchall())
    pid = ids["Sara Agrež"]
    spells, data = pp.club_spells(conn, pid), pp.season_match_data(conn, pid)
    row = next(r for r in pp.load_profile(conn, pid, tiers)["metrics"] if r["metric"] == "ball_recoveries")
    bars = pp.metric_match_figure(spells, data, row).data[0]
    hover = bars.customdata[list(bars.x).index(14)]
    check("hover: matchday and date, opponent and result, her minutes, the value (Agrež, matchday 14)",
          all(part in hover for part in ("<b>Matchday 14</b> · 18 Feb 2024", "at MSV Duisburg · D 0–0", "98 minutes",
                                         "<b>Ball recoveries</b>: 12")), hover)
    check("result from her club's side: W/D/L with her goals first",
          pp.match_result((1, "", 1, "X", True), {1: (2, 1)}) == "W 2–1"
          and pp.match_result((1, "", 1, "X", False), {1: (2, 1)}) == "L 1–2"
          and pp.match_result((1, "", 1, "X", False), {}) == "")
    no_pass = conn.execute("SELECT player_id, match_id FROM player_match WHERE passes_attempted = 0 "
                           "AND player_id IN (SELECT player_id FROM player_season_p90) LIMIT 1").fetchone()
    if no_pass:
        pid, match_id = no_pass
        spells, data = pp.club_spells(conn, pid), pp.season_match_data(conn, pid)
        row = next(r for r in pp.load_profile(conn, pid, tiers)["metrics"] if r["metric"] == pp.PASS_ACCURACY)
        figure = pp.metric_match_figure(spells, data, row)
        week = next(m[2] for sp in spells for m in sp["matches"] if m[0] == match_id)
        flat = next(t for t in figure.data if t.name == "No bar")
        check("pass accuracy with no pass attempted: no bar, hover says 'no passes attempted'",
              week not in figure.data[0].x and week in flat.x
              and "no passes attempted" in flat.customdata[list(flat.x).index(week)])
    saved = {"player": 1, "metrics": ["xa", "pressures", "bogus"]}
    check("the saved choice comes back for the same player only (switching views); max 4",
          pp.restored_season_metrics(saved, 1, ["npxg"]) == ["xa", "pressures"]
          and pp.restored_season_metrics(saved, 2, ["npxg"]) == ["npxg"]
          and pp.restored_season_metrics(None, 2, ["npxg"]) == ["npxg"]
          and pp.restored_season_metrics({"player": 1, "metrics": list(pp.PIZZA_ORDER)}, 1, []) == list(pp.PIZZA_ORDER[:4])
          and pp.MAX_SEASON_METRICS == 4)
    previous = ["npxg", "xa", "key_passes", "pressures"]
    check("bubbles: a 5th pick is undone (blocked), a 4th or a deselect stands, the order follows the table",
          pp.capped_season_metrics(previous + ["dribbles"], previous) == (pp.capped_season_metrics(previous, [])[0], True)
          and pp.capped_season_metrics(["pressures", "npxg"], previous) == (["npxg", "pressures"], False)
          and pp.capped_season_metrics([], previous) == ([], False)
          and pp.capped_season_metrics(list(reversed(previous)), previous[:3])
          == ([m for m in pp.PIZZA_ORDER if m in previous], False))
    check("hint and caption wording", pp.SEASON_METRICS_HINT == "Select metrics to see them game by game"
          and "Up to 4 metrics" in pp.SEASON_METRICS_LIMIT
          and pp.SEASON_METRICS_CAPTION.count(".") == 1)


def check_transfer_window(conn: sqlite3.Connection) -> None:
    print("9. Mid-season moves: the season split by the January transfer window (1-31 January 2024)")
    check("window dates", (pp.WINDOW_START, pp.WINDOW_END) == ("2024-01-01", "2024-01-31"))
    movers = conn.execute("SELECT p.player_id, p.player_name FROM player_match AS pm JOIN players AS p USING (player_id) "
                          "GROUP BY pm.player_id HAVING COUNT(DISTINCT pm.team_id) > 1 ORDER BY p.player_name").fetchall()
    check("five players moved clubs (Lara Marti has no profile: under 600 minutes)", [n for _, n in movers] ==
          ["Amira Arfaoui", "Carlotta Wamser", "Lara Marti", "Lisa Josten", "Sara Agrež"], str(movers))
    for pid, name in movers:
        spells = pp.club_spells(conn, pid)
        first, second = spells
        problems = []
        for spell, outside in ((first, lambda d: d > pp.WINDOW_END), (second, lambda d: d < pp.WINDOW_START)):
            # Recomputed here from matches: every club match on her side of the window, plus January ones she played.
            rows = conn.execute("SELECT match_id, match_date FROM matches WHERE ? IN (home_team_id, away_team_id)",
                                (spell["team_id"],)).fetchall()
            mine = {mid for (mid,) in conn.execute("SELECT match_id FROM player_match WHERE player_id = ? AND team_id = ?",
                                                    (pid, spell["team_id"]))}
            january = {mid for mid, d in rows if pp.WINDOW_START <= d <= pp.WINDOW_END}
            want = {mid for mid, d in rows if not outside(d) and mid not in january} | (january & mine)
            if {m[0] for m in spell["matches"]} != want:
                problems.append(f"{spell['club']}: counted matches")
            if {m[0] for m in spell["window"]} != january - mine:
                problems.append(f"{spell['club']}: unassigned January matches")
            if not mine <= want:
                problems.append(f"{spell['club']}: a played match is not counted")
            if any(outside(d) for mid, d in rows if mid in mine):
                problems.append(f"{spell['club']}: appearance on the wrong side of the window")
            if {m[0] for m in spell["matches"] if m[5] is None} & {m[0] for m in spell["window"]}:
                problems.append(f"{spell['club']}: a window match shown as missed")
        check(f"{name}: {first['club']} before January ({first['appearances']} of {len(first['matches'])}), "
              f"{second['club']} after ({second['appearances']} of {len(second['matches'])}), "
              f"band on matchdays {pp.transfer_window_matchdays(spells)}", not problems, "; ".join(problems))
    ids = {n: pid for pid, n in movers}
    agrez = pp.club_spells(conn, ids["Sara Agrež"])
    check("Agrež: Wolfsburg counts all 10 autumn matches (2 played, 8 missed); Köln 12 incl. her January match; no band",
          [(s["appearances"], len(s["matches"])) for s in agrez] == [(2, 10), (11, 12)]
          and pp.transfer_window_matchdays(agrez) == [])
    check("Agrež: header bar covers both clubs (13 of 22 matches); the line under it names each side of the window",
          (pp.minutes_played(agrez)["appearances"], pp.minutes_played(agrez)["matches"]) == (13, 22)
          and pp.transfer_note(agrez) == "January move: VfL Wolfsburg 2 of 10 matches, then 1. FC Köln 11 of 12",
          str(pp.transfer_note(agrez)))
    check("every mover gets the transfer line (non-movers: section 10)",
          all(pp.transfer_note(pp.club_spells(conn, pid)) for pid, _ in movers))
    wamser = pp.club_spells(conn, ids["Carlotta Wamser"])
    figure = pp.timeline_figure(wamser)
    bands = [sh for sh in figure.layout.shapes if sh.type == "rect"]
    missed = [x for t in figure.data if t.name == "Did not play" for x in t.x]
    check("Wamser: no January match, so matchday 11 is a grey 'transfer window' band (not missed, no dashed line), "
          "'Move to 1. FC Köln' above it",
          pp.transfer_window_matchdays(wamser) == [11] and len(bands) == 1 and (bands[0].x0 + bands[0].x1) / 2 == 11
          and bands[0].fillcolor == pp.WINDOW_FILL and 11 not in missed
          and not any(sh.type == "line" and sh.x0 == sh.x1 for sh in figure.layout.shapes)
          and any(a.text == pp.WINDOW_LABEL and a.x == 11 for a in figure.layout.annotations)
          and any(a.text == "Move to 1. FC Köln" and a.x == 11 for a in figure.layout.annotations))
    check("captions: the band for Wamser, the dashed line for a mover without one, unchanged for one club",
          pp.season_caption(wamser) == pp.SEASON_CAPTION + " The grey band is the January transfer window: "
          "her move from Eintracht Frankfurt to 1. FC Köln."
          and pp.season_caption(agrez) == pp.SEASON_CAPTION + " The dashed line marks her move from VfL Wolfsburg "
          "to 1. FC Köln." and pp.season_caption(agrez[:1]) == pp.SEASON_CAPTION)
    check("the band label hides the average line behind it",
          next(a for a in figure.layout.annotations if a.text == pp.WINDOW_LABEL).bgcolor == pp.WINDOW_FILL)
    josten = pp.timeline_figure(pp.club_spells(conn, ids["Lisa Josten"]))
    check("Josten: played her January match for Duisburg, so a dashed move line at 10.5 and no band",
          not any(sh.type == "rect" for sh in josten.layout.shapes)
          and any(sh.x0 == sh.x1 == 10.5 for sh in josten.layout.shapes))
    single = pp.club_spells(conn, conn.execute(
        "SELECT player_id FROM player_season_p90 WHERE player_name = 'Lea Schüller'").fetchone()[0])
    check("one club: every club match counts, no window", len(single) == 1 and len(single[0]["matches"]) == 22
          and single[0]["window"] == [] and pp.transfer_window_matchdays(single) == [])


def check_dossier(conn: sqlite3.Connection, tiers: dict[str, str]) -> None:
    print("10. Dossier header: position chip, facts, minutes bar (one card, or two in the Compare view)")
    from src.theme import _CSS as css, CHART, COLORS
    check("header colours: deep teal for her, the comparison terracotta for the second player",
          pp.HEADER_COLORS == (COLORS["primary"], CHART["comparison"]) == ("#0E3B43", "#C0704A"))
    check("one position code per group", set(pp.POSITION_CODES) == set(OUTFIELD_GROUPS)
          and len(set(pp.POSITION_CODES.values())) == len(OUTFIELD_GROUPS)
          and all(re.fullmatch(r"[A-Z]{2}", code) for code in pp.POSITION_CODES.values()), str(pp.POSITION_CODES))
    names = dict(conn.execute("SELECT player_name, player_id FROM player_season_p90").fetchall())
    cards = {c["player_id"]: c for row in pp.card_rows(conn, pp.player_options(conn)).values() for c in row}
    labels = ["Club", "Nationality", "Minutes", "Matches"]
    problems = []
    for pid, card in cards.items():
        profile = pp.load_profile(conn, pid, tiers)
        spells = pp.club_spells(conn, pid)
        page = pp.dossier_card_html(profile, card["nationality"], spells)
        played = pp.minutes_played(spells)
        if re.findall(r'<div class="tf-fact"><span>([^<]+)</span>', page) != labels:
            problems.append(f"{card['name']}: facts")
        if f'>{pp.POSITION_CODES[profile["position_group"]]}</div>' not in page:
            problems.append(f"{card['name']}: chip")
        if f'>{played["share"]:.0%} of minutes</span>' not in page \
                or f'>{played["appearances"]} of {played["matches"]} matches</span>' not in page:
            problems.append(f"{card['name']}: bar labels")
        if card["nationality"] not in page:
            problems.append(f"{card['name']}: nationality with flag")
        text = (page + " ".join(pp.header_captions(profile))).lower()
        if "availability" in text or "available" in text:
            problems.append(f"{card['name']}: says availability")
        if (len(spells) > 1) != ("tf-mins-note" in page):
            problems.append(f"{card['name']}: transfer line")
    check("all 168 headers: chip with her group's code, Club / Nationality (flag) / Minutes / Matches, "
          "'71% of minutes' and '17 of 22 matches', the transfer line only for movers, no 'availability'",
          not problems and len(cards) == 168, "; ".join(problems[:5]))
    first, second = (pp.load_profile(conn, names[n], tiers) for n in ("Katharina Naschenweng", "Verena Hanshaw"))
    left = pp.dossier_card_html(first, "x", pp.club_spells(conn, first["player_id"]))
    right = pp.dossier_card_html(second, "x", pp.club_spells(conn, second["player_id"]), pp.HEADER_COLORS[1])
    check("Naschenweng: FB chip and bar in deep teal, 71% of minutes, 17 of 22 matches",
          '<div class="tf-chip" style="background:#0E3B43" title="Full Back/Wing Back"' in left
          and "background:#0E3B43\"></div>" in left and ">71% of minutes<" in left and ">17 of 22 matches<" in left)
    check("comparison card: chip and bar fill terracotta", right.count("background:#C0704A") == 2)
    chip_css = css.split(".tf-chip {")[1].split("}")[0]
    track_css = css.split(".tf-mins-track {")[1].split("}")[0]
    check("chip white on deep teal; thin bar (6px) on a light grey track; facts wrap at half width",
          "color: #FFFFFF" in chip_css and "height: 6px" in track_css and COLORS["sage"] in track_css
          and "flex-wrap: wrap" in css.split(".tf-facts {")[1].split("}")[0] and "tf-avatar" not in css)
    check("two equal cards side by side, stacked below 900 px",
          ".st-key-profile_headers > * { flex: 1 1 0 !important; min-width: 0; }" in css
          and "@media (max-width: 900px) {\n    .st-key-profile_headers { flex-direction: column; }" in css)


def check_report_agreement(conn: sqlite3.Connection, tiers: dict[str, str]) -> None:
    """The report's fact sheet uses the profile's levels, ranks, rank pills and club names, and its
    weak spots follow the profile's rule (a weakness is in the bottom third, "below")."""
    print("10. Reports agree with the profile")
    from src.fit import fit_scores
    from src.report import build_fact_sheet, real_weaknesses

    thirds = {"above the group": {"best in group", "top three", "top third"},
              "around the middle of the group": {"middle third"},
              "below the group": {"bottom third", "bottom three"}}
    problems, weak_spots, sheets = [], 0, 0
    for group in OUTFIELD_GROUPS:
        result = fit_scores(conn, {"position_group": group, "weights": {"aerial_duels_won": 1}}, top_n=500)
        for player_id in result.table["player_id"]:
            player_id = int(player_id)
            sheet = build_fact_sheet(conn, result, player_id)
            profile = pp.load_profile(conn, player_id, tiers)
            sheets += 1
            by_metric = {row["metric"]: row for row in profile["metrics"]}
            rows = {row["metric"]: row for row in pp.metric_rows(profile)}
            for entry in sheet["metrics"]:
                row = by_metric[entry["metric"]]
                if entry["level"] != row["level"] or entry["rank"] != row["rank"]:
                    problems.append(f"{player_id} {entry['metric']}: level or rank differs from the profile")
                if entry["standing"] not in thirds[row["level"]]:
                    problems.append(f"{player_id} {entry['metric']}: standing {entry['standing']} outside {row['level']}")
                if entry["rank_pill"] != rows[entry["metric"]]["Rank"]:
                    problems.append(f"{player_id} {entry['metric']}: rank pill {entry['rank_pill']} != "
                                    f"{rows[entry['metric']]['Rank']}")
            weak = [e["metric"] for e in real_weaknesses(sheet)]
            expected = [e["metric"] for e in sheet["weaknesses"] if by_metric[e["metric"]]["level"] == "below the group"]
            if weak != expected:
                problems.append(f"{player_id}: weak spots {weak} != the profile's below-the-group weakest areas {expected}")
            weak_spots += len(weak)
            if sheet["player"]["teams"] != list(profile["clubs"]):
                problems.append(f"{player_id}: report clubs {sheet['player']['teams']} != profile {profile['clubs']}")
    for problem in problems[:5]:
        print(f"    {problem}")
    check(f"{sheets} fact sheets: levels, ranks, rank pills and club names match the profile; standings sit "
          f"inside the profile's thirds; {weak_spots} weak spots are exactly her bottom-third weakest areas",
          not problems, f"{len(problems)} problem(s)")


def main() -> None:
    check_order()
    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        tiers = dict(zip(*[metric_reliability(conn, 600)[c] for c in ("metric", "tier")]))
        check_players(conn, tiers)
        check_comparisons(conn)
        check_clubs(conn)
        check_season_numbers(conn, tiers)
        check_cards(conn)
        check_season_metrics(conn, tiers)
        check_transfer_window(conn)
        check_dossier(conn, tiers)
        check_report_agreement(conn, tiers)
    conn.close()
    print()
    if failures:
        print(f"{len(failures)} check(s) failed.")
        sys.exit(1)
    print(f"All profile checks passed: {counts['players']} players, {counts['slices']} slices, "
          f"{counts['comparisons']} comparisons.")


if __name__ == "__main__":
    main()

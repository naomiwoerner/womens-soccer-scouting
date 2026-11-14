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

Run from the project root with: python scripts/run_profile_check.py
"""

import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src import player_profile as pp  # noqa: E402
from src.eda import metric_reliability  # noqa: E402
from src.fit import ALLOWED_METRICS, OUTFIELD_GROUPS, SEASON_COLUMNS  # noqa: E402
from src.fit_finder import METRIC_CATEGORIES  # noqa: E402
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
    direction = {m.name: m.higher_is_better for m in METRICS}
    check("every allowed metric is 'higher is better' (the view ranks ascending)",
          all(direction[m] for m in ALLOWED_METRICS))
    check("ring boundaries are the level rule's thirds", LEVEL_BOUNDARIES == (1 / 3, 2 / 3))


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
        if [trace.name for trace in bars] != list(pp.CATEGORY_COLORS) or any(
                trace.marker.color != pp.CATEGORY_COLORS[trace.name] for trace in bars):
            fail(f"{player_id}: group traces or colours wrong")
        sliced = {theta: r for trace in bars for theta, r in zip(trace.theta, trace.r)}
        table = pp.profile_table(profile)
        for index, row in enumerate(profile["metrics"]):
            metric = row["metric"]
            expected = pctl.at[player_id, f"{SEASON_COLUMNS[metric]}_pctl"]
            if sliced[row["short"]] != expected or row["percentile"] != expected:
                fail(f"{player_id} {metric}: slice {sliced[row['short']]} != percentile {expected}")
            if table.iloc[index]["Rank"] != ranks[group][player_id][metric]:
                fail(f"{player_id} {metric}: rank {table.iloc[index]['Rank']!r}")
            if row["level"] != level(expected, pools[group]) or row["level"] not in LEVELS:
                fail(f"{player_id} {metric}: level {row['level']!r}")
            opacity = [o for trace in bars for t, o in zip(trace.theta, trace.marker.opacity) if t == row["short"]][0]
            want = pp.LESS_DEPENDABLE_OPACITY if tiers[metric] == "low" else pp.DEPENDABLE_OPACITY
            if opacity != want:
                fail(f"{player_id} {metric}: opacity {opacity} != {want}")
            texts = [pp.hover_text(row), *[str(v) for v in table.iloc[index]]]
            for problem in pp.text_problems(texts, allow_percent=metric == PASS_COMPLETION):
                fail(f"{player_id} {metric}: {problem}")
            counts["slices"] += 1
            counts["texts"] += len(texts)
        for problem in pp.text_problems(pp.header_captions(profile) + [pp.less_dependable_note(profile)],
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
        side = pp.comparison_table(profile, other)
        if list(side["Metric"]) != list(table["Metric"]) or len(side.columns) != 5:
            fail(f"{player_id}: comparison table shape")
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
    check("mid-season transfers show their combined teams", len(transfers) == 4, ", ".join(transfers["label"]))
    check("an unknown player gives None", pp.load_profile(conn, -1, {}) is None)


def main() -> None:
    check_order()
    with sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True) as conn:
        tiers = dict(zip(*[metric_reliability(conn, 600)[c] for c in ("metric", "tier")]))
        check_players(conn, tiers)
        check_comparisons(conn)
    conn.close()
    print()
    if failures:
        print(f"{len(failures)} check(s) failed.")
        sys.exit(1)
    print(f"All profile checks passed: {counts['players']} players, {counts['slices']} slices, "
          f"{counts['comparisons']} comparisons.")


if __name__ == "__main__":
    main()

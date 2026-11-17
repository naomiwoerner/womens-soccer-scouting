"""Check the display-only goals and assists against the raw StatsBomb events. No API calls.

1. Raw counts are recomputed here, event by event (separately from
   src/metrics.py): goals are Shot events with a Goal outcome, penalty goals
   the ones with shot_type Penalty, assists Pass events with
   pass_goal_assist True. Own goals are their own event types and never
   count.
2. player_match equals those counts for every player and match, and no raw
   goal or assist belongs to a player without a player_match row.
3. Goals plus own goals equal the final scores in the matches table.
4. player_season_p90's season totals equal the player_match sums.
5. The totals are display-only: marked display_only = 1 in
   metric_definitions, and absent from ALLOWED_METRICS, the season columns
   and player_percentiles.

Then prints the top 10 scorers and top 10 assisters over all players (any
minutes, any position), with everyone tied on 10th place, for comparison
with the official 2023/24 list.

Run from the project root with: python scripts/run_goals_check.py
"""

import sqlite3
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.clubs import display_teams  # noqa: E402
from src.data_loader import EVENTS_PATH  # noqa: E402
from src.fit import ALLOWED_METRICS, SEASON_COLUMNS  # noqa: E402
from src.metrics import DISPLAY_TOTALS  # noqa: E402

DB_PATH = PROJECT_ROOT / "data" / "scouting.db"
TOTALS = [total.name for total in DISPLAY_TOTALS]
TOP_N = 10
POOL_MINUTES = 600


def raw_counts() -> dict[str, Counter]:
    """Return {total: Counter((match_id, player_id) -> count)} plus own goals per match."""
    events = pd.read_parquet(
        EVENTS_PATH,
        columns=["match_id", "player_id", "type", "shot_outcome", "shot_type", "pass_goal_assist"],
        filters=[("type", "in", ["Shot", "Pass", "Own Goal Against"])],
    )
    counts = {name: Counter() for name in [*TOTALS, "own_goals"]}
    for event in events.itertuples(index=False):
        if event.type == "Own Goal Against":
            counts["own_goals"][event.match_id] += 1
            continue
        key = (int(event.match_id), int(event.player_id))
        if event.type == "Shot" and event.shot_outcome == "Goal":
            counts["goals"][key] += 1
            if event.shot_type == "Penalty":
                counts["penalty_goals"][key] += 1
        elif event.type == "Pass" and event.pass_goal_assist is True:
            counts["assists"][key] += 1
    return counts


def check_player_match(conn: sqlite3.Connection, raw: dict[str, Counter]) -> list[str]:
    """Return mismatches between player_match and the raw counts."""
    problems = []
    rows = pd.read_sql_query(f"SELECT match_id, player_id, {', '.join(TOTALS)} FROM player_match", conn)
    stored_keys = set(zip(rows["match_id"], rows["player_id"]))
    for name in TOTALS:
        stored = {(m, p): v for m, p, v in zip(rows["match_id"], rows["player_id"], rows[name]) if v}
        if stored != dict(raw[name]):
            wrong = set(stored.items()) ^ set(raw[name].items())
            problems.append(f"{name}: {len(wrong)} player-match counts differ from the raw events")
        lost = [key for key in raw[name] if key not in stored_keys]
        if lost:
            problems.append(f"{name}: {len(lost)} raw events belong to players with no player_match row")
        print(f"  {name:<14} player_match {int(rows[name].sum()):>4}   raw events {sum(raw[name].values()):>4}")
    return problems


def check_scores(conn: sqlite3.Connection, raw: dict[str, Counter]) -> list[str]:
    """Return matches whose goals plus own goals differ from the final score."""
    scores = dict(conn.execute("SELECT match_id, home_score + away_score FROM matches").fetchall())
    goals = Counter()
    for (match_id, _), count in raw["goals"].items():
        goals[match_id] += count
    wrong = [m for m, score in scores.items() if goals[m] + raw["own_goals"][m] != score]
    own = sum(raw["own_goals"].values())
    print(f"  final scores {sum(scores.values())} = {sum(goals.values())} goals + {own} own goals"
          f" ({len(scores) - len(wrong)} of {len(scores)} matches agree)")
    return [f"{len(wrong)} matches where goals + own goals differ from the final score"] if wrong else []


def check_season_totals(conn: sqlite3.Connection) -> list[str]:
    """Return players whose season totals differ from their player_match sums."""
    sums = ", ".join(f"SUM(pm.{name}) AS {name}" for name in TOTALS)
    expected = pd.read_sql_query(
        f"SELECT pm.player_id, {sums} FROM player_match AS pm GROUP BY pm.player_id", conn
    ).set_index("player_id")
    season = pd.read_sql_query(f"SELECT player_id, {', '.join(TOTALS)} FROM player_season_p90", conn)
    season = season.set_index("player_id")
    gap = (season - expected.loc[season.index]).abs().to_numpy().max()
    print(f"  player_season_p90: {len(season)} players, largest gap to player_match {gap}")
    return [f"player_season_p90 totals differ from player_match (largest gap {gap})"] if gap else []


def check_display_only(conn: sqlite3.Connection) -> list[str]:
    """Return problems if a display-only total could reach scoring."""
    problems = []
    flags = dict(conn.execute("SELECT metric_name, display_only FROM metric_definitions").fetchall())
    for name in TOTALS:
        if flags.get(name) != 1:
            problems.append(f"{name} is not marked display_only = 1 in metric_definitions")
        if name in ALLOWED_METRICS or name in SEASON_COLUMNS:
            problems.append(f"{name} is in ALLOWED_METRICS or SEASON_COLUMNS")
    percentile_columns = [d[0] for d in conn.execute("SELECT * FROM player_percentiles LIMIT 0").description]
    leaked = [c for c in percentile_columns if any(c.startswith(name) for name in TOTALS)]
    if leaked:
        problems.append(f"player_percentiles has display-only columns: {leaked}")
    scoring = sum(1 for flag in flags.values() if flag == 0)
    print(f"  metric_definitions: {scoring} scoring rows, {len(flags) - scoring} display-only rows")
    return problems


def leaderboard(conn: sqlite3.Connection, column: str) -> pd.DataFrame:
    """Return the top players by a season total over all players, with ties on the last place."""
    table = pd.read_sql_query(
        f"""
        SELECT COALESCE(p.player_nickname, p.player_name) AS player,
               GROUP_CONCAT(DISTINCT t.team_name) AS teams,
               SUM(pm.goals) AS goals, SUM(pm.penalty_goals) AS penalties,
               SUM(pm.assists) AS assists, COUNT(*) AS matches,
               ROUND(SUM(pm.minutes)) AS minutes
        FROM player_match AS pm
        JOIN players AS p ON p.player_id = pm.player_id
        JOIN teams AS t ON t.team_id = pm.team_id
        GROUP BY pm.player_id
        """,
        conn,
    )
    table["club"] = table.pop("teams").map(display_teams)
    table["in pool"] = (table["minutes"] >= POOL_MINUTES).map({True: "yes", False: "no"})
    table = table.sort_values([column, "player"], ascending=[False, True])
    cutoff = table[column].iloc[TOP_N - 1]
    top = table[table[column] >= cutoff].reset_index(drop=True)
    top.index = pd.Index(top[column].rank(method="min", ascending=False).astype(int), name="#")
    order = ["player", "club", "goals", "penalties", "assists", "matches", "minutes", "in pool"]
    return top[order]


def main() -> None:
    pd.set_option("display.width", 200, "display.max_columns", None)
    raw = raw_counts()
    problems = []
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        print("Totals")
        problems += check_player_match(conn, raw)
        problems += check_scores(conn, raw)
        problems += check_season_totals(conn)
        problems += check_display_only(conn)

        print(f"\nTop {TOP_N} scorers (all players; penalties included in goals)")
        print(leaderboard(conn, "goals").to_string())
        print(f"\nTop {TOP_N} assisters (all players)")
        print(leaderboard(conn, "assists").to_string())
    conn.close()

    if problems:
        print("\nProblems:")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)
    print("\nAll goals checks passed.")


if __name__ == "__main__":
    main()

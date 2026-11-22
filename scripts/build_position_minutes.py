"""Write data/position_minutes.csv: every player's minutes per club and position in 2023/24.

The scouting reports describe where a player lined up this season ("mainly a
left center back, regularly a left defensive midfielder"). The database keeps
only one primary position per player and club, so this small file holds the
minutes behind it. It is built from the raw StatsBomb lineups and events with
src.positions.position_minutes, the same corrected stints that give the
minutes in data/scouting.db (stoppage time counted, sendings-off and
substitutions cut), so each player's minutes summed over her positions match
her database minutes (scripts/run_report_check.py checks this, within 3
minutes). The database itself is not changed.

Columns: player_id, team_id, position (StatsBomb position name), minutes
(two decimals). One row per player, club and position with any minutes.

Needs the raw files in data/raw (events.parquet, lineups.parquet; see
src/data_loader.py, which downloads them). Rerun from the project root after
the raw data or the minutes rules change, then commit the CSV:

    python scripts/build_position_minutes.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import EVENTS_PATH, LINEUPS_PATH  # noqa: E402
from src.positions import position_minutes  # noqa: E402

OUT_PATH = PROJECT_ROOT / "data" / "position_minutes.csv"


def main() -> None:
    missing = [path for path in (EVENTS_PATH, LINEUPS_PATH) if not path.exists()]
    if missing:
        sys.exit(f"Missing raw data: {', '.join(str(p) for p in missing)}. Run src/data_loader.py first.")
    table = position_minutes(pd.read_parquet(LINEUPS_PATH), pd.read_parquet(EVENTS_PATH))
    table = table[table["minutes"] > 0].sort_values(["player_id", "team_id", "position"])
    table["minutes"] = table["minutes"].round(2)
    table.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(table)} rows for {table['player_id'].nunique()} players to "
          f"{OUT_PATH.relative_to(PROJECT_ROOT)}.")


if __name__ == "__main__":
    main()

"""A small local watchlist of players, kept in data/watchlist.json.

The file holds a JSON list of player ids in the order they were added. It
survives page reloads (card links reload the page and clear session
state). It is local to this machine and listed in .gitignore.
"""

import csv
import io
import json
import os
from pathlib import Path

WATCHLIST_PATH = Path(__file__).resolve().parents[1] / "data" / "watchlist.json"
CSV_COLUMNS = ("name", "club", "position group", "nationality", "minutes", "matches",
               "strongest area", "weakest area")


def load_watchlist(path: Path | None = None) -> list[int]:
    """Return the watched player ids (empty if the file is missing or unreadable).

    Arguments: path is the watchlist file (default data/watchlist.json).
    """
    path = path or WATCHLIST_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    seen, ids = set(), []
    for item in data:
        if isinstance(item, int) and not isinstance(item, bool) and item not in seen:
            seen.add(item)
            ids.append(item)
    return ids


def save_watchlist(ids: list[int], path: Path | None = None) -> None:
    """Write the watchlist (via a temporary file, so a crash never leaves half a file).

    Arguments: ids are the watched player ids; path is the watchlist file (default
    data/watchlist.json). Returns nothing.
    """
    path = path or WATCHLIST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(ids), encoding="utf-8")
    os.replace(temporary, path)


def toggle_watch(player_id: int, path: Path | None = None) -> bool:
    """Add or remove a player; return True if she is on the watchlist afterwards.

    Arguments: player_id is the player to add or remove; path is the watchlist file (default
    data/watchlist.json).
    """
    ids = load_watchlist(path)
    if player_id in ids:
        ids.remove(player_id)
        save_watchlist(ids, path)
        return False
    save_watchlist([*ids, player_id], path)
    return True


def remove_watch(player_id: int, path: Path | None = None) -> None:
    """Remove a player from the watchlist (no change if she is not on it).

    Arguments: player_id is the player to remove; path is the watchlist file (default
    data/watchlist.json). Returns nothing.
    """
    ids = load_watchlist(path)
    if player_id in ids:
        ids.remove(player_id)
        save_watchlist(ids, path)


def watchlist_csv(rows: list[dict]) -> str:
    """Return the watchlist as CSV text, one row per player, with CSV_COLUMNS as the header.

    Arguments: rows is one dict per player with the CSV_COLUMNS keys.
    """
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(CSV_COLUMNS))
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in CSV_COLUMNS})
    return buffer.getvalue()

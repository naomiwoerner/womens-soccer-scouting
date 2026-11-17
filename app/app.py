"""Entry point of the scouting app. Run from the project root with:

    streamlit run app/app.py

Imports: Streamlit puts the script's own folder (app/) first on sys.path,
not the project root, so `import src...` would fail. The lines below move
the project root to the front of sys.path (even if it is already further
down). Because app/ has an __init__.py and the project root now comes
before app/, `app.shared` resolves to the app/ package, not to this file
(app/app.py), which Python would otherwise find as a module named "app".
"""

import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
sys.path[:] = [PROJECT_ROOT, *(entry for entry in sys.path if entry != PROJECT_ROOT)]
if "app" in sys.modules and not hasattr(sys.modules["app"], "__path__"):
    del sys.modules["app"]  # a module named "app" (this file) cached by an earlier import

import streamlit as st  # noqa: E402

from app.shared import model_status, watchlist_entries  # noqa: E402
from src.player_profile import watchlist_rows  # noqa: E402
from src.theme import apply_theme, section_label  # noqa: E402
from src.watchlist import load_watchlist, remove_watch, watchlist_csv  # noqa: E402

st.set_page_config(page_title="Women's Soccer Scouting", page_icon=":material/sports_soccer:", layout="wide")
apply_theme()

pages = {
    "": [st.Page("views/overview.py", title="Overview", icon=":material/home:")],
    "Scout": [
        st.Page("views/fit_finder.py", title="Fit finder", icon=":material/manage_search:", default=True),
        st.Page("views/player_profile.py", title="Player profiles", icon=":material/person:"),
    ],
    "Explore": [st.Page("views/explore.py", title="Explore the data", icon=":material/bar_chart:")],
    "Info": [st.Page("views/about.py", title="About the data", icon=":material/info:")],
}
navigation = st.navigation(pages)

def sidebar() -> None:
    """Model status, data source and the watchlist.

    Drawn after the page, so a change the page makes while loading (a card's watchlist star)
    already shows here in the same run.
    """
    with st.sidebar:
        has_key, label = model_status()
        if has_key:
            st.caption(f":material/smart_toy: Model: {label}")
        else:
            st.caption(f":material/cloud_off: {label}")
        st.caption("Data: StatsBomb open data, Frauen-Bundesliga 2023/24.")

        st.html(section_label("Watchlist"))
        entries = watchlist_entries(load_watchlist())
        if not entries:
            st.caption("No players yet. Click the star on a player card, or Add to watchlist on her profile.")
        for entry in entries:
            link_column, remove_column = st.columns([5, 1], vertical_alignment="center")
            link_column.page_link("views/player_profile.py", label=entry["name"], icon=":material/star:",
                                  query_params={"player": entry["player_id"]}, help=entry["clubs"])
            remove_column.button(":material/close:", key=f"watch_remove_{entry['player_id']}", on_click=remove_watch,
                                 args=(entry["player_id"],), help=f"Remove {entry['name']}",
                                 type="tertiary")
        if entries:
            st.download_button("Download CSV", watchlist_csv(watchlist_rows(entries)), file_name="watchlist.csv",
                               mime="text/csv", icon=":material/download:", width="stretch")


navigation.run()
sidebar()

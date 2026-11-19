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

from app.shared import apply_watch_link, model_status, watchlist_entries  # noqa: E402
from src.theme import apply_theme  # noqa: E402
from src.watchlist import load_watchlist  # noqa: E402

st.set_page_config(page_title="Women's Soccer Scouting", page_icon=":material/sports_soccer:", layout="wide",
                   initial_sidebar_state="expanded")
apply_theme()
apply_watch_link()  # before the navigation, so "Watchlist (N)" counts a star clicked just now

watched = len(watchlist_entries(load_watchlist()))
pages = {
    "": [st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True)],  # the start page
    "Scout": [
        st.Page("views/fit_finder.py", title="Fit finder", icon=":material/manage_search:"),
        st.Page("views/player_profile.py", title="Player profiles", icon=":material/person:"),
        st.Page("views/watchlist.py", title=f"Watchlist ({watched})" if watched else "Watchlist",
                icon=":material/star:"),
    ],
    "Explore": [st.Page("views/explore.py", title="Explore the data", icon=":material/bar_chart:")],
    "Info": [st.Page("views/about.py", title="About the data", icon=":material/info:")],
}
navigation = st.navigation(pages)

def sidebar() -> None:
    """Offline status (only when no key works) and data source. The active model is named on About the data."""
    with st.sidebar:
        has_key, label = model_status()
        if not has_key:
            st.caption(f":material/cloud_off: {label}")
        st.caption("Data: StatsBomb open data, Frauen-Bundesliga 2023/24.")


navigation.run()
sidebar()

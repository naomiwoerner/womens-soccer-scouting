"""About the data: where the numbers come from, what they mean and how the tool uses them.

Layout only; the texts and numbers come from the shared modules and the database.
"""

import logging

import pandas as pd
import streamlit as st

from app.shared import get_connection, reliability_tiers
from src import llm
from src.eda import HIGH_RELIABILITY, MODERATE_RELIABILITY
from src.fit import DEFAULT_MIN_MINUTES, GROUP_LABELS, OUTFIELD_GROUPS, rank_text
from src.fit_finder import (
    CHANCE_QUALITY_NOTE,
    METRIC_CATEGORIES,
    METRIC_EXAMPLES,
    METRIC_EXPLANATIONS,
    SHORT_METRIC_NAMES,
)
from src.wording import LESS_DEPENDABLE_BADGE, LEVEL_ABOVE, LEVEL_BELOW, LEVEL_MIDDLE

logger = logging.getLogger(__name__)
TIER_LABELS = {
    "high": f"High (from {HIGH_RELIABILITY:.2f})",
    "moderate": f"Moderate ({MODERATE_RELIABILITY:.2f} to {HIGH_RELIABILITY:.2f})",
    "low": f"Lower (below {MODERATE_RELIABILITY:.2f}, marked \"{LESS_DEPENDABLE_BADGE}\")",
}
GOALS_TEXT = ("Goals and assists are shown on the player cards and profiles, but they are not used in the fit score: "
              "over one season they depend a lot on luck. **npxG** is the main measure of goal threat.")
ASSISTS_TEXT = ("Assists follow StatsBomb's definition: the pass that directly sets up the goal-scoring shot, from "
                "the event data.")
RELIABILITY_LINK = "Reliability against minutes in Explore the data →"


def counts() -> dict[str, int]:
    conn = get_connection()
    return {
        "clubs": conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0],
        "players": conn.execute("SELECT COUNT(*) FROM player_season_p90").fetchone()[0],
        "groups": len(OUTFIELD_GROUPS),
    }


def model_line() -> str:
    try:
        provider, model = llm.active_model()
    except llm.LLMError:
        return "No model is configured, so the app uses its offline rules and report template."
    name = "Google Gemini Flash-Lite" if provider == "gemini" and "flash-lite" in model else provider.capitalize()
    if llm.has_api_key():
        return f"Model: {name} (`{model}`). Without an API key, offline rules and a report template take over."
    return (f"Model: {name} (`{model}`). **Offline mode:** no {llm.KEY_NAMES[provider]} is set, so the offline "
            "rules and the report template are in use.")


def render() -> None:
    st.title("About the data", anchor=False)
    n = counts()

    st.header("The data", anchor=False)
    st.markdown(
        f"Event data from **StatsBomb's free open data** for the **Frauen-Bundesliga 2023/24**, the most recent "
        f"season it covers. That is **{n['clubs']} clubs** and **{n['players']} outfield players** with at least "
        f"{DEFAULT_MIN_MINUTES} minutes played, split into **{n['groups']} position groups**: "
        + ", ".join(GROUP_LABELS[g] for g in OUTFIELD_GROUPS) + "."
    )
    st.markdown(
        "Every statistic is **per 90 minutes**, so players with different playing time can be compared. "
        + GOALS_TEXT
    )
    st.markdown(ASSISTS_TEXT)

    st.header("What the metrics mean", anchor=False)
    for category, metrics in METRIC_CATEGORIES.items():
        st.subheader(category, anchor=False)
        for metric in metrics:
            st.markdown(f"**{SHORT_METRIC_NAMES[metric]}**  \n{METRIC_EXPLANATIONS[metric]}")
            if metric in METRIC_EXAMPLES:
                st.caption(METRIC_EXAMPLES[metric])
        if category == "Creating chances":
            st.caption(CHANCE_QUALITY_NOTE)

    st.header("How reliable are the numbers?", anchor=False)
    st.markdown(
        "All numbers correctly describe what happened in 2023/24. But some depend more on luck over a single "
        "season, so they say less about how a player will do next season. For example, a striker's npxG over "
        "10 matches can swing a lot: a couple of good chances more or less changes it noticeably."
    )
    st.markdown(
        "Each metric is rated by how well a player's rank holds up between two different samples of her "
        "matches:"
    )
    tiers = reliability_tiers()
    table = pd.DataFrame(
        [
            {"Reliability": TIER_LABELS[tier],
             "Metrics": ", ".join(SHORT_METRIC_NAMES[m] for ms in METRIC_CATEGORIES.values() for m in ms
                                  if tiers.get(m) == tier)}
            for tier in ("high", "moderate", "low")
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.page_link("views/explore.py", label=RELIABILITY_LINK, query_params={"section": "reliability"})
    st.markdown(
        f"Players need at least **{DEFAULT_MIN_MINUTES} minutes** to be included. That is a trade-off: a higher "
        "minimum would make the numbers more reliable but leave out many players, a lower one the opposite."
    )

    st.header("How ranks and levels work", anchor=False)
    st.markdown(
        f"Ranks compare a player with everyone in her position group who has at least {DEFAULT_MIN_MINUTES} "
        f"minutes: **{rank_text(0, False, 37, 'center backs')}** is the best value, "
        f"**{rank_text(36, False, 37, 'center backs')}** the lowest. Players with the same value share a "
        f"rank, shown as **{rank_text(30, True, 37, 'center backs')}**."
    )
    st.markdown(
        "Levels split the group into thirds by how many players she ranks above:\n"
        f"- **{LEVEL_BELOW}**: fewer than a third\n"
        f"- **{LEVEL_MIDDLE}**: between a third and two thirds\n"
        f"- **{LEVEL_ABOVE}**: more than two thirds"
    )

    st.header("How the AI is used", anchor=False)
    st.markdown(
        "The language model does two things: it turns a scout's written request into a position group and "
        "metric weights, and it writes the scouting report's assessment. Everything else is computed in code: "
        "the ranking, the fit score, the ranks and levels, the key numbers at the top of each report, the "
        "patterns and comparisons it interprets, and the limitations. A fact check compares every report with "
        "the computed facts, and a report that fails is rewritten once or replaced by the standard template."
    )
    st.markdown(model_line())


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("About page failed")
    st.error("Something went wrong on this page. (The details are in the app's log.)")

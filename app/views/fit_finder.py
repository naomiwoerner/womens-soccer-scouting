"""Tactical-Fit Finder: describe a player, adjust the profile, get a shortlist and a report.

Layout only; the decisions live in src/fit_finder.py and src/pitch.py.
"""

import logging

import plotly.graph_objects as go
import streamlit as st

from app.shared import get_connection, model_status, parse, reliability_tiers
from src.fit import (
    ALLOWED_METRICS,
    fit_label,
    GROUP_LABELS,
    MAX_WEIGHTED_METRICS,
    METRIC_NAMES,
    OUTFIELD_GROUPS,
    RequirementError,
    fit_scores,
)
from src.fit_finder import (
    BASIS_CAPTIONS,
    BASIS_MANUAL,
    BASIS_REQUEST,
    EXAMPLE_REQUESTS,
    MINUTES_RANGE,
    MINUTES_STEP,
    REPLACED_MANUAL_CAPTION,
    NEW_METRIC_WEIGHT,
    OFFLINE_PREFIX,
    CHANCE_QUALITY_NOTE,
    EXPLAINER_TITLE,
    LESS_DEPENDABLE_BADGE,
    METRIC_CATEGORIES,
    METRIC_EXAMPLES,
    METRIC_EXPLANATIONS,
    METRICS_LABEL,
    PER_90_CAPTION,
    SHORT_METRIC_NAMES,
    SHORTLIST_SIZE,
    SLIDER_MAX,
    SLIDER_MIN,
    IMPORTANCE_LEVELS,
    breakdown,
    capitalise,
    full_explanation,
    empty_shortlist_message,
    format_teams,
    grounding_badge,
    has_manual_profile,
    pool_caption,
    profile_hint,
    report_basis,
    report_source_label,
    request_for_report,
    requirement_from_controls,
    shortlist_table,
    slider_weights,
    weight_shares,
    write_report,
)
from src.pitch import group_from_selection, pitch_figure
from src.player_profile import PROFILE_HREF
from src.report import SECTION_TITLES, rank_texts
from src.theme import (
    CHART,
    METRIC_GROUP_COLORS,
    SEGMENT_COLORS,
    badges,
    score_html,
    section_label,
    status_badge,
    style_figure,
)

logger = logging.getLogger(__name__)
# Links to a player's profile from the Fit finder. Both open in a new browser tab (st.dataframe
# links always do, and a markdown link does too), so the search, weights, shortlist and report here
# are never touched: the profile runs in its own session.
PROFILE_LINK_NAME = r"#(.+)$"  # the shortlist shows the name after "#" in the link


def profile_url(name: str, player_id: int) -> str:
    """Return the shortlist cell for a player: her profile link, with her name after "#" for display."""
    return f"{PROFILE_HREF}{player_id}#{name}"


def profile_link(name: str, player_id: int) -> str:
    """Return her name as a markdown link to her profile (for the report header)."""
    return f"[{name}]({PROFILE_HREF}{player_id})"


# grounding_badge's colours mapped to the design system's status kinds.
STATUS_KINDS = {"green": "verified", "red": "error"}
state = st.session_state
state.setdefault("parse_id", 0)  # profile 0 is the empty, hand-built one
state.setdefault("profile_source", BASIS_MANUAL)


def _request_search(text: str | None = None) -> None:
    """Button callback: optionally fill the text box, then ask for a search on this run."""
    if text is not None:
        state.request_text = text
    state.search_requested = True


def _start_controls(outcome) -> None:
    """Store a new parse; if it succeeded, replace the profile with its requirement.

    A rejected request leaves the current profile (hand-built or from an
    earlier search) as it is.
    """
    state.outcome = outcome
    if outcome.status != "ok":
        return
    old = state.parse_id
    state.replaced_manual = has_manual_profile(
        state.profile_source, state.get(f"group_{old}"), state.get(f"metrics_{old}", [])
    )
    state.parse_id = old + 1
    state.profile_source = BASIS_REQUEST
    state.parsed = outcome.result.requirement
    state.parsed_text = state.request_text.strip()
    state.pop("report", None)
    requirement = outcome.result.requirement
    pid = state.parse_id
    state[f"group_{pid}"] = requirement["position_group"]
    state[f"min_{pid}"] = requirement["min_minutes"]
    sliders = slider_weights(requirement["weights"])
    state[f"metrics_{pid}"] = list(sliders)
    for metric, value in sliders.items():
        state[f"w_{pid}_{metric}"] = value


def request_section() -> None:
    st.text_area(
        "Describe the player you are looking for",
        key="request_text",
        height=90,
        placeholder="For example: a pressing number 9 who gets plenty of shots away",
    )
    st.button("Find players", type="primary", on_click=_request_search)
    st.caption("Or try an example:")
    columns = st.columns(len(EXAMPLE_REQUESTS))
    for column, (label, example) in zip(columns, EXAMPLE_REQUESTS):
        column.button(label, on_click=_request_search, args=(example,), help=example, width="stretch")

    if state.pop("search_requested", False):
        text = state.get("request_text", "").strip()
        if not text:
            state.pop("outcome", None)
            st.info("Type a short description of the player you need, or pick one of the examples.")
            return
        with st.spinner("Reading the request…"):
            _start_controls(parse(text))


def understood_section(outcome) -> None:
    """Show how the request was understood, or why it was rejected."""
    st.subheader("How the request was understood")
    st.html(badges(status_badge("AI model" if outcome.source == "llm" else "Offline keyword rules")))
    if outcome.fallback_reason:
        st.caption(f"The AI model was not used for this request: {outcome.fallback_reason} Searching again will retry it.")
    if outcome.status == "rejected":
        st.warning(outcome.message, icon=":material/block:")
        return
    notes = [note for note in outcome.result.notes if not note.startswith(OFFLINE_PREFIX)]
    for note in notes:
        st.markdown(f"- {note}")


def pitch_and_group(pid: int) -> str | None:
    key = f"group_{pid}"
    group = state.get(key)
    st.markdown("**Position group** — click a zone on the pitch to switch")
    figure = style_figure(pitch_figure(group))
    figure.update_layout(plot_bgcolor=CHART["pitch_fill"])  # style_figure clears the background; keep the grass
    event = st.plotly_chart(
        figure,
        key=f"pitch_{pid}_{group}",
        on_select="rerun",
        selection_mode="points",
        config={"displayModeBar": False},
        width="stretch",
    )
    clicked = group_from_selection(event)
    if clicked and clicked != group:
        state[key] = clicked
        st.rerun()
    # No index when the value is already in session state (Streamlit warns about both).
    start = {} if key in state else {"index": None}
    return st.selectbox("Position group", OUTFIELD_GROUPS, key=key, placeholder="Pick a position",
                        label_visibility="collapsed", **start)


def metric_explainer() -> None:
    """The "What do these metrics mean?" popover: one tab per category, plain-language explanations."""
    tiers = reliability_tiers()
    with st.popover(EXPLAINER_TITLE, icon=":material/info:", width="stretch"):
        # Each metric gets the pizza chart's group colour as a left accent (light for less dependable).
        st.html("<style>" + "".join(
            f".st-key-explainer_{metric} {{ border-left: 3px solid "
            f"{METRIC_GROUP_COLORS[category]['light' if tiers.get(metric) == 'low' else 'color']}; "
            "padding-left: 10px; }"
            for category, metrics in METRIC_CATEGORIES.items() for metric in metrics) + "</style>")
        for tab, (category, metrics) in zip(st.tabs(list(METRIC_CATEGORIES)), METRIC_CATEGORIES.items()):
            with tab:
                for metric in metrics:
                    tag = f" :gray-badge[{LESS_DEPENDABLE_BADGE}]" if tiers.get(metric) == "low" else ""
                    with st.container(key=f"explainer_{metric}", gap="small"):
                        st.markdown(f"**{SHORT_METRIC_NAMES[metric]}**{tag}  \n{METRIC_EXPLANATIONS[metric]}")
                        if metric in METRIC_EXAMPLES:
                            st.caption(METRIC_EXAMPLES[metric])
                if category == "Creating chances":
                    st.caption(CHANCE_QUALITY_NOTE)


def weight_controls(pid: int) -> tuple[dict[str, int], int]:
    st.markdown("**Relative importance**")
    st.caption("The sliders set ratios between metrics; the percentage next to each slider is its actual "
               "weight in the fit score.")
    with st.expander("What do the levels mean?"):
        st.markdown("\n".join(f"- **{level}** = {meaning}" for level, meaning in IMPORTANCE_LEVELS.items()))
        st.markdown("Only the ratios between metrics matter: setting all metrics to 3 or all to 5 gives the "
                    "same result (equal weight). The percentages are the actual weights.")
    st.caption(PER_90_CAPTION)
    picker_column, explainer_column = st.columns([3, 2], vertical_alignment="bottom")
    metrics = picker_column.multiselect(
        METRICS_LABEL,
        ALLOWED_METRICS,
        key=f"metrics_{pid}",
        max_selections=MAX_WEIGHTED_METRICS,
        format_func=lambda metric: SHORT_METRIC_NAMES[metric],
        help=f"Choose up to {MAX_WEIGHTED_METRICS}. \"{EXPLAINER_TITLE}\" next to this list explains each one.",
    )
    with explainer_column:
        metric_explainer()
    sliders, share_slots = {}, {}
    for metric in metrics:
        key = f"w_{pid}_{metric}"
        if key not in state:
            state[key] = NEW_METRIC_WEIGHT
        slider_column, share_column = st.columns([4, 1], vertical_alignment="bottom")
        sliders[metric] = slider_column.slider(METRIC_NAMES[metric], SLIDER_MIN, SLIDER_MAX, key=key,
                                               help=full_explanation(metric))
        share_slots[metric] = share_column.empty()
    for metric, share in weight_shares(sliders).items():
        share_slots[metric].markdown(f"weight: **{share:.0%}**")
    min_minutes = st.slider("Minimum minutes played", *MINUTES_RANGE, step=MINUTES_STEP, key=f"min_{pid}")
    return sliders, min_minutes


def breakdown_chart(fit_result, ranks: dict[int, dict[str, str]]) -> go.Figure:
    data = breakdown(fit_result, ranks)
    order = [f"{rank}. {player}" for rank, player in data[["rank", "player"]].drop_duplicates().itertuples(index=False)]
    figure = go.Figure()
    for index, metric in enumerate(fit_result.weights):
        rows = data[data["metric"] == metric]
        labels = [f"{r}. {p}" for r, p in zip(rows["rank"], rows["player"])]
        figure.add_trace(
            go.Bar(
                y=labels,
                x=rows["contribution"],
                name=f"{METRIC_NAMES[metric]} ({fit_result.weights[metric]:.0%})",
                orientation="h",
                marker={"color": SEGMENT_COLORS[index % len(SEGMENT_COLORS)], "line": {"color": "white", "width": 2}},
                customdata=rows["rank_phrase"],
                hovertemplate="<b>%{y}</b><br>" + METRIC_NAMES[metric] + ": %{x:.1f} points · %{customdata}<extra></extra>",
            )
        )
    totals = fit_result.table.set_index("player")["fit_score"]
    for label, player in zip(order, fit_result.table["player"]):
        figure.add_annotation(x=totals[player], y=label, text=f"{totals[player]:.1f}", showarrow=False,
                              xanchor="left", xshift=6, font={"size": 12})
    figure.update_layout(
        barmode="stack",
        height=60 + 34 * len(order),
        margin={"l": 8, "r": 40, "t": 40, "b": 30},
        xaxis={"range": [0, 105],
               "title": "Fit score (0–100): each segment = metric weight × share of the group she ranks above",
               "zeroline": False},
        yaxis={"categoryorder": "array", "categoryarray": list(reversed(order)), "automargin": True},
        # Stacked bars reverse the legend by default; "normal" lists it in segment order (left to right).
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "title": None, "traceorder": "normal"},
    )
    return style_figure(figure)


def report_section(conn, fit_result, group: str, sliders: dict[str, int], min_minutes: int) -> None:
    st.subheader("Scouting report")
    table = fit_result.table
    options = {int(row["player_id"]): f"{int(row['rank'])}. {row['player']} ({format_teams(row['team'])})"
               for _, row in table.iterrows()}
    player_id = st.selectbox("Player", list(options), format_func=options.get, key="report_player")
    parsed = state.get("parsed") if state.profile_source == BASIS_REQUEST else None
    request = request_for_report(state.get("parsed_text"), parsed, group, sliders)
    basis = report_basis(parsed, request)
    key = (player_id, group, tuple(sorted(sliders.items())), min_minutes, request)
    has_key, _ = model_status()
    if st.button("Write scouting report", icon=":material/description:"):
        spinner = "Writing the scouting report…" if has_key else "Writing the offline report…"
        with st.spinner(spinner):
            state.report = {
                "key": key,
                "report": write_report(conn, request, fit_result, player_id, has_key, basis=basis),
            }
    saved = state.get("report")
    if not saved or saved["key"] != key:
        if basis in BASIS_CAPTIONS:
            st.caption(BASIS_CAPTIONS[basis])
        return
    report = saved["report"]
    label, color = grounding_badge(report)
    row = table[table["player_id"] == player_id].iloc[0]
    with st.container(border=True, key="panel_report"):
        heading, score = st.container(key="report_head").columns([4, 1], vertical_alignment="top")
        with heading:
            st.html(section_label(f"Scouting report · {GROUP_LABELS[group].capitalize()}"))
            # Her name opens her profile in a new tab, so this report and the shortlist stay as they are.
            st.header(profile_link(row["player"], player_id), anchor=False)
            st.caption(f"{format_teams(row['team'])} · {int(round(row['minutes']))} minutes · "
                       f"{report.fact_sheet['shortlist']['rank_text']}")
            st.html(badges(status_badge(label, STATUS_KINDS.get(color, "neutral")),
                           status_badge(report_source_label(report))))
        with score:
            st.html(score_html(row["fit_score"], fit_label(row["fit_score"]).removesuffix(" fit")))
        for note in report.notes:
            st.caption(note)
        if report.grounding and report.grounding.warnings:
            with st.expander(f"{len(report.grounding.warnings)} fact-check warning(s)"):
                for warning in report.grounding.warnings:
                    st.markdown(f"- {warning}")
        names = list(SECTION_TITLES)
        paired = {"strengths", "weaknesses"} <= set(names)
        for name in names:
            if paired and name == "weaknesses":
                continue
            if paired and name == "strengths":
                left, right = st.columns(2, gap="large")
                for column, key in ((left, "strengths"), (right, "weaknesses")):
                    with column.container(key=f"report_{key}"):
                        report_section_body(key, SECTION_TITLES[key], report.sections[key])
                continue
            report_section_body(name, SECTION_TITLES[name], report.sections[name])


def report_section_body(name: str, title: str, value) -> None:
    """One report section: its heading, then bullets (lists) or a paragraph (text)."""
    st.subheader(title, anchor=False)
    if isinstance(value, list):
        st.markdown("\n".join(f"- {capitalise(item)}" for item in value))
    else:
        st.markdown(capitalise(value))


def render() -> None:
    st.title("Tactical-Fit Finder")
    st.caption("Describe the player you need, or build the profile yourself. The tool ranks the "
               "Frauen-Bundesliga 2023/24 players in that position and can write a fact-checked report.")
    request_section()
    outcome = state.get("outcome")
    if outcome is not None:
        understood_section(outcome)

    pid = state.parse_id
    conn = get_connection()
    st.subheader("Profile")
    if state.profile_source == BASIS_REQUEST and state.get("replaced_manual"):
        st.caption(REPLACED_MANUAL_CAPTION)
    else:
        st.caption("Describe the player above, or build the profile yourself: pick a position and add metrics.")
    left, right = st.columns([2, 3], gap="large")
    with left:
        group = pitch_and_group(pid)
    with right:
        sliders, min_minutes = weight_controls(pid)

    hint = profile_hint(group, sliders)
    if hint:
        st.info(hint, icon=":material/touch_app:")
        return
    try:
        requirement = requirement_from_controls(group, sliders, min_minutes)
    except RequirementError as error:
        st.warning(str(error))
        return
    fit_result = fit_scores(conn, requirement, top_n=SHORTLIST_SIZE)

    st.subheader(f"Shortlist: top {SHORTLIST_SIZE} {GROUP_LABELS[group]}")
    message = empty_shortlist_message(fit_result)
    if message:
        st.info(message)
        return
    st.caption(pool_caption(fit_result))
    table = shortlist_table(fit_result)
    # Each name links to her profile (opens in a new tab; the name is shown, the id is in the link).
    table["Player"] = [profile_url(name, int(pid))
                       for name, pid in zip(fit_result.table["player"], fit_result.table["player_id"])]
    scores = fit_result.table["fit_score"].round(1).to_list()
    table["Fit"] = [fit_label(score) for score in scores]
    table.insert(table.columns.get_loc("Fit") + 1, "Fit score", scores)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "Player": st.column_config.LinkColumn(display_text=PROFILE_LINK_NAME,
                                                  help="Opens her Player Profile in a new tab."),
            "Minutes": st.column_config.NumberColumn(format="%d"),
            "Fit": st.column_config.TextColumn(width="small"),
            "Fit score": st.column_config.ProgressColumn(format="%.1f", min_value=0, max_value=100,
                                                         help="0–100: weighted share of the group she ranks above."),
            "Flag": st.column_config.TextColumn(help="Under 900 minutes played: percentiles could move with more games."),
        },
    )
    st.plotly_chart(breakdown_chart(fit_result, rank_texts(conn, group)), width="stretch",
                    config={"displayModeBar": False})
    st.caption("A segment's maximum is the metric's weight (31% gives at most 31 points), "
               "reached by the best player in the group.")
    report_section(conn, fit_result, group, sliders, min_minutes)


try:
    render()
except Exception:  # st.rerun and st.stop are BaseExceptions, so they pass through
    logger.exception("Tactical-Fit Finder failed")
    st.error("Something went wrong on this page. Try again, or change the request. "
             "(The details are in the app's log.)")

"""Visual theme for the Streamlit app (deep teal design system).

Colors, fonts and most component styles come from `.streamlit/config.toml`.
This module adds what the config cannot do:

* a small CSS layer (button transitions, white panels and inputs, badges,
  headings, hidden table toolbars),
* the sidebar logo,
* HTML badges for fit labels, levels and statuses, and inline notes,
* fixed chart colors for Plotly figures.

Call ``apply_theme()`` once in ``app/app.py`` before ``pg.run()``; it then
applies to every page. See ``docs/design_system.md`` for the rules behind
the values.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from urllib.parse import quote

import streamlit as st

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

COLORS = {
    "primary": "#0E3B43",      # deep teal: navigation, headings, key numbers
    "accent": "#12808A",       # teal: buttons, links, selected states
    "accent_hover": "#0E6B74", # darker on hover (keeps white text readable)
    "background": "#F5F7F6",   # page background
    "surface": "#FFFFFF",      # cards, panels, tables
    "sage": "#E5ECEA",         # secondary panels, table headers
    "text": "#30383B",         # graphite body text
    "text_secondary": "#5F6B6D",
    "border": "#DCE3E1",
    "error": "#B54747",        # errors only, never for player assessments
}

# Fit labels are ordered (Excellent > Strong > Moderate > Limited), so they use
# steps of one color instead of traffic-light colors.
FIT_LABEL_STYLES = {
    "Excellent": {"bg": "#0E3B43", "fg": "#FFFFFF", "border": "#0E3B43"},
    "Strong": {"bg": "#CFE3E2", "fg": "#0E3B43", "border": "#CFE3E2"},
    "Moderate": {"bg": "#E5ECEA", "fg": "#30383B", "border": "#E5ECEA"},
    "Limited": {"bg": "#FFFFFF", "fg": "#5F6B6D", "border": "#DCE3E1"},
}

# Levels compare a player with her position group: this is where green and
# amber belong.
LEVEL_STYLES = {
    "above": {"bg": "#E1F0E6", "fg": "#237447", "border": "#E1F0E6"},
    "middle": {"bg": "#ECEFEE", "fg": "#5F6B6D", "border": "#ECEFEE"},
    "below": {"bg": "#F8EDD9", "fg": "#8E5D14", "border": "#F8EDD9"},
}

STATUS_STYLES = {
    "neutral": {"bg": "#FFFFFF", "fg": "#30383B", "border": "#DCE3E1"},
    "verified": {"bg": "#FFFFFF", "fg": "#0E3B43", "border": "#A3CDCD"},
    "error": {"bg": "#F6E3E3", "fg": "#B54747", "border": "#F6E3E3"},
}

# ---------------------------------------------------------------------------
# Chart colors (Plotly)
# ---------------------------------------------------------------------------

CHART = {
    "primary": "#12808A",      # the selected player, main bars, minutes per matchday
    "primary_light": "#A3CDCD",  # less dependable metrics (lighter slice)
    "dark": "#0E3B43",         # average lines, goal markers
    "comparison": "#C0704A",   # second player in a comparison (terracotta)
    "muted": "#C9D3D1",        # other players in distributions
    "grid": "#EDF1F0",
    "axis_text": "#5F6B6D",
    # Pitch: a deep teal tactics board (src/pitch.py keeps its own copy and a check compares them).
    "pitch_fill": "#0E3B43",
    "pitch_stripe": "#11434C",   # mowing stripes, alternating with pitch_fill
    "pitch_line": "#5E8A90",     # markings
    "pitch_zone": "#2C5C64",     # dashed zone outlines
    "pitch_label": "#B8D6D8",    # unselected zone labels
    "pitch_selected": "#12808A",
    # Correlation heatmaps (Explore the data): negative amber, white at 0, positive teal.
    "diverging_negative": "#8E5D14",
    "diverging_midpoint": "#FFFFFF",
    "diverging_positive": "#12808A",
}

# Breakdown chart segments (up to 6 weighted metrics). Cool teal/slate tones
# that stay distinguishable when stacked; separate segments with white lines.
SEGMENT_COLORS = ["#0E3B43", "#12808A", "#3D6280", "#5FA9AF", "#8FB3C9", "#A9C7C4"]

# Pizza chart and metrics popover: one muted color per metric group, with a
# lighter version for less dependable metrics. Same order as the popover tabs.
METRIC_GROUP_COLORS = {
    "Shooting": {"color": "#3D6280", "light": "#A8B8C6"},          # slate blue
    "Creating chances": {"color": "#C0704A", "light": "#E3BFAE"},  # terracotta
    "Passing": {"color": "#12808A", "light": "#94C6CA"},           # teal
    "Carrying": {"color": "#B7902F", "light": "#DFCDA1"},          # ochre
    "Defending": {"color": "#7A4E7E", "light": "#C3AFC5"},         # plum
}

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

_ASSETS = Path(__file__).resolve().parent.parent / "app" / "assets"

# Material Symbols "info" (outlined) for inline notes. st.html strips <svg> elements, so the icon is
# drawn as a CSS mask (a data URI) on the note's ::before and takes the note's text colour.
_INFO_ICON_PATH = (
    "M11 17h2v-6h-2v6Zm1-8q.425 0 .713-.288T13 8q0-.425-.288-.713T12 7q-.425 0-.713.288T11 8q0 .425.288.713T12 9Zm0 "
    "13q-2.075 0-3.9-.788t-3.175-2.137T2.788 15.9 2 12t.788-3.9 2.137-3.175T8.1 2.788 12 2t3.9.788 3.175 2.137T21.213 "
    "8.1 22 12t-.788 3.9-2.137 3.175-3.175 2.138T12 22Zm0-2q3.35 0 5.675-2.325T20 12t-2.325-5.675T12 4 6.325 6.325 4 "
    "12t2.325 5.675T12 20Z"
)
_INFO_ICON_URI = "data:image/svg+xml," + quote(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{_INFO_ICON_PATH}"/></svg>')
# Material Symbols "arrow_upward" / "arrow_downward" for level badges (level_badge(..., icon=)),
# also drawn as CSS masks for the same reason.
_ARROW_PATHS = {
    "up": "M11 20V7.825l-5.6 5.6L4 12l8-8 8 8-1.4 1.425-5.6-5.6V20h-2Z",
    "down": "M11 4v12.175l-5.6-5.6L4 12l8 8 8-8-1.4-1.425-5.6 5.6V4h-2Z",
}
_ARROW_URIS = {name: "data:image/svg+xml," + quote(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{path}"/></svg>')
    for name, path in _ARROW_PATHS.items()}

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

_CSS = f"""
<style>
/* Headings: deep teal, slightly tighter tracking */
[data-testid="stMain"] :is(h1, h2, h3) {{ color: {COLORS["primary"]} !important; letter-spacing: -0.01em; }}

/* Aligned digits for metrics and HTML tables */
[data-testid="stMetricValue"], table, .tf-num {{ font-variant-numeric: tabular-nums; }}
[data-testid="stMetricValue"] {{ color: {COLORS["primary"]}; }}
[data-testid="stMetricLabel"] {{ color: {COLORS["text_secondary"]}; }}

/* Buttons: one height, one weight, smooth color change on hover only */
[data-testid^="stBaseButton-"] {{
    min-height: 38px;
    font-weight: 500;
    transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease;
}}
[data-testid="stBaseButton-primary"]:hover {{
    background-color: {COLORS["accent_hover"]};
    border-color: {COLORS["accent_hover"]};
}}
[data-testid="stBaseButton-secondary"] {{ background-color: {COLORS["surface"]}; }}
[data-testid="stBaseButton-secondary"]:hover {{
    border-color: {COLORS["accent"]};
    color: {COLORS["primary"]};
}}

/* White panels: st.container(border=True, key="panel_...") */
[class*="st-key-panel"] {{
    background: {COLORS["surface"]};
    border-color: {COLORS["border"]} !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 2px rgba(14, 59, 67, 0.06);
}}

/* Inputs: white with a 1 px border (the config's sage secondaryBackgroundColor is for panels, not inputs).
   Selectbox, multiselect, text input, text area and number input (Streamlit 1.67 test ids), also in dialogs. */
:is([data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
    [data-testid="stNumberInputContainer"], :is([data-testid="stSelectbox"], [data-testid="stMultiSelect"]) [role="group"]) {{
    background-color: {COLORS["surface"]} !important;
    border: 1px solid {COLORS["border"]} !important;
}}
:is([data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
    [data-testid="stNumberInputContainer"], :is([data-testid="stSelectbox"], [data-testid="stMultiSelect"]) [role="group"]):focus-within {{
    border-color: {COLORS["accent"]} !important;
}}
/* The club filter popover on Player profiles sits in a row with selectboxes: same white field, also when
   disabled (no position group yet; Streamlit makes it transparent), same height and corners. */
.st-key-club_filter [data-testid="stPopoverButton"] {{
    background-color: {COLORS["surface"]} !important;
    border: 1px solid {COLORS["border"]} !important;
    min-height: 2.5rem; border-radius: 0.5rem;
}}
.st-key-club_filter [data-testid="stPopoverButton"]:not(:disabled):is(:hover, :focus-visible) {{
    border-color: {COLORS["accent"]} !important;
}}
[data-testid="stNumberInputContainer"] :is(input, button) {{ background-color: {COLORS["surface"]}; }}
[data-testid="stNumberInputContainer"] button:hover {{ background-color: {COLORS["accent"]}; color: #FFFFFF; }}

/* Main area: about 2rem at the sides (Streamlit's wide layout leaves about 5rem), so two-column views
   such as the Fit finder have room for their tables */
[data-testid="stMainBlockContainer"] {{ padding-left: 2rem; padding-right: 2rem; }}

/* Multiselect chips wrap onto new lines instead of scrolling sideways (a cut-off chip read "d goals)") */
[data-testid="stMultiSelect"] div:has(> [role="group"]),
[data-testid="stMultiSelect"] [role="group"] {{ height: auto !important; max-height: none !important; min-height: 2.5rem; }}
[data-testid="stMultiSelectTagsContainer"] {{
    flex-wrap: wrap; overflow: visible !important; height: auto !important; row-gap: 4px;
    padding-top: 4px; padding-bottom: 4px;
}}
[data-testid="stMultiSelectTagsContainer"] [data-tag] {{ max-width: 100%; }}

/* Fit finder example requests: small, light tertiary buttons in one wrapping row */
.st-key-examples [data-testid="stBaseButton-tertiary"] {{
    min-height: 0; padding: 2px 8px; border-radius: 999px; font-size: 0.875rem;
    color: {COLORS["accent_hover"]}; border: 1px solid {COLORS["border"]}; background: {COLORS["surface"]};
}}
.st-key-examples [data-testid="stBaseButton-tertiary"]:hover {{ border-color: {COLORS["accent"]}; color: {COLORS["primary"]}; }}

/* Shortlist table (src/fit_finder.shortlist_html): fixed widths for the short columns, Player and Team
   share the rest and end in "…" only when they run out of room; sage header, hairlines, row hover */
.tf-table-wrap {{
    border: 1px solid {COLORS["border"]}; border-radius: 12px; overflow: hidden; background: {COLORS["surface"]};
}}
.tf-shortlist {{
    width: 100%; table-layout: fixed; border-collapse: collapse; font-size: 0.93rem; color: {COLORS["text"]};
    font-variant-numeric: tabular-nums;
}}
.tf-shortlist th {{
    background: {COLORS["sage"]}; font-weight: 500; text-align: left; padding: 8px 10px;
    border-bottom: 1px solid {COLORS["border"]}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
.tf-shortlist th[title] {{ cursor: help; }}
.tf-shortlist td {{
    padding: 6px 10px; border-bottom: 1px solid {COLORS["border"]}; height: 34px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; vertical-align: middle;
}}
.tf-shortlist tbody tr:last-child td {{ border-bottom: none; }}
.tf-shortlist tbody tr:hover td {{ background: {COLORS["background"]}; }}
.tf-shortlist .tf-num {{ text-align: right; }}
.tf-shortlist td a {{ color: {COLORS["accent_hover"]}; text-decoration: none; }}
.tf-shortlist td a:hover {{ text-decoration: underline; }}
.tf-shortlist td[data-col="Flag"] {{ color: {COLORS["text_secondary"]}; font-size: 0.85rem; }}
.tf-shortlist td[data-col="Fit"] {{ padding-left: 8px; padding-right: 8px; }}  /* "Moderate fit" fits at 1280 px */
.tf-shortlist :is(th, td)[data-col="Rank"] {{ padding-left: 4px; padding-right: 8px; }}  /* "Rank" fits at 1280 px */
.tf-shortlist td[data-col="Watch"] {{ text-align: center; padding-left: 4px; padding-right: 0; overflow: visible; }}
/* Compact lists (Overview watchlist): the name with the club on a smaller second line; the cell wraps
   instead of cutting either off */
.tf-shortlist td.tf-stack {{ white-space: normal; overflow-wrap: anywhere; line-height: 1.3; padding-top: 7px; padding-bottom: 7px; }}
.tf-stack-sub {{ display: block; font-size: 0.8rem; color: {COLORS["text_secondary"]}; }}
/* Watchlist star (a real button): ★ teal when she is watched, ☆ grey otherwise */
.tf-star {{
    background: none; border: 0; padding: 2px 4px; margin: 0; cursor: pointer; line-height: 1;
    font-size: 1.1rem; color: {COLORS["text_secondary"]}; border-radius: 4px;
}}
.tf-star.is-on {{ color: {COLORS["accent"]}; }}
.tf-star:hover {{ color: {COLORS["accent_hover"]}; }}
.tf-star:focus-visible {{ outline: 2px solid {COLORS["accent"]}; outline-offset: 1px; }}
.tf-bar {{ display: flex; align-items: center; gap: 8px; }}
.tf-bar-track {{ flex: 1 1 auto; height: 6px; border-radius: 3px; background: {COLORS["sage"]}; overflow: hidden; }}
.tf-bar-fill {{ display: block; height: 100%; background: {COLORS["accent"]}; border-radius: 3px; }}
.tf-bar-value {{ flex: 0 0 auto; min-width: 2.6em; text-align: right; }}

/* Fit finder: compact "how the request was understood" and one-row weight sliders */
.st-key-understood [data-testid="stMarkdownContainer"] li,
.st-key-understood [data-testid="stMarkdownContainer"] p {{ font-size: 0.9rem; margin-bottom: 0; }}
.tf-weight {{ text-align: right; font-weight: 600; color: {COLORS["primary"]}; font-variant-numeric: tabular-nums; }}

/* Rank pill ("#2 / 23"): neutral, white with a thin border, tabular numbers; bold for the better rank */
.tf-pill {{
    display: inline-block; padding: 1px 8px; border-radius: 999px; border: 1px solid {COLORS["border"]};
    background: {COLORS["surface"]}; color: {COLORS["text"]}; font-size: 0.8rem; line-height: 1.4;
    font-variant-numeric: tabular-nums; white-space: nowrap; vertical-align: middle;
}}
.tf-pill.is-strong {{ font-weight: 700; color: {COLORS["primary"]}; border-color: {COLORS["text_secondary"]}; }}
/* A metric's group-colour dot; a less dependable metric's name has a tooltip (title), shown by the cursor */
.tf-dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; vertical-align: 1px; }}
.tf-metric-name[title] {{ cursor: help; }}
/* Report key numbers: one compact row of pills (group-colour dot, name, value, rank pill) */
.tf-keynums {{ display: flex; flex-wrap: wrap; gap: 6px 8px; align-items: center; margin: 4px 0 8px; }}
.tf-keynum {{
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 4px 3px 10px; border-radius: 999px;
    border: 1px solid {COLORS["border"]}; background: {COLORS["surface"]}; font-size: 0.82rem;
    font-variant-numeric: tabular-nums; white-space: nowrap;
}}
.tf-keynum .tf-dot {{ margin-right: 0; }}
.tf-keynum-value {{ font-weight: 600; color: {COLORS["primary"]}; }}
.tf-keynums-weak {{ display: inline-flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; }}
.tf-keynums-label {{ font-size: 0.78rem; color: {COLORS["text_secondary"]}; margin-left: 4px; }}
/* KPI row on the Player profile: the small line under a number ("0 penalties", a rank pill) */
.tf-kpi-sub {{ margin-top: -6px; font-size: 0.8rem; color: {COLORS["text_secondary"]}; }}

/* Player profile, Overview: pizza and metric table in one wrapping row. They sit side by side only
   where both fit (pizza at least 620 px, so it never shrinks; the table at its full width), otherwise
   the table wraps under the pizza. */
/* The flex items are the (unkeyed) layout wrappers around the keyed blocks, hence :has(). */
.st-key-overview_row > [data-testid="stLayoutWrapper"]:has(> .st-key-overview_pizza) {{
    flex: 1 1 620px !important; min-width: 620px;
}}
.st-key-overview_row > [data-testid="stLayoutWrapper"]:has(> .st-key-overview_table) {{
    flex: 1 1 820px !important; min-width: min(820px, 100%);  /* the table's full width (longest row) */
}}
.st-key-overview_pizza, .st-key-overview_table {{ width: 100%; }}

/* Metric table (Overview) and head-to-head (Compare): HTML tables, all 14 rows, centred at most 820 px */
.tf-metrics-wrap, .tf-h2h-wrap {{ max-width: 820px; margin: 0 auto; }}
.tf-metrics {{
    width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.9rem; color: {COLORS["text"]};
    border: 1px solid {COLORS["border"]}; border-radius: 12px; overflow: hidden; background: {COLORS["surface"]};
    font-variant-numeric: tabular-nums;
}}
.tf-metrics th {{
    background: {COLORS["sage"]}; font-weight: 500; text-align: left; padding: 8px 12px;
    border-bottom: 1px solid {COLORS["border"]}; white-space: nowrap;
}}
.tf-metrics td {{ padding: 6px 12px; border-bottom: 1px solid {COLORS["border"]}; white-space: nowrap; }}
.tf-metrics tbody tr:last-child td {{ border-bottom: none; }}
.tf-metrics .tf-num {{ text-align: right; }}
/* Explore the data: small HTML tables whose text cells wrap (src/explore.table_html) */
.tf-explore {{
    width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.9rem; color: {COLORS["text"]};
    border: 1px solid {COLORS["border"]}; border-radius: 12px; overflow: hidden; background: {COLORS["surface"]};
    font-variant-numeric: tabular-nums;
}}
.tf-explore th {{
    background: {COLORS["sage"]}; font-weight: 500; text-align: left; padding: 8px 12px;
    border-bottom: 1px solid {COLORS["border"]}; vertical-align: bottom;
}}
.tf-explore td {{ padding: 7px 12px; border-bottom: 1px solid {COLORS["border"]}; vertical-align: top; line-height: 1.4; }}
.tf-explore tbody tr:last-child td {{ border-bottom: none; }}
.tf-explore .tf-num {{ text-align: right; white-space: nowrap; }}
.tf-explore .tf-sub {{ color: {COLORS["text_secondary"]}; }}
.tf-explore .tf-block {{ display: block; font-size: 0.84rem; margin-top: 2px; }}
.tf-explore th.tf-num {{ white-space: normal; }}
.tf-h2h {{ width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 0.9rem; color: {COLORS["text"]};
           font-variant-numeric: tabular-nums; }}
.tf-h2h col.v {{ width: 150px; }}
.tf-h2h col.m {{ width: 270px; }}
.tf-h2h th {{ font-family: Manrope, {FONT_FAMILY}; font-weight: 700; font-size: 0.95rem; padding: 4px 6px 8px;
              border-bottom: 1px solid {COLORS["border"]}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.tf-h2h th.a {{ text-align: left; }}
.tf-h2h th.b {{ text-align: right; }}
.tf-h2h td {{ padding: 6px 6px; border-bottom: 1px solid {COLORS["border"]}; white-space: nowrap; }}
.tf-h2h tbody tr:last-child td {{ border-bottom: none; }}
.tf-h2h-val {{ display: table-cell; }}
.tf-h2h-val.a {{ text-align: left; }}
.tf-h2h-val.b {{ text-align: right; }}
.tf-h2h-value {{ display: inline-block; min-width: 3.4em; }}
.tf-h2h-val.a .tf-h2h-value {{ margin-right: 6px; }}
.tf-h2h-val.b .tf-h2h-value {{ margin-left: 6px; text-align: right; }}
.tf-h2h-val.is-better .tf-h2h-value {{ font-weight: 700; color: {COLORS["primary"]}; }}
/* min-width: a 3 px stub, so a player who ranks last (share 0) does not look like missing data */
.tf-h2h-bar span {{ display: block; height: 8px; border-radius: 4px; min-width: 3px; }}
.tf-h2h-bar.a span {{ margin-left: auto; }}
.tf-h2h-metric {{ text-align: center; overflow: hidden; text-overflow: ellipsis; }}

/* Report strengths / weaknesses: side by side while each gets about 320 px, stacked below that */
.st-key-report_pair [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; row-gap: 8px; }}
.st-key-report_pair [data-testid="stColumn"] {{ flex: 1 1 320px !important; min-width: 320px !important; width: auto !important; }}

/* Dataframe toolbar (search, download, fullscreen): hidden in analytical views,
   kept only on the Explore the data table (key="explore_table"). */
[data-testid="stElementContainer"]:not(.st-key-explore_table):has([data-testid="stDataFrame"])
    [data-testid="stElementToolbar"] {{ display: none; }}

/* Inline note (see note() below): replaces st.info boxes */
.tf-note {{
    display: flex; align-items: flex-start; gap: 8px; margin: 2px 0;
    color: {COLORS["text_secondary"]}; font-size: 0.9rem; line-height: 1.45;
}}
.tf-note::before {{
    content: ""; flex: 0 0 16px; width: 16px; height: 16px; margin-top: 2px; background-color: currentColor;
    -webkit-mask: url("{_INFO_ICON_URI}") center / contain no-repeat;
    mask: url("{_INFO_ICON_URI}") center / contain no-repeat;
}}
.tf-note-panel {{
    background: {COLORS["sage"]}; border-left: 3px solid {COLORS["accent"]};
    border-radius: 0 8px 8px 0; padding: 10px 14px; color: {COLORS["text"]};
}}
.tf-note-panel::before {{ background-color: {COLORS["accent"]}; }}

/* Buttons in the dark sidebar: outlined on the sidebar colour */
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{
    background-color: transparent; color: #E3EDEC; border-color: #24565F;
}}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {{
    background-color: #174A53; border-color: #5FC1C9; color: #FFFFFF;
}}

/* Sidebar navigation section headers */
[data-testid="stNavSectionHeader"] {{
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.72rem;
    color: #8FB3B6;
}}

/* Badges (see badge() below) */
.tf-badge {{
    display: inline-flex; align-items: center; gap: 4px;
    font-size: 0.78rem; font-weight: 500; line-height: 1.2;
    padding: 3px 9px; border-radius: 999px; border: 1px solid transparent;
    white-space: nowrap; vertical-align: middle;
}}
.tf-badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
/* Arrow icon inside a level badge (level_badge(..., icon="up"/"down")); takes the badge's text colour */
.tf-icon {{ flex: 0 0 auto; width: 13px; height: 13px; background-color: currentColor; }}
.tf-icon-up {{ -webkit-mask: url("{_ARROW_URIS["up"]}") center / contain no-repeat;
               mask: url("{_ARROW_URIS["up"]}") center / contain no-repeat; }}
.tf-icon-down {{ -webkit-mask: url("{_ARROW_URIS["down"]}") center / contain no-repeat;
                 mask: url("{_ARROW_URIS["down"]}") center / contain no-repeat; }}
.tf-muted {{ color: {COLORS["text_secondary"]}; font-size: 0.85rem; }}

/* Small uppercase section label (sidebar watchlist, dashboard panels, report eyebrow) */
.tf-label {{
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
    color: {COLORS["text_secondary"]}; margin: 0 0 2px;
}}
[data-testid="stSidebar"] .tf-label {{ color: #8FB3B6; margin-top: 8px; }}

/* Dossier header on the Player Profile: position chip, facts, minutes bar (src/player_profile.py
   dossier_card_html). Chip and bar fill: deep teal, or terracotta on the comparison card. */
.tf-dossier {{ display: flex; align-items: flex-start; gap: 16px; }}
.tf-chip {{
    flex: 0 0 auto; min-width: 48px; height: 48px; padding: 0 8px; box-sizing: border-box; border-radius: 10px;
    display: flex; align-items: center; justify-content: center; background: {COLORS["primary"]}; color: #FFFFFF;
    font-family: Manrope, {FONT_FAMILY}; font-weight: 700; font-size: 1.05rem; letter-spacing: 0.04em;
}}
/* Small chip for table rows (Overview watchlist, src/overview.py): same colours and font, 26 px high */
.tf-chip.is-small {{
    display: inline-flex; min-width: 34px; height: 26px; padding: 0 6px; border-radius: 6px; font-size: 0.75rem;
    vertical-align: middle;
}}

/* Overview band (app/views/overview.py, key overview_band): deep teal, full width, 12 px corners, no
   gradient. League label and model status on top, the page title in white, the meta line, the request
   form (white input, the page's one primary button). */
.st-key-overview_band {{
    background: {COLORS["primary"]}; border-radius: 12px; padding: 20px 28px 22px; gap: 8px;
}}
[data-testid="stMain"] .st-key-overview_band h1 {{
    color: #FFFFFF !important; font-family: Manrope, {FONT_FAMILY}; padding: 0; margin: 0; line-height: 1.25;
}}
/* Streamlit pulls the heading's wrapper up by 15 px to offset the h1 padding removed above */
.st-key-overview_band [data-testid="stHeading"] > div {{ margin-bottom: 0 !important; }}
.st-key-overview_band [data-testid="stCaptionContainer"],
.st-key-overview_band [data-testid="stCaptionContainer"] p {{ color: #9FCFD3; }}
.st-key-overview_band [data-testid="stForm"] {{ padding: 0; border: none; }}
.tf-band-top {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
.tf-band-label {{ font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; color: #9FCFD3; }}
.tf-band-status {{
    font-size: 0.78rem; line-height: 1.2; padding: 3px 10px; border-radius: 999px; white-space: nowrap;
    color: #9FCFD3; border: 1px solid #2C5C64;
}}
.tf-band-status.is-online {{ color: #FFFFFF; border-color: {COLORS["accent"]}; }}

/* Overview scouting briefs (src/overview.py brief_cards_html): a 2 x 2 grid of white cards; the whole
   card is a button and reacts like the player cards (teal border, soft shadow, 3 px lift). */
.tf-briefs {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; padding: 4px 0 6px; }}
@media (max-width: 640px) {{ .tf-briefs {{ grid-template-columns: 1fr; }} }}
.tf-brief {{
    display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; width: 100%;
    padding: 14px 14px 14px 16px; text-align: left; font: inherit; color: {COLORS["text"]}; cursor: pointer;
    background: {COLORS["surface"]}; border: 1px solid {COLORS["border"]}; border-radius: 12px;
    transition: transform 120ms ease, box-shadow 120ms ease, border-color 120ms ease;
}}
.tf-brief:hover {{ transform: translateY(-3px); border-color: {COLORS["accent"]}; box-shadow: 0 5px 14px rgba(14, 59, 67, 0.12); }}
.tf-brief:focus-visible {{ outline: 2px solid {COLORS["accent"]}; outline-offset: 2px; }}
.tf-brief-text {{ display: flex; flex-direction: column; gap: 10px; min-width: 0; }}
.tf-brief-head {{ display: flex; align-items: center; gap: 10px; }}
.tf-brief-title {{ font-family: Manrope, {FONT_FAMILY}; font-weight: 700; font-size: 15px; color: {COLORS["primary"]};
                   line-height: 1.3; }}
.tf-brief-metrics {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 4px;
                     font-size: 0.85rem; }}
.tf-brief-metrics li {{ margin: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.tf-mini-pitch {{ flex: 0 0 auto; border-radius: 4px; }}

/* Overview season leaders (src/overview.py leader_tiles_html): three white tiles, the value large */
.tf-leaders {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; padding: 4px 0 6px; }}
.tf-leader {{
    display: flex; flex-direction: column; gap: 2px; padding: 14px 16px; background: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]}; border-radius: 12px; min-width: 0;
}}
.tf-leader-label {{ font-size: 0.8rem; color: {COLORS["text_secondary"]}; }}
.tf-leader-value {{ font-family: Manrope, {FONT_FAMILY}; font-weight: 700; font-size: 28px; line-height: 1.2;
                    color: {COLORS["primary"]}; font-variant-numeric: tabular-nums; margin: 2px 0 4px; }}
.tf-leader-tied {{ font-family: {FONT_FAMILY}; font-weight: 400; font-size: 0.8rem; color: {COLORS["text_secondary"]};
                   margin-left: 8px; }}
.tf-leader-name {{ color: {COLORS["accent_hover"]} !important; text-decoration: none; font-weight: 500;
                   overflow-wrap: anywhere; }}
.tf-leader-name:hover {{ text-decoration: underline; }}
.tf-leader-club {{ font-size: 0.8rem; color: {COLORS["text_secondary"]}; }}
.tf-dossier-body {{ flex: 1 1 auto; min-width: 0; }}
.tf-facts {{ display: flex; flex-wrap: wrap; gap: 4px 20px; margin-top: 2px; }}
.tf-fact {{ font-size: 0.9rem; color: {COLORS["text"]}; }}
.tf-fact span {{ display: block; font-size: 0.7rem; letter-spacing: 0.05em; text-transform: uppercase;
                 color: {COLORS["text_secondary"]}; }}
.tf-mins {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px; margin-top: 12px;
            font-size: 0.85rem; font-variant-numeric: tabular-nums; }}
.tf-mins-track {{ flex: 1 1 160px; min-width: 100px; max-width: 260px; height: 6px; border-radius: 3px; background: {COLORS["sage"]};
                  overflow: hidden; }}
.tf-mins-fill {{ height: 100%; border-radius: 3px; background: {COLORS["primary"]}; }}
/* The two labels wrap together, under the bar, only when the bar has shrunk to its minimum */
.tf-mins-text {{ display: inline-flex; gap: 12px; white-space: nowrap; }}
.tf-mins-pct {{ color: {COLORS["text"]}; font-weight: 600; }}
.tf-mins-matches {{ color: {COLORS["text_secondary"]}; }}
.tf-mins-note {{ margin-top: 4px; font-size: 0.78rem; color: {COLORS["text_secondary"]}; }}
/* Compare view with a second player: two equal dossier cards side by side, stacked below 900 px.
   At half width the facts wrap onto a second line (.tf-facts wraps); the text keeps its size. */
.st-key-profile_headers {{ flex-wrap: nowrap; align-items: stretch; }}
.st-key-profile_headers > * {{ flex: 1 1 0 !important; min-width: 0; }}
.st-key-profile_headers [class*="st-key-panel_dossier"] {{ height: 100%; }}
/* The star keeps its full label ("★ Watching") at half width: its column sizes to the button. */
.st-key-profile_headers [data-testid="stColumn"]:last-child {{ flex: 0 0 auto !important; width: auto !important; min-width: 7.5rem; }}
.st-key-profile_headers [data-testid="stColumn"]:first-child {{ flex: 1 1 0 !important; min-width: 0; }}
@media (max-width: 900px) {{
    .st-key-profile_headers {{ flex-direction: column; }}
    .st-key-profile_headers > * {{ flex: 1 1 auto !important; width: 100%; }}
}}

/* Scouting report as a document: calm reading width, ruled section headings */
.st-key-panel_report {{ padding: 8px 12px; }}
.st-key-panel_report [data-testid="stMarkdownContainer"] p,
.st-key-panel_report [data-testid="stMarkdownContainer"] li {{ line-height: 1.6; max-width: 78ch; }}
.st-key-panel_report h3 {{
    font-size: 0.95rem !important; padding-top: 14px !important; margin-top: 4px;
    border-top: 1px solid {COLORS["border"]};
}}
.st-key-report_strengths h3, .st-key-report_weaknesses h3 {{ border-top: none; padding-top: 4px !important; }}
.st-key-report_strengths {{ border-left: 3px solid #237447; padding-left: 14px; }}
.st-key-report_weaknesses {{ border-left: 3px solid #8E5D14; padding-left: 14px; }}

/* Report header score: large deep-teal number, small "/ 100", fit badge underneath */
.tf-score {{ display: flex; flex-direction: column; align-items: flex-end; gap: 8px; padding-top: 6px; }}
.tf-score-line {{ display: flex; align-items: baseline; gap: 4px; white-space: nowrap; }}
.tf-score-num {{
    font-family: Manrope, {FONT_FAMILY}; font-size: 2.75rem; font-weight: 700; line-height: 1;
    color: {COLORS["primary"]}; font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
}}
.tf-score-max {{ font-size: 0.95rem; color: {COLORS["text_secondary"]}; }}
.st-key-panel_report h2 a {{ color: inherit; text-decoration: none; }}
.st-key-panel_report h2 a:hover {{ color: {COLORS["accent"]}; text-decoration: underline; }}

/* Printing (e.g. a scouting report): no sidebar, toolbar or widgets */
@media print {{
    /* Keep badge and score colours, and the report header's two columns side by side */
    .tf-badge, .tf-score {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .st-key-report_head [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap !important; }}
    .st-key-report_head [data-testid="stColumn"] {{ min-width: 0 !important; }}
    [data-testid="stSidebar"], [data-testid="stHeader"], [data-testid="stToolbar"],
    [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {{ display: none !important; }}
    [class*="st-key-panel"] {{ box-shadow: none; break-inside: avoid; }}
}}
</style>
"""


def apply_theme() -> None:
    """Inject the CSS layer and the sidebar logo. Call once per run in app.py."""
    st.html(_CSS)
    logo = _ASSETS / "logo.svg"
    icon = _ASSETS / "logo_icon.svg"
    if logo.exists():
        st.logo(str(logo), icon_image=str(icon) if icon.exists() else None, size="large")


# ---------------------------------------------------------------------------
# Badges
# ---------------------------------------------------------------------------

def _badge_html(text: str, style: dict, prefix: str = "", title: str | None = None) -> str:
    tooltip = f' title="{escape(title)}"' if title else ""
    return (
        f'<span class="tf-badge" style="background:{style["bg"]};color:{style["fg"]};'
        f'border-color:{style["border"]}"{tooltip}>{prefix}{escape(text)}</span>'
    )


def fit_badge(label: str, score: float | None = None) -> str:
    """Badge for a fit label, e.g. fit_badge("Strong", 75.3) -> 'Strong fit · 75.3'.

    Arguments: label is the fit label ("Excellent", "Strong", "Moderate" or "Limited") and score the
    fit score to add, if any. Returns the badge as HTML.
    """
    style = FIT_LABEL_STYLES.get(label, STATUS_STYLES["neutral"])
    text = f"{label} fit" if score is None else f"{label} fit · {score:.1f}"
    return _badge_html(text, style)


def level_badge(level: str, text: str, icon: str | None = None) -> str:
    """Badge for a level vs. the group: level is 'above', 'middle' or 'below'.

    icon "up" or "down" adds a small Material arrow before the text (e.g. a card's strongest and
    weakest area).
    """
    prefix = f'<span class="tf-icon tf-icon-{icon}" aria-hidden="true"></span>' if icon in _ARROW_PATHS else ""
    return _badge_html(text, LEVEL_STYLES.get(level, STATUS_STYLES["neutral"]), prefix)


def status_badge(text: str, kind: str = "neutral", title: str | None = None) -> str:
    """Badge for statuses: 'neutral', 'verified' (adds a check mark) or 'error'; title is a hover tooltip.

    Arguments: text is the badge text, kind one of the three styles, and title the optional tooltip.
    Returns the badge as HTML.
    """
    prefix = "✓ " if kind == "verified" else ""
    return _badge_html(text, STATUS_STYLES.get(kind, STATUS_STYLES["neutral"]), prefix, title)


def note_html(text: str, panel: bool = False) -> str:
    """Return an inline note: info icon and secondary text, no fill (or, with panel=True, a sage panel with a
    3 px teal left border). Plain text only; it is escaped."""
    css_class = "tf-note tf-note-panel" if panel else "tf-note"
    return f'<div class="{css_class}"><span>{escape(text)}</span></div>'


def note(text: str, panel: bool = False) -> None:
    """Show an inline note in place of st.info (hints, empty states). Keep st.error/st.warning for real errors.

    Arguments: text is the note (plain text; it is escaped); panel set to True shows it in a sage
    panel with a teal left border instead of as a plain line. Returns nothing.
    """
    st.html(note_html(text, panel))


def rank_pill(text: str, strong: bool = False) -> str:
    """Pill for a rank within the position group, e.g. rank_pill("#2 / 23"); strong=True makes it bold
    (the better of two ranks). The text comes from src/player_profile.pill_rank."""
    return f'<span class="tf-pill{" is-strong" if strong else ""}">{escape(text)}</span>'


def section_label(text: str) -> str:
    """Small uppercase label for a section or panel; render with st.html(...).

    Arguments: text is the label text. Returns it as HTML.
    """
    return f'<div class="tf-label">{escape(text)}</div>'


def score_html(score: float, label: str) -> str:
    """Return the report header's score block: a large score with one decimal, "/ 100", and the fit badge.

    label is a FIT_LABEL_STYLES key ("Strong"); the score is shown only here, not in the badge.
    """
    return (f'<div class="tf-score"><div class="tf-score-line"><span class="tf-score-num">{float(score):.1f}</span>'
            f'<span class="tf-score-max">/ 100</span></div>{fit_badge(label)}</div>')


def badges(*items: str) -> str:
    """Wrap several badge strings in one row; render with st.html(...)."""
    return f'<div class="tf-badges">{"".join(items)}</div>'


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------

def style_figure(fig):
    """Apply shared fonts, gridlines and hover style to a Plotly figure.

    Use with st.plotly_chart(fig, theme="streamlit") or theme=None; explicit
    colors set on traces are kept either way.
    """
    fig.update_layout(
        font=dict(family=FONT_FAMILY, color=COLORS["text"], size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=COLORS["border"],
            font=dict(family=FONT_FAMILY, color=COLORS["text"], size=12),
        ),
        legend=dict(font=dict(color=COLORS["text_secondary"])),
    )
    fig.update_xaxes(gridcolor=CHART["grid"], zerolinecolor=CHART["grid"],
                     tickfont=dict(color=CHART["axis_text"]))
    fig.update_yaxes(gridcolor=CHART["grid"], zerolinecolor=CHART["grid"],
                     tickfont=dict(color=CHART["axis_text"]))
    return fig

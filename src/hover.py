"""Hover-box text shared by the charts (pizza, radar, season chart, shortlist breakdown).

Plotly's hover label has no padding setting (only bgcolor, bordercolor, font, align, namelength and
showarrow), so a little room is added in the text itself: two non-breaking spaces at the start and end
of every line, and a small empty line above and below. Frame colours (white, a thin border, Inter)
are set on the figure by src/theme.style_figure and, per metric, by the chart.

No Streamlit and no Plotly here: only strings.
"""

from __future__ import annotations

NBSP = " "
SIDE_PAD = NBSP * 2
# A line with only a small non-breaking space: about half a text line of room.
EDGE_LINE = f"<span style='font-size:5px'>{NBSP}</span>"
EXTRA = "<extra></extra>"
DOT = "●"  # U+25CF, a geometric shape (not an emoji), coloured by a span


def pad_lines(lines: list[str]) -> str:
    """Return hover lines joined with <br>, with side spaces on each line and a small line above and below."""
    return "<br>".join([EDGE_LINE, *(f"{SIDE_PAD}{line}{SIDE_PAD}" for line in lines), EDGE_LINE])


def pad_template(template: str) -> str:
    """Pad a Plotly hovertemplate the same way ("<br>"-separated lines; a trailing <extra></extra> is kept)."""
    body, extra = (template[: -len(EXTRA)], EXTRA) if template.endswith(EXTRA) else (template, "")
    return pad_lines(body.split("<br>")) + extra


def colored(text: str, color: str) -> str:
    """Return text in a colour (Plotly hover text understands <span style='color:...'>)."""
    return f"<span style='color:{color}'>{text}</span>"


def dot(color: str) -> str:
    """Return a small dot in a metric group's colour, for the start of a metric's name.

    Arguments: color is a hex colour such as "#12808A".
    """
    return colored(DOT, color)

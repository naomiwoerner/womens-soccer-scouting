"""A clickable football pitch with one zone per position group.

The pitch is drawn vertically (68 m wide, 105 m long, attacking upwards).
The zones tile the whole pitch, one per position group in the data; full
backs and the attacking group each cover more than one rectangle. Plotly
reports clicks on data points, not on shapes, so every zone is filled with
a grid of invisible points labelled with its group, and a click anywhere in
a zone selects that group.
"""

import plotly.graph_objects as go

from src.fit import OUTFIELD_GROUPS

WIDTH, LENGTH = 68.0, 105.0
# (x0, x1, y0, y1) rectangles in metres; together they tile the pitch exactly.
ZONES = {
    "Center Back": [(17, 51, 0, 30)],
    "Full Back/Wing Back": [(0, 17, 0, 55), (51, 68, 0, 55)],
    "Defensive/Central Midfield": [(17, 51, 30, 58)],
    "Attacking Midfield/Winger": [(0, 17, 55, 105), (51, 68, 55, 105), (17, 51, 58, 80)],
    "Striker": [(17, 51, 80, 105)],
}
assert set(ZONES) == set(OUTFIELD_GROUPS), "one zone per position group in the data"
# One label per rectangle, so every clickable area is named (both flanks too).
LABELS = {
    "Center Back": ["Center backs"],
    "Full Back/Wing Back": ["Full backs /<br>wing backs", "Full backs /<br>wing backs"],
    "Defensive/Central Midfield": ["Defensive /<br>central midfield"],
    "Attacking Midfield/Winger": ["Wingers", "Wingers", "Attacking<br>midfield"],
    "Striker": ["Strikers"],
}
# Label positions that differ from a rectangle's centre: defensive midfield
# sits below the centre circle, which reaches from y = 43.35 to 61.65.
LABEL_OFFSETS = {("Defensive/Central Midfield", 0): (34.0, 37.0)}
assert all(len(LABELS[group]) == len(ZONES[group]) for group in ZONES), "one label per rectangle"
HOVER_NAMES = {
    "Center Back": "Center backs",
    "Full Back/Wing Back": "Full backs and wing backs",
    "Defensive/Central Midfield": "Defensive and central midfielders",
    "Attacking Midfield/Winger": "Attacking midfielders and wingers",
    "Striker": "Strikers",
}
INVISIBLE = "rgba(0,0,0,0)"
GRID_STEP = 3.0
# Colours from the design system (src/theme.py CHART; not imported, so this module stays free of
# Streamlit): sage pitch, white markings, the selected zone in teal with white text.
GRASS = "#E5ECEA"
LINES = "#FFFFFF"
ZONE_FILL = "rgba(0,0,0,0)"
SELECTED_FILL = "#12808A"
ZONE_EDGE = "#C9D3D1"
TEXT = "#30383B"
SELECTED_TEXT = "#FFFFFF"


def group_at(x: float, y: float) -> str | None:
    """Return the position group whose zone contains the point, or None if off the pitch."""
    for group, rectangles in ZONES.items():
        for x0, x1, y0, y1 in rectangles:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return group
    return None


def _label_positions(group: str) -> list[tuple[float, float, str]]:
    """Return (x, y, text) for every rectangle of a zone: its centre unless overridden."""
    positions = []
    for index, ((x0, x1, y0, y1), text) in enumerate(zip(ZONES[group], LABELS[group])):
        x, y = LABEL_OFFSETS.get((group, index), ((x0 + x1) / 2, (y0 + y1) / 2))
        positions.append((x, y, text))
    return positions


def _grid_points(group: str) -> tuple[list[float], list[float]]:
    """Return a grid of points covering the group's zone (strictly inside, so no point is shared)."""
    xs, ys = [], []
    for x0, x1, y0, y1 in ZONES[group]:
        x = x0 + GRID_STEP / 2
        while x < x1:
            y = y0 + GRID_STEP / 2
            while y < y1:
                if group_at(x, y) == group:
                    xs.append(x)
                    ys.append(y)
                y += GRID_STEP
            x += GRID_STEP
    return xs, ys


def _pitch_lines() -> list[dict]:
    """Return the pitch markings as Plotly shapes."""
    line = {"color": LINES, "width": 1.5}
    shapes = [
        {"type": "rect", "x0": 0, "x1": WIDTH, "y0": 0, "y1": LENGTH, "line": line, "layer": "above"},
        {"type": "line", "x0": 0, "x1": WIDTH, "y0": LENGTH / 2, "y1": LENGTH / 2, "line": line, "layer": "above"},
        {"type": "circle", "x0": WIDTH / 2 - 9.15, "x1": WIDTH / 2 + 9.15, "y0": LENGTH / 2 - 9.15,
         "y1": LENGTH / 2 + 9.15, "line": line, "layer": "above"},
    ]
    for y0, y1 in ((0, 16.5), (LENGTH - 16.5, LENGTH)):
        shapes.append({"type": "rect", "x0": WIDTH / 2 - 20.16, "x1": WIDTH / 2 + 20.16, "y0": y0, "y1": y1,
                       "line": line, "layer": "above"})
    for y0, y1 in ((0, 5.5), (LENGTH - 5.5, LENGTH)):
        shapes.append({"type": "rect", "x0": WIDTH / 2 - 9.16, "x1": WIDTH / 2 + 9.16, "y0": y0, "y1": y1,
                       "line": line, "layer": "above"})
    return shapes


def pitch_figure(selected: str | None) -> go.Figure:
    """Return the pitch with every zone drawn and the selected group highlighted."""
    figure = go.Figure()
    shapes = []
    for group, rectangles in ZONES.items():
        fill = SELECTED_FILL if group == selected else ZONE_FILL
        for x0, x1, y0, y1 in rectangles:
            shapes.append({"type": "rect", "x0": x0, "x1": x1, "y0": y0, "y1": y1, "fillcolor": fill,
                           "line": {"color": ZONE_EDGE, "width": 1}, "layer": "below"})
    for group in ZONES:
        xs, ys = _grid_points(group)
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                name=group,
                customdata=[group] * len(xs),
                # Fully transparent but opaque, so every point still takes hovers and clicks.
                marker={"size": 14, "color": INVISIBLE, "opacity": 1},
                selected={"marker": {"color": INVISIBLE, "opacity": 1}},
                unselected={"marker": {"color": INVISIBLE, "opacity": 1}},
                hovertemplate=f"<b>{HOVER_NAMES[group]}</b><br>Click to search this group<extra></extra>",
                showlegend=False,
            )
        )
        for x, y, text in _label_positions(group):
            figure.add_annotation(
                x=x, y=y, text=f"<b>{text}</b>" if group == selected else text,
                showarrow=False, font={"size": 11, "color": SELECTED_TEXT if group == selected else TEXT},
            )
    figure.update_layout(
        shapes=shapes + _pitch_lines(),
        plot_bgcolor=GRASS,
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 4, "r": 4, "t": 4, "b": 4},
        height=460,
        xaxis={"range": [-1, WIDTH + 1], "visible": False, "fixedrange": True},
        yaxis={"range": [-1, LENGTH + 1], "visible": False, "fixedrange": True,
               "scaleanchor": "x", "scaleratio": 1},
        clickmode="event+select",
        dragmode=False,
        hoverlabel={"bgcolor": "white"},
    )
    return figure


def group_from_selection(event) -> str | None:
    """Return the group of the first selected point in a Streamlit plotly_chart event, or None."""
    try:
        points = event["selection"]["points"]
    except (KeyError, TypeError):
        try:
            points = event.selection.points
        except AttributeError:
            return None
    for point in points or []:
        custom = point.get("customdata") if isinstance(point, dict) else None
        if isinstance(custom, list):
            custom = custom[0] if custom else None
        if custom in ZONES:
            return custom
        if isinstance(point, dict) and "x" in point and "y" in point:
            found = group_at(point["x"], point["y"])
            if found:
                return found
    return None

"""A clickable football pitch with one zone per position group.

The pitch is drawn vertically (68 m wide, 105 m long, attacking upwards).
The zones tile the whole pitch, one per position group in the data; full
backs and the attacking group each cover more than one rectangle. Plotly
reports clicks on data points, not on shapes, so every zone is filled with
a grid of invisible points labelled with its group, and a click anywhere in
a zone selects that group.

It is drawn as a dark "tactics board": deep teal with flat mowing stripes,
muted markings at true proportions, dashed zone outlines under them, and the
selected zone in teal with its label and group size in white.
"""

import math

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
# One label per rectangle, so every clickable area is named (both flanks too). Short, so they fit
# the narrow flank zones; the full names are in the hover text (HOVER_NAMES).
LABELS = {
    "Center Back": ["Center backs"],
    "Full Back/Wing Back": ["Full backs", "Full backs"],
    "Defensive/Central Midfield": ["Defensive mid"],
    "Attacking Midfield/Winger": ["Wingers", "Wingers", "Attacking mid"],
    "Striker": ["Strikers"],
}
# Label positions that differ from a rectangle's centre: defensive midfield sits below the centre
# circle (y = 43.35 to 61.65); center backs sit between the penalty arc (up to y = 20.15) and the
# zone's top edge, rather than on the penalty box line at y = 16.5.
LABEL_OFFSETS = {("Defensive/Central Midfield", 0): (34.0, 37.0), ("Center Back", 0): (34.0, 24.5)}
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
HEIGHT = 400  # px; the width follows from the true 68:105 proportions (scaleanchor)
# Colours from the design system (src/theme.py CHART; not imported, so this module stays free of
# Streamlit): a deep teal tactics board with mowing stripes, muted markings, dashed zone outlines,
# light labels, and the selected zone in teal with white text.
GRASS = "#0E3B43"
STRIPE = "#11434C"
STRIPES = 10  # flat bands along the length, alternating GRASS and STRIPE
LINES = "#5E8A90"
LINE_WIDTH = 1.4
ZONE_FILL = "rgba(0,0,0,0)"
SELECTED_FILL = "#12808A"
ZONE_EDGE = "#2C5C64"
TEXT = "#B8D6D8"
SELECTED_TEXT = "#FFFFFF"
LABEL_SIZE = 10.5

# Pitch dimensions (metres, IFAB).
CENTRE_RADIUS = 9.15
PENALTY_DEPTH, PENALTY_HALF_WIDTH = 16.5, 20.16
SIX_YARD_DEPTH, SIX_YARD_HALF_WIDTH = 5.5, 9.16
PENALTY_SPOT = 11.0
CORNER_RADIUS = 1.0


def group_at(x: float, y: float) -> str | None:
    """Return the position group whose zone contains the point, or None if off the pitch.

    Arguments: x and y are a point in pitch coordinates (the same units as pitch_figure).
    """
    for group, rectangles in ZONES.items():
        for x0, x1, y0, y1 in rectangles:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return group
    return None


def _in_centre_channel(rectangle: tuple[float, float, float, float]) -> bool:
    """Return True for a rectangle between the flank zones (not touching a touchline)."""
    x0, x1, _, _ = rectangle
    return x0 > 0 and x1 < WIDTH


def size_label_indexes(group: str) -> list[int]:
    """Return which of a group's rectangles show the group size: the central one if it has one, else all.

    So "Attacking mid" carries it for the attacking group (not both wings too), and both
    full-back flanks carry it because neither is more central than the other.
    """
    central = [i for i, rect in enumerate(ZONES[group]) if _in_centre_channel(rect)]
    return central or list(range(len(ZONES[group])))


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


def _polyline(points: list[tuple[float, float]]) -> str:
    """Return an SVG path through the points (Plotly shape paths have no arc command)."""
    return "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in points)


def _arc(cx: float, cy: float, r: float, start: float, end: float, steps: int = 24) -> list[tuple[float, float]]:
    """Return points on a circle from angle start to end (radians, counter-clockwise from +x)."""
    return [(cx + r * math.cos(start + (end - start) * i / steps), cy + r * math.sin(start + (end - start) * i / steps))
            for i in range(steps + 1)]


def _stripes() -> list[dict]:
    """Return the mowing stripes: STRIPES flat bands along the length, alternating two greens."""
    band = LENGTH / STRIPES
    return [{"type": "rect", "x0": 0, "x1": WIDTH, "y0": i * band, "y1": (i + 1) * band, "layer": "below",
             "fillcolor": GRASS if i % 2 == 0 else STRIPE, "line": {"width": 0}} for i in range(STRIPES)]


def _pitch_lines() -> list[dict]:
    """Return the pitch markings as Plotly shapes, at true proportions.

    Outline, halfway line, centre circle and spot, both penalty and six-yard boxes, penalty
    spots, the penalty arcs outside the box, and the four corner arcs.
    """
    line = {"color": LINES, "width": LINE_WIDTH}
    mid_x, mid_y = WIDTH / 2, LENGTH / 2
    spot = 0.35  # radius of the centre and penalty spots

    def rect(x0, x1, y0, y1):
        return {"type": "rect", "x0": x0, "x1": x1, "y0": y0, "y1": y1, "line": line, "layer": "above"}

    def dot(x, y):
        return {"type": "circle", "x0": x - spot, "x1": x + spot, "y0": y - spot, "y1": y + spot,
                "fillcolor": LINES, "line": {"color": LINES, "width": 0}, "layer": "above"}

    def path(points):
        return {"type": "path", "path": _polyline(points), "line": line, "layer": "above"}

    shapes = [
        rect(0, WIDTH, 0, LENGTH),
        {"type": "line", "x0": 0, "x1": WIDTH, "y0": mid_y, "y1": mid_y, "line": line, "layer": "above"},
        {"type": "circle", "x0": mid_x - CENTRE_RADIUS, "x1": mid_x + CENTRE_RADIUS, "y0": mid_y - CENTRE_RADIUS,
         "y1": mid_y + CENTRE_RADIUS, "line": line, "layer": "above"},
        dot(mid_x, mid_y),
    ]
    # The penalty arc is the part of a 9.15 m circle around the spot that lies outside the box.
    outside = math.asin((PENALTY_DEPTH - PENALTY_SPOT) / CENTRE_RADIUS)
    for goal_line, inward in ((0.0, 1), (LENGTH, -1)):
        box_edge = goal_line + inward * PENALTY_DEPTH
        six_edge = goal_line + inward * SIX_YARD_DEPTH
        spot_y = goal_line + inward * PENALTY_SPOT
        shapes += [
            rect(mid_x - PENALTY_HALF_WIDTH, mid_x + PENALTY_HALF_WIDTH, min(goal_line, box_edge), max(goal_line, box_edge)),
            rect(mid_x - SIX_YARD_HALF_WIDTH, mid_x + SIX_YARD_HALF_WIDTH, min(goal_line, six_edge), max(goal_line, six_edge)),
            dot(mid_x, spot_y),
        ]
        if inward == 1:  # bottom goal: the arc bulges upwards
            shapes.append(path(_arc(mid_x, spot_y, CENTRE_RADIUS, outside, math.pi - outside)))
        else:            # top goal: the arc bulges downwards
            shapes.append(path(_arc(mid_x, spot_y, CENTRE_RADIUS, math.pi + outside, 2 * math.pi - outside)))
    for cx, cy, start in ((0, 0, 0.0), (WIDTH, 0, math.pi / 2), (WIDTH, LENGTH, math.pi), (0, LENGTH, 1.5 * math.pi)):
        shapes.append(path(_arc(cx, cy, CORNER_RADIUS, start, start + math.pi / 2, steps=8)))
    return shapes


def size_text(count: int) -> str:
    """Return the group size shown under the selected zone's label, e.g. "23 players".

    Arguments: count is the number of players in the group.
    """
    return f"{count} player{'' if count == 1 else 's'}"


def pitch_figure(selected: str | None, group_size: int | None = None) -> go.Figure:
    """Return the pitch with every zone drawn and the selected group highlighted.

    group_size, if given, is shown under the selected zone's label ("23 players").
    """
    figure = go.Figure()
    shapes = _stripes()
    for group, rectangles in ZONES.items():
        fill = SELECTED_FILL if group == selected else ZONE_FILL
        for x0, x1, y0, y1 in rectangles:
            # Zone outlines: thin and dashed, under the markings (which are layer "above").
            shapes.append({"type": "rect", "x0": x0, "x1": x1, "y0": y0, "y1": y1, "fillcolor": fill,
                           "line": {"color": ZONE_EDGE, "width": 1, "dash": "3px,3px"}, "layer": "below"})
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
        sized = size_label_indexes(group) if group == selected and group_size is not None else []
        for index, (x, y, text) in enumerate(_label_positions(group)):
            if index in sized:
                text = f"{text}<br><span style='font-size:9.5px'>{size_text(group_size)}</span>"
            figure.add_annotation(
                x=x, y=y, text=text, showarrow=False,
                font={"size": LABEL_SIZE, "color": SELECTED_TEXT if group == selected else TEXT,
                      "weight": 500 if group == selected else 400},
            )
    figure.update_layout(
        shapes=shapes + _pitch_lines(),
        plot_bgcolor=GRASS,
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 4, "r": 4, "t": 4, "b": 4},
        height=HEIGHT,
        # constrain="domain": the plot area shrinks to the pitch's true proportions (instead of the axis
        # ranges growing), so the board's fill ends 1 m outside the lines.
        xaxis={"range": [-1, WIDTH + 1], "visible": False, "fixedrange": True, "constrain": "domain"},
        yaxis={"range": [-1, LENGTH + 1], "visible": False, "fixedrange": True, "constrain": "domain",
               "scaleanchor": "x", "scaleratio": 1},
        clickmode="event+select",
        dragmode=False,
        hoverlabel={"bgcolor": "white"},
    )
    return figure


def _svg_shape(shape: dict, dash: bool = False) -> str:
    """Return one Plotly shape from _stripes / _pitch_lines (or a zone) as an SVG element, in metres."""
    line = shape.get("line", {})
    width = line.get("width", 0)
    stroke = (f'stroke="{line["color"]}" stroke-width="{1 if dash else width:g}" vector-effect="non-scaling-stroke"'
              + (' stroke-dasharray="2 2"' if dash else "")) if width else 'stroke="none"'
    fill = f'fill="{shape.get("fillcolor") or "none"}"'
    kind = shape["type"]
    if kind == "rect":
        return (f'<rect x="{shape["x0"]:g}" y="{shape["y0"]:g}" width="{shape["x1"] - shape["x0"]:g}" '
                f'height="{shape["y1"] - shape["y0"]:g}" {fill} {stroke}/>')
    if kind == "line":
        return f'<line x1="{shape["x0"]:g}" y1="{shape["y0"]:g}" x2="{shape["x1"]:g}" y2="{shape["y1"]:g}" {stroke}/>'
    if kind == "circle":
        return (f'<ellipse cx="{(shape["x0"] + shape["x1"]) / 2:g}" cy="{(shape["y0"] + shape["y1"]) / 2:g}" '
                f'rx="{(shape["x1"] - shape["x0"]) / 2:g}" ry="{(shape["y1"] - shape["y0"]) / 2:g}" {fill} {stroke}/>')
    return f'<path d="{shape["path"]}" fill="none" {stroke}/>'


def mini_pitch_svg(selected: str, height: int = 112) -> str:
    """Return a small, static version of the tactics board as inline SVG (the Overview's brief cards):
    the same stripes, dashed zone outlines and markings as pitch_figure, the selected group's zone in
    teal, no labels. The pitch is drawn attacking upwards, as on the Fit finder.

    Arguments: selected is the position group whose zone is drawn in teal, and height the SVG's
    height in pixels (the width follows the pitch's shape).
    """
    zones = []
    for group, rectangles in ZONES.items():
        for x0, x1, y0, y1 in rectangles:
            zones.append(_svg_shape({"type": "rect", "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                                     "fillcolor": SELECTED_FILL if group == selected else ZONE_FILL,
                                     "line": {"color": ZONE_EDGE, "width": 1}}, dash=True))
    body = "".join([*(_svg_shape(s) for s in _stripes()), *zones, *(_svg_shape(s) for s in _pitch_lines())])
    width = round(height * WIDTH / LENGTH)
    # SVG's y axis points down; the flip keeps the pitch's coordinates (goal line at y = 0, bottom).
    return (f'<svg class="tf-mini-pitch" viewBox="0 0 {WIDTH:g} {LENGTH:g}" width="{width}" height="{height}" '
            f'role="img" aria-label="{HOVER_NAMES[selected]} zone on the pitch">'
            f'<title>{HOVER_NAMES[selected]}</title>'
            f'<g transform="translate(0 {LENGTH:g}) scale(1 -1)">{body}</g></svg>')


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

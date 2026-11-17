# Design system – Tactical-Fit Finder

Aesthetic: professional scouting software. Light, calm, precise, information-dense without clutter.
Identity comes from the deep teal palette, spacing and layout, not from decoration.

## Colors

| Role | Hex | Use |
|---|---|---|
| Primary (deep teal) | `#0E3B43` | Sidebar, headings, key numbers |
| Accent (teal) | `#12808A` | Primary buttons, links, sliders, selected states. Never as a large background |
| Accent hover | `#0E6B74` | Hover on teal buttons (darker, keeps white text readable) |
| Background | `#F5F7F6` | Page |
| Surface | `#FFFFFF` | Panels, tables, cards |
| Sage | `#E5ECEA` | Secondary panels, inputs, table headers |
| Text (graphite) | `#30383B` | Body text |
| Secondary text | `#5F6B6D` | Captions, labels (about 5.5:1 contrast on white) |
| Border | `#DCE3E1` | Hairlines |
| Error | `#B54747` | Errors only, never for player assessments |

## Status colors: three systems, three meanings

- **Fit labels** are ordered, so they use one color in steps: Excellent `#0E3B43` (solid) → Strong `#CFE3E2` → Moderate `#E5ECEA` → Limited (white, outlined).
- **Levels vs. the group:** above = green (`#E1F0E6` / `#237447`), around the middle = gray, below = amber (`#F8EDD9` / `#8E5D14`).
- **Statuses:** fact-checked = white with a teal border and check mark; watchlist = neutral outline; errors = muted red.

Use `fit_badge()`, `level_badge()` and `status_badge()` from `src/theme.py`; never hand-write badge colors.

## Typography

- Inter only, loaded through `config.toml`. Headings weight 600, deep teal; body 400.
- Sentence case everywhere. No display fonts, no all-caps except the small sidebar section headers.
- Aligned digits (tabular numerals) for numbers in metrics and tables.

## Components

- **Buttons:** one height (38px), 8px corners. One primary (teal) button per view; everything else secondary (white, outlined).
- **Panels:** `st.container(border=True, key="panel_<name>")` gives a white panel with 12px corners and a very soft shadow.
- **Tables:** `st.dataframe` with `column_config` (for example `ProgressColumn` for fit scores). Sage header.
- **Icons:** Material icons only (`:material/name:`), no emoji.
- **Hover:** only interactive elements react (buttons, links, navigation, table rows, chart elements). Static panels never move.

## Charts (Plotly)

- Use `CHART`, `SEGMENT_COLORS` and `style_figure()` from `src/theme.py`.
- Single player: teal `#12808A`; less dependable metrics in light teal `#A3CDCD`.
- Comparison player: terracotta `#C0704A` (solid line); the first player is teal `#12808A` (solid line). A player who moved clubs uses the same two colors on the season chart.
- Other players in distributions: muted gray `#C9D3D1`.
- Pizza chart and metrics popover: one muted color per metric group (`METRIC_GROUP_COLORS`): Shooting slate blue `#3D6280`, Creating chances terracotta `#C0704A`, Passing teal `#12808A`, Carrying ochre `#B7902F`, Defending plum `#7A4E7E`; lighter version for less dependable metrics. These five colors appear only where metric groups are shown, except terracotta, which also marks the second player in a comparison.
- Ring labels (below / around the middle / above) stay small and off the slices.
- Season chart: teal bars, dashed deep-teal line for average minutes when she played, filled dots for goals, outlined dots for assists, empty circles for matches she missed; a legend on the chart explains every marker.
- Breakdown chart: `SEGMENT_COLORS` with white separators between segments.
- Pitch: sage fill, white lines, selected zone teal.

## Avoid

Gradients, decorative imagery in analytical views, more than one primary button per view, emoji icons, hover motion on static elements, colorful categorical palettes outside the metric groups, every metric as its own card.

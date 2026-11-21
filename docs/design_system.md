# Design system – Tactical-Fit Finder

Aesthetic: professional scouting software. Light, calm, precise, information-dense without clutter. Identity comes from the deep teal palette, spacing and layout, not from decoration.

## Design direction: the explainable scouting desk

The app's distinctive feature is transparency: every number shows where it comes from and how much to trust it. The UI should make that visible on every screen.

Five rules:
1. **A metric always has its group color**: in the pizza, the metric picker, the report and the compare view. Shooting slate blue #3D6280, Creating chances terracotta #C0704A, Passing teal #12808A, Carrying ochre #B7902F, Defending plum #7A4E7E (METRIC_GROUP_COLORS).
2. **Every number carries its context.** A performance metric value (one of the 14 ranked metrics) never appears without its rank pill ("#4 / 31") and, where it matters, a level badge (level_badge()), except on Season leaders tiles, where the value is the top of the whole pool. This replaces explanatory sentences.
3. **Numbers first, prose second.** Structured values go in tables, badges and bars. Prose is only for interpretation (report summary, playing style). Keep captions under charts to one short line, or move them into a tooltip.
4. **Every player name is a link** that opens the player profile (shortlist row, report header, similar players, watchlist, compare).
5. **No visible Streamlit defaults:**
   - no default blue st.info boxes (use an inline note: small info icon, secondary text color, no fill, or a sage panel with a 3 px teal left border);
   - no sage-filled inputs (inputs are white with a 1 px border);
   - no dataframe toolbar in analytical views (allowed only on Explore the data);
   - no heading anchor links (the chain-link icon on hover): every st.title, st.header and st.subheader passes anchor=False.

## Colors

| Role | Hex | Use |
|---|---|---|
| Primary (deep teal) | #0E3B43 | Sidebar, headings, key numbers, card headers |
| Accent (teal) | #12808A | Primary buttons, links, sliders, selected states. Never as a large background |
| Accent hover | #0E6B74 | Hover on teal buttons (darker, keeps white text readable) |
| Background | #F5F7F6 | Page |
| Surface | #FFFFFF | Panels, tables, cards, inputs |
| Sage | #E5ECEA | Secondary panels, table headers (not inputs) |
| Text (graphite) | #30383B | Body text |
| Secondary text | #5F6B6D | Captions, labels (about 5.5:1 contrast on white) |
| Border | #DCE3E1 | Hairlines, input borders |
| Error | #B54747 | Errors only, never for player assessments |

## Status colors: three systems, three meanings

- **Fit labels** (ordered, one color in steps): Excellent #0E3B43 (solid) → Strong #CFE3E2 → Moderate #E5ECEA → Limited (white, outlined).
- **Levels vs. the group:** above = green (#E1F0E6 / #237447), around the middle = gray, below = amber (#F8EDD9 / #8E5D14).
- **Statuses:** fact-checked = white with teal border and check mark; watchlist = neutral outline; errors = muted red.

Use fit_badge(), level_badge() and status_badge() from src/theme.py; never hand-write badge colors.

## Typography

- Headings in Manrope 600, body and numbers in Inter 400 (as currently set up); no other fonts. Sentence case everywhere (page titles too, e.g. "Player profile"). No all-caps except small sidebar section headers and small field labels (CLUB, POSITION).
- Text sizes as rendered (15px base): page title (st.title) 26px/700 deep teal; section (st.header) 21px/700; subsection (st.subheader) 16.5px/600; body 15px/400; meta 13px/400 secondary text. Use st.header and st.subheader consistently for these two levels; don't add other heading sizes.
- Small top padding on pages (about 1.5rem); no large empty space above the title.
- Tabular numerals for numbers in metrics and tables.

## Spacing and layout

- Spacing scale: 8 / 16 / 32 px. Tight inside a group (label, input, caption 6–8 px apart), 32–40 px between sections.
- Prefer two columns over one centred element with empty sides (chart beside its table; controls beside results).
- Main area side padding about 2rem on every page (Streamlit's wide layout default is about 5rem), so two-column views keep room for their tables.
- The sidebar stays open by default on every page.

## Components

- **Buttons:** one height (38px), 8px corners. One primary (teal) button per view; everything else secondary (white, outlined). Prefer icon buttons over rows of full-width buttons.
- **Watchlist:** a star toggle everywhere ("☆ Watch" / "★ Watching") that shows its current state; not a primary button. The text characters ☆ and ★ are the one allowed exception to the no-emoji rule; don't replace them with Material icons.
- **Filters** on one row use the same component style.
- **Panels:** st.container(border=True, key="panel_<name>"): white, 12px corners, very soft shadow.
- **Player cards** (Player profiles rows, Watchlist grid, Similar players): white, 1px #DCE3E1 border, 12px corners. Deep teal header with the name (white, Manrope 700, ~15px), "club · flag nationality" (#9FCFD3, ~12px, long club names wrap) and the ☆/★ watchlist star in light teal on the right. White body: goals and assists as two numbers (Manrope 700, ~18px, deep teal) with labels under them; minutes and matches with a 4px minutes bar (sage track, teal fill, her minutes over one club's full season); strongest and weakest area as level_badge pills ("above" with an up arrow, "below" with a down arrow). The whole card opens the profile; on Similar players the card has no link or star and the "Open profile" and "Compare" buttons sit under it.
- **Profile header** (one white panel; src/player_profile.py dossier_card_html): the name with the ☆/★ toggle on its row; a position chip (48px, 10px corners, white Manrope 700 code on deep teal, the full group name as its tooltip) with the facts Club, Nationality (flag), Minutes, Matches; under them a thin minutes bar (6px, light grey track, deep teal fill: her minutes over her club's possible minutes) followed by "71% of minutes" and "17 of 22 matches". No label on the bar and never the word "availability". A player who moved clubs gets one small line under the bar ("January move: VfL Wolfsburg 2 of 10 matches, then 1. FC Köln 11 of 12"). Position codes: ST strikers, AM attacking midfielders and wingers, CM defensive and central midfielders, FB full backs and wing backs, CB center backs. In table rows and small cards (the Overview watchlist and brief cards) the chip comes in a small size (.tf-chip.is-small: 26px high, 6px corners, same colours, font and tooltip).
- **Head-to-head (Compare):** under the radar, one row per metric in pizza order: the metric in the middle with its group-colour dot; the first player's per-90 value and rank pill on the left with a teal bar growing left, the second player's on the right with a terracotta bar growing right. Bar length = the share of the group she ranks above (the pizza's scale), with a 3px stub for a player who ranks last. The better rank is bold; headers are the two names. All 14 rows, centred at most 820px wide. With a second player chosen, the profile header splits into two equal header cards side by side (hers on the left in deep teal, the comparison player's on the right with the same fields and ☆/★ toggle, chip and minutes bar in terracotta #C0704A to match the radar); the facts wrap onto a second line at half width rather than shrinking, and the cards stack below about 900px. On the other views, or with no comparison chosen, the header stays full width. The legend, radar and head-to-head table stay stacked under it.
- **Overview band** (the landing page's top; .st-key-overview_band): deep teal #0E3B43, full width, 12px corners, no gradient or image. A small label "FRAUEN-BUNDESLIGA · 2023/24" in light teal #9FCFD3 with the model status on the right ("AI online · <model>" or "Offline mode", a thin outlined pill); the page title in white Manrope; the meta line (players, clubs, matches from the database, then the data source) in light teal; one white text input with the page's only primary button, "Find players".
- **Brief cards** (Overview, "Start from a scouting brief"; .tf-brief): a 2×2 grid of white cards (1px #DCE3E1 border, 12px corners), one column below 640px. Each card: the small position chip and the title (Manrope 700, deep teal); the weighted metrics as short names with their group-colour dots, most important first; on the right a mini tactics board (src/pitch.py mini_pitch_svg: the Fit finder pitch's stripes, dashed zones and markings, the group's zone in teal, no labels). The mini pitch shows data (which position group the brief searches), so it is not decorative imagery. The whole card is a button that opens the Fit finder with that profile; it reacts like the player cards (teal border, soft shadow, 3px lift).
- **Leader tiles** (Overview, "Season leaders"; .tf-leader): three white tiles in a row (1px border, 12px corners), each one existing statistic among the players with 600+ minutes, never a combined score. A small label with the unit ("Goals · season total"; a ranked metric also gets its group-colour dot), the value large (Manrope 700, ~28px, deep teal), "tied" in small grey text when another player shares it (the first by name is shown), her name as a link to her profile and her club. No rank pill: a leader is #1 of the whole pool by definition (the exception in rule 2). Tiles: goals and assists (season totals), pass accuracy (season percentage, one decimal, e.g. "91.3%").
- **Did you know?** (Overview): one finding from docs/eda_findings.md per session, one or two sentences in a white panel, its numbers computed live by the same src/eda.py functions as the EDA, then the link "Explore the data →".
- **Reliability** is shown by the pizza's lighter slices, the hover boxes ("varies a lot over one season") and a tooltip on the metric name in tables ("Less dependable: varies a lot over one season"), not by tags or extra columns in tables.
- **Tables:** st.dataframe with column_config (for example ProgressColumn for fit scores), or a styled HTML table when a cell needs pills, badges or segmented bars. Sage header. In a compact list in a narrow column (the Overview watchlist) the club sits on a smaller second line under the name, in secondary text colour, and the cell wraps rather than cutting either off.
- **Icons:** Material icons only (:material/name:). No emoji, except the ☆/★ watchlist stars and country flags next to a nationality (via nationality_text()).
- **Hover:** only interactive elements react (buttons, links, navigation, table rows, chart elements). Static panels never move.

## Charts (Plotly)

- Use CHART, SEGMENT_COLORS and style_figure() from src/theme.py.
- Single player: teal #12808A. Comparison player: terracotta #C0704A (as currently in the compare radar); both players are drawn as solid lines. Other players in distributions: muted gray #C9D3D1.
- The five metric group colors appear only where metric groups are shown, except terracotta, which also marks the second player in a comparison. A player who moved clubs uses the same two colors (teal, then terracotta) on the season chart.
- Pizza: 14 slices in a fixed order grouped by metric group, each in its group color; less dependable metrics in a lighter version of that color.
- Shortlist breakdown: SEGMENT_COLORS (current colors), white separators.
- Ring labels (below / around the middle / above) stay small and off the data.
- **Hover boxes** (all charts): white background, Inter, a thin border (#DCE3E1, or the metric's group colour where a metric is shown), a little padding (src/hover.py: Plotly has no padding setting). Metric hovers (pizza, radar): group-colour dot and bold name; value per 90 minutes; rank "#7 of 23 strikers"; the level in its colour (green above, grey around the middle, amber below); for less dependable metrics a grey "varies a lot over one season". On the radar the player's name comes first in her line colour. Never percentiles.
- Season chart: teal bars, dashed deep-teal average line with the label clear of the line, filled dots for goals, outlined dots for assists, empty circles in the club color for matches she missed (teal, or terracotta for a second club); a legend on the chart explains every marker.
- Correlation heatmaps (Explore the data): a diverging scale from amber #8E5D14 (negative) through white (0) to teal #12808A (positive), CHART diverging_*; highlighted cells get a deep teal outline.
- Pitch: deep teal tactics board (#0E3B43 with #11434C mowing stripes), muted #5E8A90 markings, dashed zone outlines (#2C5C64), labels #B8D6D8, selected zone teal #12808A with a white label and the group size.

## Avoid

Gradients (including fade-outs on cut-off cards), decorative imagery in analytical views (the brief cards' mini pitch shows data, see above), more than one primary button per view, emoji, hover motion on static elements, colorful categorical palettes outside the metric groups, every metric as its own card, animated counters, fade-outs on sideways-scrolling card rows.

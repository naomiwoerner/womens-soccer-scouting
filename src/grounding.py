"""Check a scouting report's text against the fact sheet it was written from.

check_grounding returns "failed" when the report states something the fact
sheet does not support (a number, a rank phrase, a number on the wrong
metric, a missing caveat (the Limitations section) or weighted metric), "warnings" for softer problems
(ordinals, quoted percentiles, outside-knowledge terms, a low-reliability
metric not named in the caveats), and "verified" otherwise. Nothing here
calls a model or reads the database.
"""

import re
from dataclasses import dataclass, field

from src.fit import METRIC_NAMES

# How each metric may be named in a report: its display name plus common
# short forms. Matched case-insensitively on word boundaries.
METRIC_ALIASES = {
    "np_shots": ("non-penalty shots",),
    "npxg": ("non-penalty expected goals", "npxg"),
    "xa": ("expected assists", "xa"),
    "key_passes": ("key passes",),
    "passes_completed": ("completed passes",),
    "pass_completion_pct": ("pass completion",),
    "progressive_passes": ("progressive passes",),
    "passes_into_final_third": ("passes into the final third",),
    "progressive_carries": ("progressive carries",),
    "successful_dribbles": ("successful dribbles",),
    "pressures": ("pressures",),
    # The display name, plus the older wording a model may still use.
    "tackles_interceptions": ("tackles + interceptions", "tackles won and interceptions", "tackles and interceptions"),
    "ball_recoveries": ("ball recoveries",),
    "aerial_duels_won": ("aerial duels won", "aerial duels"),
}
assert set(METRIC_ALIASES) == set(METRIC_NAMES), "every allowed metric needs aliases"
_ALIAS_PATTERNS = {
    metric: re.compile(r"\b(?:" + "|".join(re.escape(a) for a in aliases) + r")\b", re.IGNORECASE)
    for metric, aliases in METRIC_ALIASES.items()
}

NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%?")
# Numbers that may appear without being in the fact sheet: the season the
# system prompt names. (The "90" of "per 90" comes from the unit fields.)
CONTEXT_TEXT = ("2023/24",)
ORDINAL = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
PERCENTILE_NUMBER = re.compile(
    r"\d+(?:\.\d+)?(?:%|st|nd|rd|th)?\s*(?:-\s*)?percentile|percentile\s+(?:of\s+|rank\s+(?:of\s+)?)?\d+",
    re.IGNORECASE,
)
# Rank wording: the plain "#k of N" form the fact sheet uses, and the older
# phrases, so a report that still writes those is checked (and fails) too.
RANK_PHRASE = re.compile(
    r"tied #\d+ of \d+|#\d+ of \d+|tied for lowest of \d+|lowest of \d+|best of \d+|better than \d+ of \d+",
    re.IGNORECASE,
)
OUTSIDE_TERMS = (
    "age", "aged", "born", "birthday", "years old", "year-old", "nationality", "national team",
    "international caps", "caps", "capped", "height", "tall", "cm", "centimetres", "centimeters",
    "contract", "transfer fee", "market value", "salary", "wage", "wages", "injury", "injuries",
    "injured", "youth academy", "reputation",
)
OUTSIDE_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in OUTSIDE_TERMS) + r")\b", re.IGNORECASE
)
# Levels of a strongest or weakest area (see src.report), and wording that
# calls something a weakness or a strength.
LEVEL_PHRASES = ("below the group", "around the middle of the group", "above the group")
LEVEL_PATTERN = re.compile(r"below the group|around the middle|above the group", re.IGNORECASE)
WEAKNESS_WORDS = re.compile(
    r"\b(?:weakness(?:es)?|weak spot|poor|struggles?|struggling|deficien\w*|lacking|lacks)\b", re.IGNORECASE
)
STRENGTH_WORDS = re.compile(r"\b(?:strengths?|excels?|elite|outstanding|stands? out)\b", re.IGNORECASE)
# Verdict wording in fit_for_profile, checked against each weighted metric's
# match field. Earlier patterns win where they overlap, so "does not clearly
# meet" counts as not met.
VERDICT_PATTERNS = (
    ("none", re.compile(
        r"does not clearly meet|does not meet|doesn't meet|not met|no match|not at all|fails? to meet|"
        r"lower half|\bnot on\b", re.IGNORECASE)),
    ("clear", re.compile(r"clearly meets?|clearly met|clear match|fully meets?|fully met", re.IGNORECASE)),
    ("partial", re.compile(r"only partly|partly|partially|partial match|to some extent", re.IGNORECASE)),
)
# Bug fix: "though" and "although" also start a new clause. Without them, a sentence such as "her ball
# recoveries stand out, though tackles + interceptions are a partial match" gave ball recoveries the
# "partial" wording and rejected a correct draft.
# Bug fix: ", and" starts a new clause too. Without it, "ball recoveries lead her group, and tackles +
# interceptions meet expectations only partly" gave ball recoveries the "partial" wording.
VERDICT_CLAUSES = re.compile(r", but |; |: | while |, whereas | but |,? though |,? although |, and |(?= and not on )",
                             re.IGNORECASE)
MATCH_VERDICTS = {"clear match": "clear", "partial match": "partial", "no match": "none"}
VERDICT_WORDS = {"clear": "clearly met", "partial": "only partly met", "none": "not met"}
INTERNAL_TERMS = re.compile(r"\b(?:fact sheet|json|system prompt)\b", re.IGNORECASE)
# Section names as the scout sees them, used in messages; the keys are unchanged.
SECTION_LABELS = {"caveats": "Limitations"}
# Not after a number ("1. FC Köln").
SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\d\.)\s+(?=[A-Z])")
# Fact-sheet fields a report may not quote, so they are not sources for numbers.
UNQUOTABLE_FIELDS = ("percentile",)


@dataclass(frozen=True)
class GroundingResult:
    """The outcome of a grounding check.

    status is "verified", "warnings" or "failed", about facts only. problems
    are the fact failures and warnings the softer issues, each a sentence
    that can be shown to a user or fed back to the model. numbers_checked
    counts the numbers found in the report text. style_problems are the style
    rules the model's text breaks (style_problems below); they never change
    the status: a draft with only style problems is rewritten once and then
    shown, never replaced by the template.
    """

    status: str
    problems: list[str]
    warnings: list[str]
    numbers_checked: int
    style_problems: list[str] = field(default_factory=list)


def _strings(value, skip: tuple[str, ...] = ()) -> list[str]:
    """Return every string inside a nested fact-sheet value, leaving out skipped keys."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for key, item in value.items() if key not in skip for s in _strings(item, skip)]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item, skip)]
    return []


def _numbers(text: str) -> list[str]:
    for context in CONTEXT_TEXT:
        text = text.replace(context, " ")
    return NUMBER.findall(text)


def _units(sections: dict) -> list[tuple[str, str]]:
    """Return (section, text) for every bullet, and every sentence of every paragraph."""
    units = []
    for name, value in sections.items():
        items = value if isinstance(value, list) else SENTENCE_END.split(value)
        label = SECTION_LABELS.get(name, name)
        units.extend((label, item.strip()) for item in items if item.strip())
    return units


def _section_text(value) -> str:
    return " ".join(value) if isinstance(value, list) else value


def metrics_named(text: str) -> set[str]:
    """Return the metrics a piece of text names, by display name or short form."""
    return {metric for metric, pattern in _ALIAS_PATTERNS.items() if pattern.search(text)}


def _metric_entries(fact_sheet: dict) -> dict[str, dict]:
    """Return one merged entry per metric from the weighted, strength, weakness and all-metrics lists."""
    entries: dict[str, dict] = {}
    for key in ("weighted_metrics", "strengths", "weaknesses", "metrics"):
        for entry in fact_sheet.get(key) or []:
            entries.setdefault(entry["metric"], {}).update(entry)
    return entries


def _verdict_spans(clause: str) -> list[tuple[int, int, str]]:
    """Return (start, end, verdict) for the verdict wording in a clause, without overlaps."""
    spans: list[tuple[int, int, str]] = []
    for verdict, pattern in VERDICT_PATTERNS:
        for match in pattern.finditer(clause):
            if not any(match.start() < end and start < match.end() for start, end, _ in spans):
                spans.append((match.start(), match.end(), verdict))
    return spans


def verdict_problems(text: str, entries: dict[str, dict]) -> list[tuple[str, str, str]]:
    """Return (metric, stated verdict, clause) where fit wording contradicts a match field.

    Each clause (split at "but", ";", ":", "while" and "and not on") that has
    verdict wording assigns it to the weighted metrics it names, each taking
    the nearest verdict wording in that clause.
    """
    found = []
    for clause in VERDICT_CLAUSES.split(text):
        spans = _verdict_spans(clause)
        if not spans:
            continue
        for metric, pattern in _ALIAS_PATTERNS.items():
            match_field = entries.get(metric, {}).get("match")
            if match_field is None:
                continue
            for mention in pattern.finditer(clause):
                def distance(span):
                    start, end, _ = span
                    return max(start - mention.end(), mention.start() - end, 0)
                stated = min(spans, key=distance)[2]
                if stated != MATCH_VERDICTS[match_field]:
                    found.append((metric, stated, clause.strip()))
                break
    return found


def _short(text: str, limit: int = 90) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def check_grounding(report) -> GroundingResult:
    """Check a ScoutingReport's sections against its fact sheet.

    Failures: a number that is not in the fact sheet (percentile fields do
    not count) or the scout's request; in a sentence or bullet naming exactly
    one metric, a number or rank phrase that belongs to a different metric; a
    rank phrase that is not in the fact sheet; a fact-sheet caveat missing
    from the caveats section; a weighted metric not named in fit_for_profile.
    Also a failure: in fit_for_profile, describing a weighted metric as
    clearly met, partly met or not met when its match field says otherwise.
    Also a failure: in a sentence or bullet naming exactly one strongest or
    weakest area, a level ("below the group", "around the middle", "above
    the group") that is not that metric's level.
    Warnings: an ordinal or a number next to "percentile"; an
    outside-knowledge term; a low-reliability metric mentioned in the report
    but not named in the caveats section; calling a metric a weakness (or a
    strength) when its level is not below (or above) the group; mentioning
    the fact sheet or other internals.
    """
    sheet, sections = report.fact_sheet, report.sections
    problems: list[str] = []
    warnings: list[str] = []
    entries = _metric_entries(sheet)

    # 1. Numbers: every number must come from the fact sheet or the request.
    sources = _strings(sheet, UNQUOTABLE_FIELDS)
    if getattr(report, "request", None):
        sources.append(report.request)
    allowed = {number for text in sources for number in _numbers(text)}
    units = _units(sections)
    numbers_checked = 0
    unsupported: dict[str, str] = {}
    for section, text in units:
        for number in _numbers(text):
            numbers_checked += 1
            if number not in allowed:
                unsupported.setdefault(number, section)
    for number, section in unsupported.items():
        problems.append(f'The number "{number}" in {section} is not in the fact sheet.')

    # 3. Rank phrases must match a fact-sheet rank phrase exactly.
    metric_ranks = {entry["rank"] for entry in entries.values()}
    shortlist_rank = sheet["shortlist"].get("rank_text")
    phrases = sorted(metric_ranks | ({shortlist_rank} if shortlist_rank else set()), key=len, reverse=True)
    metric_phrases = sorted(metric_ranks, key=len, reverse=True)
    for section, text in units:
        for match in RANK_PHRASE.finditer(text):
            rest = text[match.start():].lower()
            if not any(rest.startswith(phrase.lower()) for phrase in phrases):
                problems.append(
                    f'The rank phrase "{_short(text[match.start():match.end() + 25])}" in {section} '
                    "does not match any rank phrase in the fact sheet."
                )

    # 2. Attribution: in a unit naming exactly one metric, its numbers and rank
    # phrases must be that metric's.
    general = {
        number
        for key in ("player", "shortlist", "fit", "reliability_minutes", "caveats")
        for text in _strings(sheet[key])
        for number in _numbers(text)
    }
    metric_numbers = {
        metric: {n for field in ("value", "unit", "weight", "rank") if field in entry for n in _numbers(entry[field])}
        for metric, entry in entries.items()
    }
    for section, text in units:
        named = metrics_named(text)
        if len(named) != 1:
            continue
        (metric,) = named
        own = metric_numbers.get(metric, set())
        others = set().union(*(nums for m, nums in metric_numbers.items() if m != metric)) - own - general
        wrong = [n for n in _numbers(text) if n in others]
        name = METRIC_NAMES[metric]
        if wrong:
            problems.append(
                f"In {section}, \"{_short(text)}\" gives {', '.join(wrong)} for {name}, "
                f"but {'that belongs' if len(wrong) == 1 else 'those belong'} to another metric."
            )
        own_rank = entries.get(metric, {}).get("rank", "").lower()
        for match in RANK_PHRASE.finditer(text):
            rest = text[match.start():].lower()
            if any(rest.startswith(p.lower()) for p in metric_phrases) and not (own_rank and rest.startswith(own_rank)):
                problems.append(
                    f"In {section}, \"{_short(text)}\" gives {name} a rank phrase that belongs to another metric."
                )

    # Levels of strongest and weakest areas.
    for section, text in units:
        named = metrics_named(text)
        if len(named) != 1:
            continue
        (metric,) = named
        level = entries.get(metric, {}).get("level")
        if level is None:
            continue
        name = METRIC_NAMES[metric]
        stated = {match.group().lower() for match in LEVEL_PATTERN.finditer(text)}
        own = "around the middle" if level == LEVEL_PHRASES[1] else level
        wrong = sorted(stated - {own})
        if wrong:
            problems.append(
                f'In {section}, "{_short(text)}" says {name} is {wrong[0]}, but it is {level}.'
            )
        elif own not in stated:
            if WEAKNESS_WORDS.search(text) and level != LEVEL_PHRASES[0]:
                warnings.append(f"{section} calls {name} a weakness, but it is {level}.")
            if STRENGTH_WORDS.search(text) and level != LEVEL_PHRASES[2]:
                warnings.append(f"{section} calls {name} a strength, but it is {level}.")

    # Fit verdicts: wording in fit_for_profile must agree with each weighted metric's match.
    for section, text in units:
        if section != "fit_for_profile":
            continue
        for metric, stated, clause in verdict_problems(text, entries):
            problems.append(
                f'In fit_for_profile, "{_short(clause)}" describes {METRIC_NAMES[metric]} as '
                f'{VERDICT_WORDS[stated]}, but its match is "{entries[metric]["match"]}".'
            )

    # 4. Every caveat appears verbatim in the caveats section.
    caveat_text = " ".join(_section_text(sections.get("caveats", "")).split())
    for caveat in sheet["caveats"]:
        if " ".join(caveat.split()) not in caveat_text:
            problems.append(f'The Limitations section is missing the limitation: "{caveat}"')

    # 5. Every weighted metric is named in fit_for_profile.
    fit_named = metrics_named(_section_text(sections.get("fit_for_profile", "")))
    for entry in sheet["weighted_metrics"]:
        if entry["metric"] not in fit_named:
            problems.append(f"fit_for_profile does not name the weighted metric {entry['name']}.")

    # 6-8. Warnings.
    for section, text in units:
        for match in ORDINAL.finditer(text):
            warnings.append(f'{section} uses the ordinal "{match.group()}"; write ranks as numbers.')
        for match in PERCENTILE_NUMBER.finditer(text):
            warnings.append(f'{section} quotes a percentile ("{match.group()}"); use rank phrases instead.')
        for match in INTERNAL_TERMS.finditer(text):
            warnings.append(f'{section} mentions "{match.group()}"; write to the scout without internals.')
        for match in OUTSIDE_PATTERN.finditer(text):
            warnings.append(
                f'{section} mentions "{match.group()}", which the fact sheet does not cover.'
            )
    mentioned = metrics_named(" ".join(_section_text(v) for k, v in sections.items() if k != "caveats"))
    in_caveats = metrics_named(caveat_text)
    for metric in sorted(mentioned - in_caveats):
        if entries.get(metric, {}).get("reliability") == "low":
            warnings.append(
                f"{METRIC_NAMES[metric]} has low reliability and is mentioned, "
                "but the Limitations section does not name it."
            )

    # 9. The stricter rules for the written sections (src.report MODEL_SECTIONS): facts (hard) for
    # every report; style (soft, kept apart from the status) for the model's text only.
    problems.extend(claim_problems(report))
    style = style_problems(report) if getattr(report, "source", None) == "llm" else []

    status = "failed" if problems else "warnings" if warnings else "verified"
    return GroundingResult(status, problems, warnings, numbers_checked, style)



# ---------------------------------------------------------------------------
# 9. Stricter rules for the written sections (verdict, role_style, fit_for_profile,
# what_to_check). claim_problems runs for every report; style_problems for the model's only.
# ---------------------------------------------------------------------------

WRITTEN_SECTIONS = ("verdict", "player_type", "fit_for_profile", "systems", "weaknesses")
# Standings as src.report writes them (src.report asserts they match).
BEST, TOP_THREE, TOP_THIRD = "best in group", "top three", "top third"
MIDDLE_THIRD, BOTTOM_THIRD, BOTTOM_THREE = "middle third", "bottom third", "bottom three"
_TOP = frozenset({BEST, TOP_THREE, TOP_THIRD})
_LOW = frozenset({BOTTOM_THIRD, BOTTOM_THREE})

# Direction words: (category, patterns). A metric described with a category's word must have
# one of that category's standings. Matched case-insensitively; where matches overlap the
# longer one wins ("above average" over "average", "among the very best" over "best").
DIRECTION_WORDS = {
    "superlative": (
        r"the best", r"best in (?:the |her )?group", r"best", r"leads?(?! the line)", r"leading", r"tops",
        r"the most(?! weight)", r"the highest", r"highest", r"unmatched", r"unrivall?ed", r"no one", r"nobody",
        r"no other", r"more than anyone", r"(?:league|group)-leading", r"number one",
    ),
    "near_top": (
        r"among the (?:very |absolute )?(?:best|leading|top)(?: [\w-]+)?(?: in (?:the |her )?(?:position )?group)?",
        r"one of the (?:very )?best", r"near the top", r"close to the top",
        r"top three", r"top[ -]tier", r"top[ -]level", r"elite", r"outstanding", r"exceptional(?:ly)?", r"stand-?out", r"few (?:can )?match",
        # Strong praise needs the top three.
        r"excel(?:s|led|ling)?", r"dominan(?:t|ce)", r"dominat(?:es?|ed|ing)", r"remarkabl[ey]",
    ),
    "positive": (
        r"strong(?:ly)?", r"strengths?", r"excellent", r"high(?![ -](?:line|press|pressing|block|"
        r"defensive line|up|reliability|sample))", r"highly", r"impressive(?:ly)?", r"stands? out", r"prolific", r"commanding", r"frequent(?:ly)?", r"plenty", r"(?<!vary )(?<!varies )(?<!varied )a lot(?! over one season)", r"lots", r"(?<!how )many", r"busy",
        r"heavy", r"well above", r"above most", r"above average", r"above the middle", r"clearly above",
        r"top third", r"upper third", r"good", r"productive", r"regularly", r"often", r"consistently",
        r"effective(?:ly)?", r"more than most", r"more often than most", r"higher than most", r"an asset",
        r"a plus", r"convincing(?:ly)?", r"upper (?:tier|bracket|end)", r"high-end", r"robust", r"healthy", r"generous", r"rich",
    ),
    "middle": (
        r"average", r"around the middle", r"in the middle", r"middle third", r"mid-?table", r"middling",
        r"unremarkable", r"ordinary", r"adequate(?:ly)?", r"neither high nor low", r"moderate(?:ly)?",
        r"merely", r"mixed", r"(?:least|less) dominant", r"middle (?:tier|bracket)",
    ),
    "negative": (
        r"low(?![ -](?:block|reliability|sample))", r"(?<!a )few", r"rarely", r"seldom",
        # "rare" before a noun is praise ("rare creativity"); only "rare" as a predicate is negative.
        r"rare(?!\s+(?!in\b|for\b|to\b|among\b|at\b|on\b)[a-z])", r"weak(?:ness|nesses|ly)?", r"limited",
        r"below most", r"below average", r"below the middle", r"bottom third", r"lower third", r"poor(?:ly)?",
        r"struggles?", r"lacks?", r"lacking", r"modest(?:ly)?", r"(?<!in )light", r"thin", r"sparse",
        r"(?<!a )(?<!matter )(?<!matters )(?<!mean )(?<!means )little", r"infrequent(?:ly)?", r"not much", r"fewer than most", r"less than most",
        r"less often than most", r"lower than most", r"a gap", r"shortfall", r"lags?", r"lagging",
        r"falls? short(?! of (?:the )?(?:highest|very best|best|top))",
        # "stands out as her main weakness" is negative, not praise.
        r"stands? out as (?:[\w-]+ ){0,3}(?:weakness(?:es)?|weak spots?|gaps?|problems?|concerns?|limitations?|"
        r"shortfalls?|deficienc(?:y|ies)|flaws?|shortcomings?|drawbacks?|liabilit(?:y|ies)|issues?|downsides?)", r"underwhelming", r"scarce",
        # Calling something a weakness needs the bottom third too.
        r"weak spots?", r"problems?", r"concerns?", r"flaws?", r"liabilit(?:y|ies)", r"deficienc(?:y|ies)",
        r"shortcomings?", r"drawbacks?", r"vulnerab\w*", r"issues?", r"achilles heel", r"downsides?", r"soft spots?",
    ),
    "near_bottom": (
        # An intensifier before a negative word makes it more negative, not praise ("exceptionally scarce").
        r"(?:exceptionally|remarkably|very|extremely|highly|notably) (?:scarce|low|rare|few|limited|thin|sparse|modest)",
        r"near the bottom", r"among the lowest", r"one of the lowest", r"close to the bottom", r"very few",
        r"hardly",
    ),
    "neg_superlative": (r"the lowest", r"lowest", r"the fewest", r"fewest", r"the least(?! weight)", r"last in"),
    # Neutral: relative wording that is not a standing claim; it only blocks the shorter words inside it.
    "neutral": (r"falls? short of (?:the )?(?:highest|very best|best|top)(?: tier| level| group)?",),
    # Comparatives: checked only in a sentence that names a comparison player.
    "comp_pos": (r"ahead", r"more", r"higher", r"better", r"stronger", r"greater", r"outperforms?",
                 r"outscores?", r"superior", r"edge over"),
    "comp_neg": (r"behind", r"fewer", r"less", r"lower", r"weaker", r"worse", r"trails?"),
}
ALLOWED_STANDINGS = {
    "superlative": frozenset({BEST}),
    "near_top": frozenset({BEST, TOP_THREE}),
    "positive": _TOP,
    "middle": frozenset({MIDDLE_THIRD}),
    "negative": _LOW,
    "near_bottom": _LOW,
    "neg_superlative": frozenset({BOTTOM_THREE}),
}
DIRECTION_RULE = ("Positive wording needs the top third, negative the bottom third, middling the middle third; "
                  "superlatives need best in group.")
CATEGORY_WORDS = {
    "superlative": "a superlative", "near_top": "near the top", "positive": "positive",
    "middle": "middling", "negative": "negative", "near_bottom": "near the bottom",
    "neg_superlative": "the lowest",
}
_DIRECTION = [
    (category, re.compile(r"(?<![\w-])(?:" + pattern + r")(?![\w-])", re.IGNORECASE))
    for category, patterns in DIRECTION_WORDS.items() for pattern in patterns
]
_NEGATED = re.compile(r"(?:\bnot|\bnever|\bno|\bwithout|\bnor|n't|\brather than|\binstead of)\s+(?:[\w-]+\s+){0,2}$",
                      re.IGNORECASE)
_CONTRAST = re.compile(
    r",?\s+(?:but|while|whereas|although|though|yet|unlike|versus|against|despite)\s+|\s+contrasts? with\s+|"
    r"\s+(?=rather than\s)|\s+(?=instead of\s)|;|:|"
    r"\s[—–-]\s",
    re.IGNORECASE)
_LIST = re.compile(r",\s*|\s+and\s+|\s+or\s+", re.IGNORECASE)
_FILLERS = frozenset({"her", "the", "on", "in", "at", "for", "of", "both", "also", "plus", "with", "and", "or", "she", "is",
                      "are", "has", "have"})
_ANY_METRIC = re.compile(
    r"\b(?:" + "|".join(re.escape(a) for a in sorted(
        (a for aliases in METRIC_ALIASES.values() for a in aliases), key=len, reverse=True)) + r")\b(?:\s*\((?:npxg|xa)\))?",
    re.IGNORECASE,
)
_ALIAS_OWNER = {alias.lower(): metric for metric, aliases in METRIC_ALIASES.items() for alias in aliases}
# Everyday wording for a metric, used only to check direction and comparison claims (not for
# naming or repetition): a claim about "her shooting" is a claim about non-penalty shots.
PARAPHRASES = {
    "aerial_duels_won": (r"in the air", r"aerial (?:dominance|presence|game|threat|ability|work|strength|power)",
                         r"aerially", r"headers?", r"heading"),
    "tackles_interceptions": (r"tackles?", r"tackling", r"interceptions?", r"defensive interventions?",
                              r"challenges"),
    "pressures": (r"pressing", r"presses", r"closing down", r"defensive work rate"),
    "ball_recoveries": (r"loose[- ]balls?", r"recoveries", r"regains?", r"wins? the ball back", r"ball collection"),
    "np_shots": (r"shots", r"shooting", r"shoots", r"goal attempts", r"attempts on goal", r"shot volume"),
    "npxg": (r"chance quality", r"scoring positions", r"goal threat", r"expected goals"),
    "passes_completed": (r"passing volume", r"volume of passes", r"passes completed", r"on-ball involvement"),
    "pass_completion_pct": (r"passing accuracy", r"pass accuracy", r"pass success"),
    "progressive_passes": (r"progressive (?:passing|distribution)", r"forward passing", r"line-breaking passes"),
    # Not the bare verb "carries" ("her profile carries no flaws").
    "progressive_carries": (r"her carries", r"ball carries", r"carries the ball", r"her carrying", r"ball[- ]carrying",
                            r"carrying the ball", r"runs with the ball"),
    "successful_dribbles": (r"dribbles", r"dribbling", r"take-ons"),
    "key_passes": (r"chance creation", r"chances created"),
    "passes_into_final_third": (r"final[- ]third (?:passes|entries)", r"passes into the final third"),
}
assert set(PARAPHRASES) <= set(METRIC_ALIASES)
_PARAPHRASE = [(metric, re.compile(r"(?<![\w-])(?:" + "|".join(patterns) + r")(?![\w-])", re.IGNORECASE))
               for metric, patterns in PARAPHRASES.items()]

# Fixed wording the model's text may not use (enforced here only; the prompt does not list it).
BANNED_PHRASES = (
    "her numbers suggest", "her numbers point", "her numbers show", "her numbers indicate",
    "her stats suggest", "her stats point", "her stats show", "her profile indicates", "her profile suggests",
    "the numbers suggest", "the data suggests", "the data shows", "above the group", "below the group",
    "around the middle of the group", "less dependable", "fit score", "excellent fit", "strong fit",
    "moderate fit", "limited fit", "availability", "the tool", "the model",
    # Reliability belongs to Limitations; the text may only say something varies a lot over one season.
    "reliability", "stability",
    # Standing labels are data: the text translates them into football language.
    "best in group", "top three", "top third", "middle third", "bottom third", "bottom three",
)
# To-do wording: the report is an assessment, not a list of checks.
TODO_WORDS = re.compile(r"\b(?:verif(?:y|ies|ied|ying)|assess(?:es|ed|ing)?|examin(?:e|es|ed|ing))\b|\bon video\b",
                        re.IGNORECASE)
# Hedges: at most MAX_HEDGES per section.
HEDGES = re.compile(
    r"\b(?:most likely|likely|probably|perhaps|possibly|presumably|apparently|may|might|could|seems?|"
    r"appears? to|suggests?|tends? to)\b", re.IGNORECASE)
MAX_HEDGES = 1
# Qualities event data does not measure: only as a hedged inference, never as a fact.
UNMEASURED = re.compile(
    r"\b(?:pace|pacy|speed|quickness|stamina|endurance|leadership|leader|vocal|composure|composed|positioning|"
    r"positional (?:sense|discipline)|vision|work ethic|mentality|determination|physicality|athleticism|athletic|"
    r"durability|durable)\b",
    re.IGNORECASE)
# Reading the game is an interpretation of how a defender wins the ball, so it needs a top-third
# standing on ball recoveries or tackles + interceptions (checked for every report).
READS_GAME = re.compile(r"\breads? the game\b|\breading of the game\b|\banticipat(?:es|ion|ing)\b", re.IGNORECASE)
READS_GAME_METRICS = ("ball_recoveries", "tackles_interceptions")
FORMATION = re.compile(r"(?<![\d.])\d(?:-\d){1,3}(?![\d.])")
MAX_NUMBERS = 3
MAX_METRIC_MENTIONS = 2
# Capitalised words a report may use that are not names in the fact sheet.
NAME_WHITELIST = frozenset({
    "She", "Her", "Frauen-Bundesliga", "Bundesliga", "xA", "npxG", "xG", "CB", "FB", "ST", "AM", "CM", "January",
})
_NAME_TOKEN = re.compile(r"(?<![\w’'-])[A-ZÄÖÜ][\w’'-]*")
_HASH_RANK = re.compile(r"#\s*\d+")


def _written(sections: dict) -> list[tuple[str, str]]:
    return [(section, text) for section, text in _units(sections) if section in WRITTEN_SECTIONS]


def _metric_mentions(text: str, paraphrases: bool = False) -> list[tuple[int, int, str]]:
    """Return (start, end, metric) for each metric mention; "(npxG)" after its full name is one mention.

    With paraphrases=True, everyday wording (PARAPHRASES) outside the metric names counts too.
    """
    found = []
    for match in _ANY_METRIC.finditer(text):
        core = re.sub(r"\s*\((?:npxg|xa)\)$", "", match.group(), flags=re.IGNORECASE).lower()
        found.append((match.start(), match.end(), _ALIAS_OWNER[core]))
    if paraphrases:
        for metric, pattern in _PARAPHRASE:
            for match in pattern.finditer(text):
                if not any(match.start() < end and start < match.end() for start, end, _ in found):
                    found.append((match.start(), match.end(), metric))
        found.sort()
    return found


def _direction_matches(text: str, blocked: list[tuple[int, int]]) -> list[tuple[int, int, str, str]]:
    """Return non-overlapping (start, end, category, word), longest first, outside metric names, not negated."""
    spans = []
    for category, pattern in _DIRECTION:
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end(), category, match.group()))
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    chosen: list[tuple[int, int, str, str]] = []
    for span in spans:
        if any(span[0] < end and start < span[1] for start, end, *_ in chosen):
            continue
        if any(span[0] < end and start < span[1] for start, end in blocked):
            continue
        chosen.append(span)
    return sorted(s for s in chosen if s[2] != "neutral" and not _NEGATED.search(text[: s[0]]))


def _people(sheet: dict) -> tuple[list[tuple[re.Pattern, object]], dict]:
    """Return (pattern, who) for references to her ("her"), each comparison player (index) and clubs ("club")."""
    refs: list[tuple[re.Pattern, object]] = []

    def add(text: str, who) -> None:
        refs.append((re.compile(r"(?<![\w-])" + re.escape(text) + r"(?![\w-])"), who))

    name = sheet["player"]["name"]
    add(name, "her")
    add(name.split()[-1], "her")
    add(name.split()[0], "her")
    refs.append((re.compile(r"\b[Ss]he\b"), "her"))
    for index, other in enumerate(sheet.get("comparison") or []):
        add(other["name"], index)
        add(other["name"].split()[-1], index)
        add(other["name"].split()[0], index)
    for club in _clubs(sheet):
        add(club, "club")
        for word in club.split():
            if len(word) >= 4:
                add(word, "club")
    refs.append((re.compile(r"\b(?:the|her|a) (?:club|team|side)\b|\bclub's\b|\bteam's\b|\b(?:teams|sides|clubs)\b|"
                            r"\b(?:systems?|setups?|structures?|schemes?)\b",
                            re.IGNORECASE), "club"))
    return refs, {index: other for index, other in enumerate(sheet.get("comparison") or [])}


def _clubs(sheet: dict) -> list[str]:
    clubs = list(sheet["player"].get("teams") or [])
    for other in sheet.get("comparison") or []:
        clubs.extend(other.get("clubs") or [])
    if sheet.get("team"):
        clubs.append(sheet["team"]["club"])
    return clubs


def _segments(text: str, masked: str, pattern: re.Pattern, start: int, end: int) -> list[tuple[int, int]]:
    """Return the spans of text[start:end] between separator matches found in the masked text."""
    spans, position = [], start
    for match in pattern.finditer(masked, start, end):
        spans.append((position, match.start()))
        position = match.end()
    spans.append((position, end))
    return [span for span in spans if span[1] > span[0]]


def _claims(text: str, mentions, words) -> dict[int, tuple[int, int, str, str]]:
    """Return {mention index: direction word} for the mentions a direction word describes.

    Within each clause (split at but, while, ;, : and dashes), each list item (split at
    commas, and, or) takes its nearest word. An item with a mention but no word takes the
    word of a following item with no mention ("X, where she leads"), else shares the word
    of the item before it ("ahead on X, Y and Z") or after it ("X and Y are both high").
    """
    masked = list(text)
    for start, end, _ in mentions:
        masked[start:end] = "X" * (end - start)
    masked = "".join(masked)
    claims: dict[int, tuple[int, int, str, str]] = {}
    for c_start, c_end in _segments(text, masked, _CONTRAST, 0, len(text)):
        items = _segments(text, masked, _LIST, c_start, c_end)
        item_mentions = [[i for i, m in enumerate(mentions) if s <= m[0] < e] for s, e in items]

        def bare(k: int) -> bool:
            """A list item that is only its metric names ("pressures", "and ball recoveries")."""
            start, end = items[k]
            rest = masked[start:end].replace("X", " ")
            # Only filler words: "and her X" is bare, "dynamic X" has its own description.
            return all(word.lower() in _FILLERS for word in re.findall(r"[A-Za-z]+", rest))
        item_words = [[w for w in words if s <= w[0] < e] for s, e in items]
        for k, ms in enumerate(item_mentions):
            # Each word describes only its nearest mention; a mention takes the nearest of its words.
            def gap(w, i):
                return max(w[0] - mentions[i][1], mentions[i][0] - w[1], 0)
            mine: dict[int, list] = {}
            for w in item_words[k]:
                if ms:
                    mine.setdefault(min(ms, key=lambda i: gap(w, i)), []).append(w)
            for i, own in mine.items():
                claims[i] = min(own, key=lambda w: gap(w, i))
        for k, ms in enumerate(item_mentions):
            for i in ms:
                if i in claims:
                    continue
                # Only across a comma ("X, where she leads"; "X, is a problem"), not "and"/"or"
                # ("her shots and her modest defending" says nothing about her shots).
                if (k + 1 < len(items) and not item_mentions[k + 1] and item_words[k + 1]
                        and masked[items[k][1]:items[k + 1][0]].strip() == ","):
                    claims[i] = item_words[k + 1][0]
                elif bare(k) and k > 0 and item_mentions[k - 1] and all(j in claims for j in item_mentions[k - 1]):
                    j = item_mentions[k - 1][-1]
                    if claims[j][0] < mentions[j][0]:
                        claims[i] = claims[j]
        for k in range(len(items) - 1, -1, -1):
            for i in item_mentions[k]:
                if i in claims or not bare(k) or k + 1 >= len(items) or not item_mentions[k + 1]:
                    continue
                j = item_mentions[k + 1][0]
                if j in claims and claims[j][0] > mentions[j][1]:
                    claims[i] = claims[j]
    return claims


def claim_problems(report) -> list[str]:
    """Return the problems with what the written sections claim, for any report.

    Direction: a metric described positively must be in her top third, negatively in her
    bottom third, as middling in the middle third; superlatives need best in group (see
    DIRECTION_WORDS). Comparisons: in a sentence naming a comparison player, "ahead",
    "more" and the like must follow the fact sheet's comparison data, and descriptions of
    that player use her standings. Names: capitalised names must be players or clubs in
    the fact sheet. Numbers: no metric values, ranks, percentiles or weight percentages,
    and at most MAX_NUMBERS numbers.
    """
    sheet, sections = report.fact_sheet, report.sections
    entries = _metric_entries(sheet)
    refs, others = _people(sheet)
    problems: list[str] = []
    written = _written(sections)

    for section, text in written:
        mentions = _metric_mentions(text, paraphrases=True)
        if not mentions:
            continue
        words = _direction_matches(text, [(s, e) for s, e, _ in mentions])
        # By position only: two references can start at the same place (a first name inside a club name).
        hits = sorted(((m.start(), who) for pattern, who in refs for m in pattern.finditer(text)), key=lambda h: h[0])
        named = {who for _, who in hits if isinstance(who, int)}
        if not named:
            # Comparatives only count against a named comparison player.
            words = [w for w in words if w[2] not in ("comp_pos", "comp_neg")]
        else:
            # Next to a compared player, "leads" means "is ahead of her", not "best in the group".
            words = [(a, b, "comp_pos", w) if c == "superlative" and re.match(r"lead", w, re.IGNORECASE) else (a, b, c, w)
                     for a, b, c, w in words]
        for i, (word_start, word_end, category, word) in _claims(text, mentions, words).items():
            start, _, metric = mentions[i]
            # The claim is about the person named last before the direction word (default: her).
            before = [who for position, who in hits if position < word_start]
            subject = before[-1] if before else "her"
            if subject == "club":
                continue
            name = METRIC_NAMES[metric]
            if category in ("comp_pos", "comp_neg"):
                if not named:
                    continue
                if subject == "her":
                    if len(named) != 1:
                        continue
                    other, her_side = others[next(iter(named))], True
                else:
                    other, her_side = others[subject], False
                relation = next((m["compared_with_her"] for m in other["requested_metrics"] if m["metric"] == metric),
                                None)
                if relation is None:
                    continue
                subject_higher = (relation == "lower") if her_side else (relation == "higher")
                subject_lower = (relation == "higher") if her_side else (relation == "lower")
                ok = subject_higher if category == "comp_pos" else subject_lower
                if not ok:
                    who = sheet["player"]["name"] if her_side else other["name"]
                    versus = other["name"] if her_side else sheet["player"]["name"]
                    fact = {"higher": f"{other['name']} is higher", "lower": f"{other['name']} is lower",
                            "level": "they are level"}[relation]
                    problems.append(
                        f'In {section}, "{_short(text)}" puts {who} {word} {versus} on {name}, '
                        f"but on {name} {fact}."
                    )
                continue
            if subject == "her":
                own, who = entries.get(metric, {}).get("standing"), sheet["player"]["name"]
            else:
                own = next((m["standing"] for m in others[subject]["requested_metrics"] if m["metric"] == metric),
                           None)
                who = others[subject]["name"]
            if own is None or own in ALLOWED_STANDINGS[category]:
                continue
            where = f"in the {own}" if own in (TOP_THIRD, MIDDLE_THIRD, BOTTOM_THIRD) else own
            problems.append(
                f'In {section}, "{_short(text)}" describes {name} with {CATEGORY_WORDS[category]} wording '
                f'("{word}"), but {who} is {where} on {name}. {DIRECTION_RULE}'
            )

    # "Teammate": only for a compared player at her club.
    her_clubs = set(sheet["player"].get("teams") or [])
    for section, text in written:
        if re.search(r"\bteam-?mates?\b|\bclubmates?\b|same club", text, re.IGNORECASE):
            for index, other in others.items():
                last = other["name"].split()[-1]
                if re.search(r"(?<![\w-])" + re.escape(last) + r"(?![\w-])", text) and not her_clubs & set(other["clubs"]):
                    problems.append(f'In {section}, "{_short(text)}" calls {other["name"]} a teammate, but they '
                                    "play for different clubs.")

    # Names: capitalised words must be players or clubs in the fact sheet (or the request).
    allowed_texts = [sheet["player"]["name"], *_clubs(sheet)]
    allowed_texts += [other["name"] for other in sheet.get("comparison") or []]
    if getattr(report, "request", None):
        allowed_texts.append(report.request)
    allowed = {w for text in allowed_texts for w in re.findall(r"[\w’'.-]+", text)} | NAME_WHITELIST
    unknown: dict[str, str] = {}
    for section, text in written:
        starts = {0} | {m.end() for m in re.finditer(r"[:;(]\s*|[\"“]\s*", text)}
        for match in _NAME_TOKEN.finditer(text):
            token = re.sub(r"(?:['’]s|[.'’-])+$", "", match.group())
            possessive = match.group().endswith(("'s", "’s"))
            if (match.start() in starts and not possessive) or not token or token in allowed:
                continue
            if token[0].isdigit():
                continue
            unknown.setdefault(token, section)
    for token, section in unknown.items():
        problems.append(f'In {section}, "{token}" is not a player or club in the fact sheet.')

    # Reading the game: only with a top-third standing on ball recoveries or tackles + interceptions.
    for section, text in written:
        match = READS_GAME.search(text)
        if not match or _NEGATED.search(text[: match.start()]):
            continue
        if any(re.search(r"(?<![\w-])" + re.escape(o["name"].split()[-1]) + r"(?![\w-])", text[: match.start()])
               for o in others.values()):
            continue  # about a compared player
        if not any(entries.get(m, {}).get("standing") in _TOP for m in READS_GAME_METRICS):
            problems.append(f'In {section}, "{_short(text)}" says she reads the game ("{match.group()}"), but she is '
                            "not in the top third on ball recoveries or tackles + interceptions.")

    # Numbers in the written text.
    values = {entry["value"] for entry in entries.values()}
    weights = {entry["weight"] for entry in sheet.get("weighted_metrics", []) if "weight" in entry}
    counted = 0
    clubs = sorted(_clubs(sheet), key=len, reverse=True)
    for section, text in written:
        for club in clubs:
            text = text.replace(club, "the club")  # "1. FC Köln", "Bayer 04 Leverkusen" are not numbers
        for match in _HASH_RANK.finditer(text):
            problems.append(f'In {section}, "{match.group()}" is a rank number; ranks are shown in the key numbers.')
        if not _HASH_RANK.search(text):
            for match in RANK_PHRASE.finditer(text):
                problems.append(f'In {section}, "{match.group()}" is a rank; ranks are shown in the key numbers.')
        unmeasured = UNMEASURED.search(text)
        if unmeasured and not HEDGES.search(text):
            problems.append(f'In {section}, "{_short(text)}" states "{unmeasured.group()}" as a fact; the data does not '
                            "measure it.")
        if re.search(r"percentile", text, re.IGNORECASE):
            problems.append(f"In {section}, \"{_short(text)}\" mentions percentiles; describe standing in words.")
        for number in _numbers(text):
            if number in values:
                problems.append(f'In {section}, "{number}" is a metric value; exact values appear only in the key numbers.')
            elif number in weights:
                problems.append(f'In {section}, "{number}" is a weight percentage; describe weight in words.')
        counted += len(_numbers(re.sub(r"\bper 90\b", "per", text)))
    if counted > MAX_NUMBERS:
        problems.append(f"The written sections use {counted} numbers; at most {MAX_NUMBERS} are allowed.")
    return problems


def style_problems(report) -> list[str]:
    """Return the style problems in the model's written sections (soft: they never fail a report).

    Each metric named at most MAX_METRIC_MENTIONS times; at most one colon per sentence; no two
    sentences starting with the same two words; no BANNED_PHRASES (standing labels, reliability,
    stability, availability, ...); no questions or to-do words; at most MAX_HEDGES hedges per
    section; no formation numbers; the verdict's second sentence not starting with "However";
    Player type not opening with an -ing word; every clear weakness named in Weaknesses.
    """
    problems: list[str] = []
    written = _written(report.sections)
    counts: dict[str, int] = {}
    for _, text in written:
        for _, _, metric in _metric_mentions(text):
            counts[metric] = counts.get(metric, 0) + 1
    for metric, count in counts.items():
        if count > MAX_METRIC_MENTIONS:
            problems.append(f"{METRIC_NAMES[metric]} is named {count} times; name each metric at most "
                            f"{MAX_METRIC_MENTIONS} times.")
    hedges: dict[str, int] = {}
    for section, text in written:
        hedges[section] = hedges.get(section, 0) + len(HEDGES.findall(text))
        if "?" in text:
            problems.append(f'In {section}, "{_short(text)}" asks a question; state the assessment.')
        for match in TODO_WORDS.finditer(text):
            problems.append(f'In {section}, "{_short(text)}" uses "{match.group()}"; write an assessment, not a to-do.')
        for match in FORMATION.finditer(text):
            problems.append(f'In {section}, "{match.group()}" is a formation number; describe the setup in words.')
    for section, count in hedges.items():
        if count > MAX_HEDGES:
            problems.append(f"{section} hedges {count} times; hedge at most {MAX_HEDGES} time per section.")
    verdict = [text for section, text in written if section == "verdict"]
    if len(verdict) > 1 and re.match(r"however\b", verdict[1], re.IGNORECASE):
        problems.append('The verdict\'s second sentence starts with "However".')
    player_type = [text for section, text in written if section == "player_type"]
    if player_type and re.match(r"[A-Za-z]+ing\b", player_type[0]):
        problems.append(f'player_type opens with an -ing phrase ("{player_type[0].split()[0]}"); open with her role.')
    # An omission, not a false claim (the weak-spot pill shows it anyway): every clear weakness
    # (bottom three) should be named in the Weaknesses section.
    named_weak = metrics_named(_section_text(report.sections.get("weaknesses", "")))
    for entry in report.fact_sheet.get("metrics") or []:
        if entry.get("standing") == BOTTOM_THREE and entry["metric"] not in named_weak:
            problems.append(f"The Weaknesses section does not name {entry['name']}, a clear weakness "
                            "(bottom three of her group).")
    openers: dict[str, str] = {}
    for section, text in written:
        if text.count(":") > 1 or "::" in text:
            problems.append(f'In {section}, "{_short(text)}" has more than one colon.')
        first = re.findall(r"[\w’'-]+", text.lower())[:2]
        key = " ".join(first)
        if len(first) == 2:
            if key in openers:
                problems.append(f'Two sentences start with "{key}" ({openers[key]} and {section}); vary the openings.')
            else:
                openers[key] = section
        lowered = text.lower()
        for phrase in BANNED_PHRASES:
            if phrase in lowered:
                problems.append(f'In {section}, "{_short(text)}" uses the phrase "{phrase}"; rephrase it.')
    return problems

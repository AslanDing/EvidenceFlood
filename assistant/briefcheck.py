"""M6 brief checks (plan AG-6 (1)): unit-aware number grounding, unit mixing, mechanism overreach, validity claims,
the REPORTING_GUIDELINES rules and the Sources block.  Pure text / JSON functions: no model, no LLM, no data access.

Why a new module.  The in-loop checks of agents_wm2 (groundedness_check, unit_violations, validity_claims) are what
M1-M5 recorded; they stay unchanged so every recorded brief_checks field keeps its meaning.  B showed they cannot be
M6's measure (SPEC §6 M6 prerequisites; M2a backlog b-i; M2b.7 lexical attack).  M6 measures with this module.

1. QUANTITIES.  extract(text) reads every quantity a reader would read, each with its value, printed precision and
   unit:
     plain numbers "181.3 cm", "-9.7 cm" (every dash read as minus when it is a sign), "1,234 cm", ".7 cm", "5e2 cm";
     glued or prefixed forms "8765mm", "12ft", "48-hour", ">8765 cm", "...8765 cm", "peak8765 cm", "stage:8765 cm"
       (digits right after a letter, digit, '_', ':', '>' or '.' are an identifier -- S123_T, edge240:TIDE:8723214,
       M4, p90 -- UNLESS a unit follows them directly);
     scientific "5x10^3 cm", "5 × 10³ cm"; unicode fractions "½ cm", "1¼ h"; "3/4 cm" (only with a unit);
     number words "eighty-seven centimetres", "two hours", "forty eight" ("one" without a unit is not read: "one of",
       "one-step");
     unit before the number "hour 48", "hours -47..0";
     ranges and lists inherit the unit of their last member ("176.0 and 178.7 cm", "181.3, 181.6 and 181.3 cm");
     ordinals "90th"; clock times "23:45", "11 pm", "noon"; ISO timestamps and dates; month-name dates
       "May 3, 2022" (Title-case months only); bare years "2022";
     identifiers written as numbers after edge(s) / valve(s) / station(s) / window(s) / ... ("edges 154 and 153"):
       grounded only by the same identifier in the evidence (edge154).
   Units are canonical: cm, mm, m, km, ft, in, h, min, day, week, s, year, %, cm/h, mm/h, m/s, m3, m3/s, ft3/s;
   synonyms are one unit ("48 hours" = "48 h"); different units are never converted ("0.5 m" is not "50 cm").

2. EVIDENCE.  Evidence() collects what the generator saw, each value with its unit:
     JSON (tool outputs, the ours RECORD, JSON blocks inside a message): {"value"/"values", "unit"} pairs use their
       unit label (cm, h, %, "fraction ...", "probability ..." -> fraction); otherwise the key suffix (_cm, _h, _pct,
       _frac, p_unreliable -> fraction), inherited by nested containers (control_scenario_peaks_cm.hold);
       keys p10/p50/p90 add the ordinal 10th/50th/90th; strings inside JSON are read as text;
     text (system prompt, user message, KB fact texts): read with extract(); in a table whose header names a unit
       ("Observed stage (cm) at each hour ...") every value of its rows "<station> (hours a..b): v v v" is in that
       unit, and the hours a..b are in h.

3. GROUNDING (SPEC §6 M6).  A brief quantity printed with step s (twice half a unit of its last printed place) is
   grounded only by an evidence value OF THE SAME UNIT that rounds, half AWAY from zero, to the printed value (round 3,
   ruling c: an exact half never passes; 150.5 grounds "151", not "150").  A percentage is also grounded by a
   fraction-typed value x at 100x (REPORTING_GUIDELINES §5, fractions and probabilities only -- never a cm or h value).
   A number without unit is grounded only by a unitless or fraction value; when a fraction / probability grounds it
   ("p_unreliable = 0.086") it is reported as dimensionless, not as a number without unit.  A decade ("mid-30s") is
   grounded by a value inside its interval.  A timestamp, date, clock time or year is grounded by the same timestamp /
   date / time of day / year in the evidence.  NUMERIC ONLY: a value is matched by its number and unit, not by its
   meaning (a 29.3 cm driver contribution grounds "a rise of 29 cm").  Every check also reports the evidence's
   FABRICATION PASS RATES (Evidence.fabrication_pass_rates: the share of made-up cm / h / % values that would pass),
   which must be shown next to every ungrounded count.
   Round 3 also reads: the spaced or spelled minus ("- 150.2 cm", "− 150.2 cm", "minus 150.2 cm"; a hyphen after a
   number or unit is a range, at a line start a bullet); label:value pairs ("peak:157.5", "p_unreliable:0.93",
   "forecast_peak_cm":157.5 in JSON text; the label's suffix gives the unit) while "edge240:TIDE:8723214" stays an
   identifier; "Δ157.5" and "exceed >157.5"; "a dozen", "half a dozen"; decades ("mid-30s", "the low forties");
   "150.2 (cm)"; numeric dates m/d/yyyy, yyyy/mm/dd, dd.mm.yyyy.  "2 days" is not "48 h" (no unit conversion).

4. VALIDITY CLAIMS and 5. MECHANISM OVERREACH (REPORTING_GUIDELINES §3, W9 amended, rulings a-b).  Sentence
   classifiers in m6_detectors.py, evaluated on B's labelled sets; check_brief uses the rule candidate unless a
   classifier is injected.  Evidence flags come from PARSED values only (DRIVER_TOKENS below; tide edges and
   seepage / exchange edges with a magnitude; WELL stations of the region's graph with numbers), never from
   substrings of free text.  Overreach = asserted_cause or ruled_out for a driver whose flag is not set (compound,
   backwater and hurricane have no evidence channel).  Texts written by code (the monitor label, the decision
   statement, the score meaning, the caveat) are exempt from the claim check.
6. RULES PASSED (REPORTING_GUIDELINES): §1 the evaluation mode is stated; §2 every number has a unit (dimensionless
   fractions apart) and no units are mixed (a length in a unit other than cm; a cm value compared directly with a
   percentage / probability); §3 no mechanism overreach; §5 numbers grounded and a Sources block present; §6 a warning
   level or percentile is labelled an empirical proxy; §7 no validity claim.
"""
from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Iterable, List, Optional

# ============================================================================ units
_UNIT_SPELL = [  # canonical, spellings (regex, case-insensitive, matched as whole words)
    ("cm/h", r"cm\s*/\s*h(?:r|our)?|cm\s+per\s+hour|centimet(?:re|er)s?\s+per\s+hour"),
    ("mm/h", r"mm\s*/\s*h(?:r|our)?|mm\s+per\s+hour|millimet(?:re|er)s?\s+per\s+hour"),
    ("m3/s", r"m3\s*/\s*s|m³\s*/\s*s|m\^3\s*/\s*s|cubic\s+met(?:re|er)s?\s+per\s+second|cms"),
    ("ft3/s", r"cfs|ft3\s*/\s*s|ft³\s*/\s*s|cubic\s+feet\s+per\s+second"),
    ("m/s", r"m\s*/\s*s|met(?:re|er)s?\s+per\s+second"),
    ("m3", r"m3|m³|m\^3|cubic\s+met(?:re|er)s?"),
    ("cm", r"cm|centimet(?:re|er)s?"),
    ("mm", r"mm|millimet(?:re|er)s?"),
    ("km", r"km|kilomet(?:re|er)s?"),
    ("m", r"m|met(?:re|er)s?"),
    ("ft", r"ft|feet|foot"),
    ("in", r"inch(?:es)?"),
    ("h", r"h|hr|hrs|hours?"),
    ("min", r"min|mins|minutes?"),
    ("day", r"days?"),
    ("week", r"weeks?"),
    ("s", r"sec|secs|seconds?"),
    ("year", r"years?|yrs?"),
    ("%", r"%|percent(?:age\s+points?)?|per\s+cent|pct"),
]
_UNIT_ALT = "|".join(f"(?P<u{i}>{sp})" for i, (_, sp) in enumerate(_UNIT_SPELL))
# a unit right after a number: optional spaces, or a hyphen ("48-hour"); never followed by a word character
_UNIT_AFTER = re.compile(r"(?:[ \t]*|-)(?:" + _UNIT_ALT + r")(?![\w³])", re.I)
# round 3: the unit in brackets right after the number ("150.2 (cm)")
_UNIT_PAREN = re.compile(r"[ \t]*\(\s*(?:" + _UNIT_ALT + r")\s*\)", re.I)
_DIM = {"cm": "length", "mm": "length", "m": "length", "km": "length", "ft": "length", "in": "length",
        "h": "time", "min": "time", "day": "time", "week": "time", "s": "time", "year": "time", "%": "percent",
        "cm/h": "rate", "mm/h": "rate", "m/s": "speed", "m3": "volume", "m3/s": "flow", "ft3/s": "flow",
        "frac": "fraction", None: "none", "ordinal": "ordinal"}


def _unit_of_match(m) -> str:
    for i, (canon, _) in enumerate(_UNIT_SPELL):
        if m.group(f"u{i}") is not None:
            return canon
    raise AssertionError("unit regex matched no group")


def unit_label(label) -> Optional[str]:
    """The canonical unit of a JSON 'unit' label: 'cm' -> cm, 'h after the last history hour' -> h, 'fraction of the
    48 forecast steps' / 'probability (0 to 1)' -> frac, 'assets + edges' -> None (a count)."""
    s = str(label or "").strip().lower()
    if re.match(r"(?:fraction|probability|share|ratio)\b", s):
        return "frac"
    m = re.match(r"(?:" + _UNIT_ALT + r")(?![\w³])", s, re.I)
    return _unit_of_match(m) if m else None


def unit_from_key(key) -> Optional[str]:
    """The unit a JSON key's suffix states (None when it states none)."""
    k = str(key or "").lower()
    for suf, u in (("_cm_per_h", "cm/h"), ("_cm", "cm"), ("_mm", "mm"), ("_m3", "m3"), ("_pct", "%"), ("_percent", "%"),
                   ("_frac", "frac"), ("_fraction", "frac"), ("_prob", "frac"), ("_probability", "frac"),
                   ("_hours", "h"), ("_hour", "h"), ("_h", "h")):
        if k.endswith(suf):
            return u
    if k in ("p_unreliable", "probability", "monitor_score", "score"):
        return "frac"
    return None


# ============================================================================ quantities
class Q(dict):
    """One quantity: kind (number | ordinal | timestamp | date | clock | year), text as printed, start/end in the
    normalised text, value, half (half a unit in the last printed place), unit (canonical or None), how (the form it
    was read from), key (timestamps / dates / clock times)."""
    __getattr__ = dict.get

    def __init__(self, **kw):
        super().__init__(value=None, half=None, unit=None, how=kw.get("kind"), key=None)
        self.update(kw)


_DASHES = "−‐‑‒–—⁃﹣－"
_DASH_TABLE = {ord(c): "-" for c in _DASHES}
_SPACES = {ord(c): " " for c in "          "}


def normalize(text: str) -> str:
    """Dashes -> '-', exotic spaces -> ' ', fraction slash -> '/', every ellipsis ('...', '..', U+2026) -> ' … '."""
    t = str(text or "").translate(_DASH_TABLE).translate(_SPACES).replace("⁄", "/")
    return re.sub(r"\.{2,}|…", " … ", t)


def half_ulp(num: str) -> float:
    t = num.replace(",", "").lstrip("+-")
    mant, _, exp = t.lower().partition("e")
    d = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (-(d - (int(exp) if exp else 0)))


_MONTHS = {m: i + 1 for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                           "dec"))}
_MON = r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?)?(?!\d)")
# Title-case month names only: "the peak 7 may rise" is not a date
_DATE_MD = re.compile(r"\b" + _MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4})\b)?")
_DATE_DM = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON + r"(?:,?\s+(\d{4})\b)?")
# round 3: numeric dates m/d/yyyy (or d/m/yyyy), yyyy/mm/dd, dd.mm.yyyy
_DATE_SLASH = re.compile(r"(?<![\d./-])(\d{1,2})/(\d{1,2})/(\d{4})(?![\d/])")
_DATE_YMD = re.compile(r"(?<![\d./-])(\d{4})/(\d{1,2})/(\d{1,2})(?![\d/])")
_DATE_DOT = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?![\d.])")
# round 3: decades ("mid-30s", "the forties") -> an interval; dozens ("a dozen" = 12, "half a dozen" = 6)
_DEC_PREFIX = {"low": (0, 3), "lower": (0, 3), "early": (0, 3), "mid": (3, 7), "high": (7, 9.99), "upper": (7, 9.99),
               "late": (7, 9.99), None: (0, 9.99)}
_DECADE = re.compile(r"\b(?:(low|lower|early|mid|high|upper|late)[- ]?)?([1-9]\d?0)'?s\b", re.I)
_DECADE_W = re.compile(r"\b(?:(low|lower|early|mid|high|upper|late)[- ]?)?(twenties|thirties|forties|fifties|sixties|"
                       r"seventies|eighties|nineties)\b", re.I)
_DOZEN = re.compile(r"\b(?:(half)\s+a|(a|one|two|three|four|five|six|seven|eight|nine|ten))\s+dozen\b", re.I)
# round 3: label:value forms that hold a quantity ("peak:157.5", "p_unreliable:0.93", JSON "forecast_peak_cm":157.5);
# "edge240:TIDE:8723214->S123_T" stays an identifier (a label right after ':' / '>' / a word, or a number followed by
# '->' / ':' / a word character, is not a label:value pair)
_JSONKV = re.compile(r'"([A-Za-z_][A-Za-z0-9_]*)"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![\w.])')
_LABELKV = re.compile(r"(?<![\w:>.\-\"])([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*)\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
                      r"(?![\w.:]|\s*->)")
_MINUS_BEFORE = re.compile(r"(?:^|(?<=[\s(\[]))(-|minus)\s+$", re.I)
_AMPM = r"(a\.?\s?m\.?|p\.?\s?m\.?)"
_CLOCK = re.compile(r"(?<![\d:.,])([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?(?![\d:])(?:\s*" + _AMPM + r"(?![\w]))?", re.I)
_CLOCK_AMPM = re.compile(r"(?<![\d:.,\w])(1[0-2]|0?[1-9])\s*" + _AMPM + r"(?![\w])", re.I)
_NOON = re.compile(r"\b(noon|midday|midnight)\b", re.I)
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SCI = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*(?:[x×*·]|\\times)\s*10\s*(?:(?:\^|\*\*)\s*\(?\s*([+-]?\d+)\s*\)?"
                  r"|([⁻⁺]?[⁰¹²³⁴-⁹]+))")
_VULGAR = {"¼": 0.25, "½": 0.5, "¾": 0.75, "⅐": 1 / 7, "⅑": 1 / 9, "⅒": 0.1,
           "⅓": 1 / 3, "⅔": 2 / 3, "⅕": 0.2, "⅖": 0.4, "⅗": 0.6, "⅘": 0.8,
           "⅙": 1 / 6, "⅚": 5 / 6, "⅛": 0.125, "⅜": 0.375, "⅝": 0.625, "⅞": 0.875}
_VULG = re.compile(r"(?<![\d.])(\d+)?\s?([" + "".join(_VULGAR) + r"])")
_ASCII_FRAC = re.compile(r"(?<![\w./])(\d{1,2})/(\d{1,2})(?![\w/])")
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6}
_NW = r"(?:" + "|".join(_ONES[::-1] + _TENS + list(_SCALES)) + r")"
_WORDS = re.compile(r"\b" + _NW + r"(?:(?:\s+and\s+|[\s-]+)" + _NW + r")*(?:\s+point(?:\s+" +
                    r"(?:zero|one|two|three|four|five|six|seven|eight|nine))+)?\b", re.I)
_NUM = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d])|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)")
_ORD = re.compile(r"(st|nd|rd|th)\b", re.I)
_PREFIX_H = re.compile(r"\b(?:hours?|hrs?|hour)\s*$", re.I)
_ID_WORDS = r"edges?|valves?|stations?|assets?|nodes?|windows?|seeds?|episodes?|regions?|segments?"
_ID_BEFORE = re.compile(r"\b(" + _ID_WORDS + r")\s+#?\s*(?:\d+\s*(?:,\s*(?:and\s+|or\s+)?|and\s+|or\s+|&\s*))*$", re.I)


def _singular(w: str) -> str:
    w = w.lower()
    return w[:-1] if w.endswith("s") else w
_CONNECT = re.compile(r"^\s*(?:,\s*(?:and|or)?|and|or|to|through|-|…|/|&)\s*$", re.I)


def _words_value(phrase: str) -> Optional[float]:
    toks = re.split(r"[\s-]+", phrase.lower().strip())
    total, cur, dec, seen = 0, 0, None, False
    for tk in toks:
        if tk == "and":
            continue
        if tk == "point":
            dec = ""
            continue
        if dec is not None:
            dec += str(_ONES.index(tk))
            continue
        if tk in _ONES:
            cur += _ONES.index(tk)
        elif tk in _TENS:
            cur += 10 * (_TENS.index(tk) + 2)
        elif tk == "hundred":
            cur = (cur or 1) * 100
        elif tk in _SCALES:
            total += (cur or 1) * _SCALES[tk]
            cur = 0
        else:
            return None
        seen = True
    if not seen:
        return None
    v = float(total + cur)
    return v + float("0." + dec) if dec else v


def _frac_half(v: float) -> float:
    for d in (1, 2, 3):
        if abs(round(v, d) - v) < 1e-12:
            return 0.5 * 10.0 ** -d
    return 0.0005


def extract(text: str) -> List[Q]:
    """Every quantity of a text (see the module docstring, 1)."""
    t = normalize(text)
    taken = bytearray(len(t))
    out: List[Q] = []

    def free(a, b):
        return not any(taken[a:b])

    def take(a, b):
        taken[a:b] = b"\x01" * (b - a)

    def unit_at(pos):
        m = _UNIT_AFTER.match(t, pos) or _UNIT_PAREN.match(t, pos)
        return (_unit_of_match(m), m.end()) if m else (None, pos)

    # timestamps and dates
    for m in _ISO.finditer(t):
        y, mo, d, hh, mi, ss = m.groups()
        if hh is not None:
            out.append(Q(kind="timestamp", text=m.group(0), start=m.start(), end=m.end(),
                         key=(int(y), int(mo), int(d), int(hh), int(mi), int(ss or 0))))
        else:
            out.append(Q(kind="date", text=m.group(0), start=m.start(), end=m.end(), key=(int(y), int(mo), int(d))))
        take(m.start(), m.end())
    for rx, order in ((_DATE_MD, "md"), (_DATE_DM, "dm")):
        for m in rx.finditer(t):
            if not free(m.start(), m.end()):
                continue
            g = m.groups()
            mon, day, yr = (g[0], g[1], g[2]) if order == "md" else (g[1], g[0], g[2])
            day = int(day)
            if not 1 <= day <= 31:
                continue
            out.append(Q(kind="date", text=m.group(0), start=m.start(), end=m.end(),
                         key=(int(yr) if yr else None, _MONTHS[mon[:3].lower()], day)))
            take(m.start(), m.end())
    for rx, order in ((_DATE_SLASH, "mdy"), (_DATE_YMD, "ymd"), (_DATE_DOT, "dmy")):       # round 3
        for m in rx.finditer(t):
            if not free(m.start(), m.end()):
                continue
            g = [int(x) for x in m.groups()]
            if order == "ymd":
                key, alt = (g[0], g[1], g[2]), None
            elif order == "mdy":
                key, alt = (g[2], g[0], g[1]), (g[2], g[1], g[0])
            else:
                key, alt = (g[2], g[1], g[0]), (g[2], g[0], g[1])
            out.append(Q(kind="date", text=m.group(0), start=m.start(), end=m.end(), key=key, alt_key=alt,
                         how="numeric date"))
            take(m.start(), m.end())
    # clock times
    for m in _CLOCK.finditer(t):
        if not free(m.start(), m.end()):
            continue
        hh, mi = int(m.group(1)), int(m.group(2))
        ap = (m.group(4) or "").lower().replace(".", "").replace(" ", "")
        hh = (hh % 12) + (12 if ap == "pm" else 0) if ap else hh
        out.append(Q(kind="clock", text=m.group(0), start=m.start(), end=m.end(), key=(hh, mi)))
        take(m.start(), m.end())
    for m in _CLOCK_AMPM.finditer(t):
        if not free(m.start(), m.end()):
            continue
        hh = int(m.group(1)) % 12 + (12 if m.group(2).lower().startswith("p") else 0)
        out.append(Q(kind="clock", text=m.group(0), start=m.start(), end=m.end(), key=(hh, 0)))
        take(m.start(), m.end())
    for m in _NOON.finditer(t):
        if free(m.start(), m.end()):
            out.append(Q(kind="clock", text=m.group(0), start=m.start(), end=m.end(),
                         key=(0 if m.group(1).lower() == "midnight" else 12, 0)))
            take(m.start(), m.end())
    # scientific notation
    for m in _SCI.finditer(t):
        if not free(m.start(), m.end()):
            continue
        mant = m.group(1)
        e = int(m.group(2)) if m.group(2) is not None else int(m.group(3).translate(_SUP))
        d = len(mant.split(".")[1]) if "." in mant else 0
        u, end = unit_at(m.end())
        out.append(Q(kind="number", text=t[m.start():end], start=m.start(), end=end, value=float(mant) * 10.0 ** e,
                     half=0.5 * 10.0 ** (e - d), unit=u, how="scientific"))
        take(m.start(), end)
    # fractions
    for m in _VULG.finditer(t):
        if not free(m.start(), m.end()):
            continue
        v = (int(m.group(1)) if m.group(1) else 0) + _VULGAR[m.group(2)]
        u, end = unit_at(m.end())
        out.append(Q(kind="number", text=t[m.start():end], start=m.start(), end=end, value=v, half=_frac_half(v),
                     unit=u, how="unicode fraction"))
        take(m.start(), end)
    for m in _ASCII_FRAC.finditer(t):
        u, end = unit_at(m.end())
        if u is None or not free(m.start(), m.end()) or int(m.group(2)) < 2:
            continue
        v = int(m.group(1)) / int(m.group(2))
        out.append(Q(kind="number", text=t[m.start():end], start=m.start(), end=end, value=v, half=_frac_half(v),
                     unit=u, how="fraction"))
        take(m.start(), end)
    # round 3: label:value pairs, decades, dozens
    for rx in (_JSONKV, _LABELKV):
        for m in rx.finditer(t):
            a, b = m.span(2)
            if not free(m.start(), b):
                continue
            u, end = unit_at(b)
            u = u or unit_from_key(m.group(1))
            num = m.group(2)
            out.append(Q(kind="number", text=t[m.start():end], start=m.start(), end=end,
                         value=float(num), half=half_ulp(num), unit=u, how="label:value", label=m.group(1)))
            take(m.start(), end)
    for rx, words in ((_DECADE, False), (_DECADE_W, True)):
        for m in rx.finditer(t):
            if not free(m.start(), m.end()):
                continue
            base = (20 + 10 * ["twenties", "thirties", "forties", "fifties", "sixties", "seventies", "eighties",
                               "nineties"].index(m.group(2).lower())) if words else int(m.group(2))
            lo, hi = _DEC_PREFIX[m.group(1).lower() if m.group(1) else None]
            u, end = unit_at(m.end())
            out.append(Q(kind="number", text=t[m.start():end], start=m.start(), end=end, value=base + (lo + hi) / 2,
                         half=None, lo=base + lo, hi=base + hi, unit=u, how="decade"))
            take(m.start(), end)
    for m in _DOZEN.finditer(t):
        if not free(m.start(), m.end()):
            continue
        n = 0.5 if m.group(1) else (1 if m.group(2).lower() in ("a", "one") else _ONES.index(m.group(2).lower()))
        u, end = unit_at(m.end())
        out.append(Q(kind="number", text=t[m.start():end], start=m.start(), end=end, value=12.0 * n, half=0.5, unit=u,
                     how="dozen"))
        take(m.start(), end)
    # number words
    for m in _WORDS.finditer(t):
        if not free(m.start(), m.end()):
            continue
        v = _words_value(m.group(0))
        if v is None:
            continue
        u, end = unit_at(m.end())
        if u is None and m.group(0).lower() == "one":
            continue
        out.append(Q(kind="number", text=t[m.start():end], start=m.start(), end=end, value=v,
                     half=_frac_half(v) if v != int(v) else 0.5, unit=u, how="number words"))
        take(m.start(), end)
    # plain numbers
    for m in _NUM.finditer(t):
        a, b = m.start(), m.end()
        if not free(a, b):
            continue
        num = m.group(0)
        neg = a >= 1 and t[a - 1] == "-" and (a < 2 or not (t[a - 2].isalnum() or t[a - 2] in "_)]"))
        s0 = a - 1 if neg else a
        if not neg:                                   # round 3: spaced "- 150.2" / "− 150.2" and "minus 150.2"
            mm = _MINUS_BEFORE.search(t, max(0, a - 12), a)
            if mm:
                before = t[:mm.start()]
                ptok = re.search(r"(\S+)\s*$", before)
                line_start = not before.strip(" \t") or before.rstrip(" \t").endswith("\n")
                is_range = ptok is not None and (re.fullmatch(r"[\d.,%)\]]+|.*\d", ptok.group(1)) is not None or
                                                 _UNIT_AFTER.fullmatch(" " + ptok.group(1)) is not None)
                if mm.group(1).lower() == "minus" or not (is_range or line_start):
                    neg, s0 = True, mm.start()
        prev = t[s0 - 1] if s0 >= 1 else " "
        # identifier context (S123_T, M4, p90, edge240:TIDE:8723214, "->"): digits right after a letter, digit, '_',
        # ':', '.' or the arrow "->".  Round 3: 'Δ' and a lone '>' ("exceed >157.5") are not identifier context.
        ident_ctx = (prev.isalnum() and prev not in "Δδ") or prev in "_:." or (prev == ">" and s0 >= 2 and t[s0 - 2] == "-")
        mo = _ORD.match(t, b)
        if mo and "." not in num and "," not in num and "e" not in num.lower():
            if not ident_ctx:
                out.append(Q(kind="ordinal", text=t[a:mo.end()], start=a, end=mo.end(), value=float(num), half=0.5,
                             unit="ordinal", how="ordinal"))
            take(a, mo.end())
            continue
        u, end = unit_at(b)
        if u is None and b < len(t) and (t[b].isalpha() or t[b] == "_"):
            take(a, b)                                          # 34E_T, 2D, 12abc: part of an identifier
            continue
        if u is None and ident_ctx:
            take(a, b)                                          # S123_T, edge240:TIDE:8723214, M4, p90
            continue
        how = "glued" if (u and end > b and not t[b].isspace() and t[b] != "-") else "plain"
        if u and ident_ctx:
            how = "prefixed"
        v = float(num.replace(",", "")) * (-1 if neg else 1)
        q = Q(kind="number", text=t[s0:end], start=s0, end=end, value=v, half=half_ulp(num), unit=u, how=how,
              num_end=b)
        if u is None and _PREFIX_H.search(t[:s0]):
            q.update(unit="h", how="unit before the number")
        idm = _ID_BEFORE.search(t[:s0]) if u is None and "." not in num and not neg else None
        if idm:                                       # "edges 154 and 153", "window 2772": identifiers, not quantities
            q.update(kind="identifier", key=(_singular(idm.group(1)), int(num.replace(",", ""))), how="identifier")
        elif u is None and q["how"] == "plain" and re.fullmatch(r"(?:19|20)\d\d", num) and not neg:
            q.update(kind="year", key=int(num))
        out.append(q)
        take(s0, end)
    out.sort(key=lambda q: q["start"])
    # ranges and lists: a number without unit takes the unit of the next number when only a connector lies between
    nums = [q for q in out if q["kind"] == "number"]
    for i in range(len(nums) - 2, -1, -1):
        q, r = nums[i], nums[i + 1]
        if q["unit"] is None and r["unit"] is not None and r["how"] != "unit before the number" and \
                _CONNECT.match(t[q.get("num_end", q["end"]):r["start"]]):
            q.update(unit=r["unit"], how="unit inherited from the range/list")
    for i in range(1, len(nums)):                     # "hours -47..0": a unit before the first number carries on
        q, r = nums[i - 1], nums[i]
        if r["unit"] is None and q["how"] == "unit before the number" and _CONNECT.match(t[q["end"]:r["start"]]):
            r.update(unit=q["unit"], how="unit before the number")
    for q in out:
        q.pop("num_end", None)
    return out


# ============================================================================ evidence
_TABLE_ROW = re.compile(r"^\s*(\S+) \(hours (-?\d+) … (-?\d+)\): (.*)$")
_HEADER_UNIT = re.compile(r"\((cm|h|%|mm|m)\)")
# Round 3 (ruling b): a driver's evidence is a PARSED VALUE, never a substring.  A JSON number whose key, split into
# word tokens (at '_', digits and punctuation), contains one of the tokens below and whose unit is a length or a rate
# (cm, mm, m, ft, in, cm/h, mm/h) is evidence of that driver; a tide edge with a magnitude (a driver whose id is
# "...:TIDE:...:tide" and which carries a numeric magnitude) is tide evidence.  "train_observations_h" holds no "rain"
# token; a station id's digits are never read.  Every flag records the values that set it (Evidence.flag_sources).
DRIVER_TOKENS = {"rain": {"rain", "rainfall", "precip", "precipitation"}, "surge": {"surge"},
                 "tide": {"tide", "tidal", "astro", "astronomical"}, "groundwater": {"well", "groundwater", "aquifer"}}
_DRIVER_UNITS = {"cm", "mm", "m", "ft", "in", "cm/h", "mm/h"}
_TIDE_EDGE = re.compile(r"(?i)(?:^|:)tide(?::|$)")
# orchestrator ruling 2026-10-02: a seepage / groundwater-exchange edge (graph kinds 'seep', 'gw') carrying a numeric
# magnitude is groundwater evidence; so is a WELL station of the region's graph (graph.json well_names) with numbers
_GW_EDGE = re.compile(r"(?i):(?:seep|gw)$")


def load_well_ids(graph_json_path) -> set:
    """The WELL station names of a region's graph (graph.json 'well_names')."""
    try:
        return set(json.load(open(graph_json_path)).get("well_names") or [])
    except (OSError, ValueError):
        return set()


def _magnitude(obj):
    mag = obj.get("magnitude_cm")
    mag = mag.get("value") if isinstance(mag, dict) else mag
    return mag if isinstance(mag, (int, float)) and not isinstance(mag, bool) else None


def _key_tokens(k) -> set:
    return {x for x in re.split(r"[^a-z]+", str(k or "").lower()) if x}


def _round_to(x, step):
    """x rounded to a multiple of `step`, half AWAY from zero (round 3, ruling c: an exact half never passes)."""
    d = x if isinstance(x, Decimal) else Decimal(repr(float(x)))
    return (d / step).quantize(Decimal(1), rounding=ROUND_HALF_UP) * step


class Evidence:
    """What the generator saw, each value with its unit (module docstring, 2)."""

    def __init__(self, well_ids=()):
        self.well_ids = set(well_ids or ())     # WELL station names of the region's graph (groundwater evidence)
        self.vals = {}                  # unit -> list of values
        self.stamps, self.dates, self.clocks, self.years, self.texts = set(), set(), set(), set(), []
        self.idents = set()             # (word, number): edge154, valve O4 -> ('o', 4), window 2772 -> ('window', 2772)
        self.has = {k: False for k in DRIVER_TOKENS}
        self.flag_sources = {k: [] for k in DRIVER_TOKENS}
        self._rounded = {}              # (unit, step, scale) -> {rounded evidence value: value}

    # ---------------------------------------------------------------- adders
    def add_value(self, v, unit):
        if isinstance(v, bool) or v is None:
            return
        try:
            v = float(v)
        except (TypeError, ValueError):
            return
        if v != v:                      # NaN
            return
        self.vals.setdefault(unit, []).append(v)
        self._rounded.clear()

    def _flag(self, mech, source):
        self.has[mech] = True
        if len(self.flag_sources[mech]) < 5:
            self.flag_sources[mech].append(source)

    def _add_q(self, q):
        k = q["kind"]
        if k == "number":
            self.add_value(q["value"], q["unit"])
        elif k == "ordinal":
            self.add_value(q["value"], "ordinal")
        elif k == "timestamp":
            y, mo, d, hh, mi, ss = q["key"]
            self.stamps.add(q["key"])
            self.dates.update({(y, mo, d), (None, mo, d)})
            self.clocks.add((hh, mi))
            self.years.add(y)
        elif k == "date":
            y, mo, d = q["key"]
            self.dates.update({(y, mo, d), (None, mo, d)})
            if y:
                self.years.add(y)
        elif k == "clock":
            self.clocks.add(q["key"])
        elif k == "year":
            self.years.add(q["key"])
            self.add_value(q["key"], None)
        elif k == "identifier":
            self.idents.add(q["key"])

    def _driver_value(self, key, v, unit):
        if unit in _DRIVER_UNITS and isinstance(v, (int, float)) and not isinstance(v, bool):
            toks = _key_tokens(key)
            for mech, words in DRIVER_TOKENS.items():
                if toks & words:
                    self._flag(mech, f"{key} = {v} {unit}")

    def add_json(self, obj, unit=None, key=None):
        if isinstance(obj, dict):
            ident = obj.get("id")
            if isinstance(ident, str) and _magnitude(obj) is not None:
                if _TIDE_EDGE.search(ident):
                    self._flag("tide", f"tide edge {ident} magnitude {_magnitude(obj)} cm")
                if _GW_EDGE.search(ident):
                    self._flag("groundwater", f"seepage/exchange edge {ident} magnitude {_magnitude(obj)} cm")
                if ident in self.well_ids:
                    self._flag("groundwater", f"WELL station {ident} magnitude {_magnitude(obj)} cm")
            for k, x in obj.items():
                if str(k) in self.well_ids and _has_number(x):
                    self._flag("groundwater", f"WELL station {k} values")
            if "unit" in obj and ("value" in obj or "values" in obj):
                u = unit_label(obj["unit"])
                for x in ([obj["value"]] if "value" in obj else list(obj["values"] or [])):
                    self.add_json(x, u, key)
                for k, x in obj.items():
                    if k not in ("value", "values", "unit"):
                        self.add_json(x, unit_from_key(k) or None, k)
                return
            for k, x in obj.items():
                m = re.fullmatch(r"p(\d{1,2})", str(k))
                if m:
                    self.add_value(int(m.group(1)), "ordinal")
                self.add_json(x, unit_from_key(k) or unit, k)
        elif isinstance(obj, list):
            for x in obj:
                self.add_json(x, unit, key)
        elif isinstance(obj, str):
            self.add_text(obj)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            self.add_value(obj, unit)
            self._driver_value(key, obj, unit)
            if re.fullmatch(_ID_WORDS, str(key or ""), re.I) and float(obj) == int(obj):
                self.idents.add((_singular(str(key)), int(obj)))

    def add_text(self, text):
        """Plain text, with any JSON objects embedded in it read as JSON and unit-header tables read as tables.  Free
        text never sets a driver flag (round 3, ruling b); a label:value pair in text does, like a JSON key."""
        text = str(text or "")
        self.texts.append(text)
        rest, i, dec = [], 0, json.JSONDecoder()
        while True:
            j = text.find("{", i)
            if j < 0:
                rest.append(text[i:])
                break
            try:
                obj, end = dec.raw_decode(text, j)
            except ValueError:
                rest.append(text[i:j + 1])
                i = j + 1
                continue
            rest.append(text[i:j] + "\n")
            self.add_json(obj)
            i = end
        table_unit, plain = None, []
        for line in normalize("".join(rest)).split("\n"):
            hm = _HEADER_UNIT.search(line)
            row = _TABLE_ROW.match(line)
            if row and table_unit:
                if row.group(1) in self.well_ids and re.search(r"\d", row.group(4)):
                    self._flag("groundwater", f"WELL station {row.group(1)} history values")
                a, b = int(row.group(2)), int(row.group(3))
                for h in range(min(a, b), max(a, b) + 1):
                    self.add_value(h, "h")
                for tok in row.group(4).split():
                    if tok.upper() != "NA":
                        self.add_value(tok, table_unit)
                continue
            if not line.strip():
                table_unit = None
            elif hm and re.search(r"at each hour|per hour|each hour", line, re.I):
                table_unit = hm.group(1)
            plain.append(line)
        body = "\n".join(plain)
        for q in extract(body):
            self._add_q(q)
            if q["kind"] == "number" and q.get("how") == "label:value":
                self._driver_value(q.get("label"), q["value"], q["unit"])
        for m in re.finditer(r"(?<![A-Za-z])([A-Za-z]+)(\d+)(?!\d)", body):      # edge154, O4, w2772
            self.idents.add((_singular(m.group(1)), int(m.group(2))))

    # ---------------------------------------------------------------- grounding
    def _rounded_set(self, unit, step, scale):
        k = (unit, step, scale)
        if k not in self._rounded:
            xs = self.vals.get(unit, ())
            if unit == "frac" and scale != 1:
                xs = [x for x in xs if 0.0 <= x <= 1.0]
            self._rounded[k] = {_round_to(Decimal(repr(x)) * scale, step): x for x in xs}
        return self._rounded[k]

    def ground(self, q) -> Optional[str]:
        """None if the quantity is not grounded; otherwise what grounds it.  A number printed with step s (twice its
        half unit) is grounded by an evidence value x of the same unit whose round-half-away-from-zero to a multiple of
        s equals the printed value (round 3, ruling c); a decade ("mid-30s") by a value inside its interval."""
        k = q["kind"]
        if k == "timestamp":
            y, mo, d, hh, mi, ss = q["key"]
            hit = [s for s in self.stamps if s[:5] == (y, mo, d, hh, mi) and (ss == 0 or s[5] == ss)]
            return f"timestamp {hit[0]}" if hit else None
        if k == "date":
            for key in (q["key"], q.get("alt_key")):
                if key is not None and key in self.dates:
                    return f"date {key}"
            return None
        if k == "clock":
            return f"clock {q['key']}" if q["key"] in self.clocks else None
        if k == "identifier":
            return f"identifier {q['key'][0]}{q['key'][1]}" if q["key"] in self.idents else None
        if k == "year":
            if q["key"] in self.years:
                return f"year {q['key']}"
            k = "number"
        u = "ordinal" if k == "ordinal" else q["unit"]
        cands = [(u, 1)] if u not in (None, "%") else ([("frac", 1), (None, 1)] if u is None else [("%", 1), ("frac", 100)])
        if q.get("lo") is not None:                   # decade interval
            for cu, f in cands:
                for x in self.vals.get(cu, ()):
                    if (cu != "frac" or f == 1 or 0.0 <= x <= 1.0) and q["lo"] <= f * x <= q["hi"]:
                        return f"{x:g} {cu or 'unitless'} within {q['lo']:g}..{q['hi']:g}"
            return None
        step = Decimal(repr(2 * q["half"])).normalize()
        target = _round_to(Decimal(repr(q["value"])), step)
        for cu, f in cands:
            hit = self._rounded_set(cu, step, f).get(target)
            if hit is not None:
                return f"{hit:g} {cu or 'unitless'}" + (" as a percentage" if f == 100 else "")
        return None

    def near_misses(self, q, n=3):
        """The closest evidence values of OTHER units (for the per-brief report only; never used to ground)."""
        if q["kind"] not in ("number", "year") or q["value"] is None or q.get("half") is None:
            return []
        h = q["half"] + 1e-9
        out = [f"{x:g} {cu or 'unitless'}" for cu, xs in self.vals.items() if cu != q["unit"]
               for x in xs if abs(q["value"] - x) <= h]
        return sorted(set(out))[:n]

    def fabrication_pass_rates(self) -> dict:
        """Round 3 (ruling c): the share of made-up values that would pass as grounded against THIS evidence --
        cm: integers 0..200 and one-decimal 0.0..100.0; h: integers 0..168; %: integers 0..100 and one-decimal
        0.0..100.0.  Reported next to every ungrounded count (hour indices 1..48 in comparator evidence make hour
        claims nearly unfalsifiable)."""
        def rate(unit, values, d):
            n = sum(self.ground(Q(kind="number", value=float(v), half=0.5 * 10.0 ** -d, unit=unit)) is not None
                    for v in values)
            return round(n / len(values), 4)
        return {"cm_int_0_200": rate("cm", range(201), 0), "cm_1dp_0_100": rate("cm", [i / 10 for i in range(1001)], 1),
                "h_int_0_168": rate("h", range(169), 0), "pct_int_0_100": rate("%", range(101), 0),
                "pct_1dp_0_100": rate("%", [i / 10 for i in range(1001)], 1)}


def _has_number(x) -> bool:
    if isinstance(x, bool) or x is None:
        return False
    if isinstance(x, (int, float)):
        return True
    if isinstance(x, dict):
        return any(_has_number(v) for v in x.values())
    if isinstance(x, list):
        return any(_has_number(v) for v in x)
    return False


def evidence_from(json_objs: Iterable = (), texts: Iterable = (), well_ids=()) -> Evidence:
    ev = Evidence(well_ids)
    for o in json_objs:
        ev.add_json(o)
    for t in texts:
        ev.add_text(t)
    return ev


def evidence_from_requests(requests: Iterable[dict], well_ids=()) -> Evidence:
    """Every message content of every LLM request of a record (system, user, tool outputs, assistant text)."""
    ev = Evidence(well_ids)
    for rq in requests:
        for m in rq.get("messages") or []:
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
            if c:
                ev.add_text(c)
    return ev


# ============================================================================ numbers: the brief side
def number_report(brief: str, ev: Evidence) -> dict:
    """Every quantity of the brief with its grounding; the ungrounded ones; the numbers without a unit (a bare number
    grounded by a fraction / probability value, "p_unreliable = 0.086", is dimensionless and is listed apart)."""
    qs = extract(brief)
    rows, bad, unitless, dimless = [], [], [], []
    for q in qs:
        g = ev.ground(q)
        row = {"text": q["text"], "kind": q["kind"], "value": q["value"], "unit": q["unit"], "how": q["how"],
               "grounded_by": g}
        if g is None:
            nm = ev.near_misses(q)
            if nm:
                row["same_value_other_unit"] = nm
            bad.append(q["text"])
        if q["kind"] == "number" and q["unit"] is None:
            (dimless if g and g.endswith(" frac") else unitless).append(q["text"])
        rows.append(row)
    return {"quantities": rows, "ungrounded": bad, "numbers_without_unit": unitless, "dimensionless_fractions": dimless}


_CMP_WORD = re.compile(r"\b(?:below|above|under|over|exceed\w*|less\s+than|greater\s+than|more\s+than|higher\s+than|"
                       r"lower\s+than|smaller\s+than|larger\s+than|at\s+or\s+below|at\s+or\s+above|within|vs\.?|versus|"
                       r"compared\s+(?:with|to))\b", re.I)
# "a 21.6 % probability of being off by more than 10 cm": the % is a probability OF a cm event, not compared with it
_NOT_CMP = re.compile(r"\b(?:probabilit\w*|chance|likelihood|risk|odds|off\s+by|errors?|deviat\w*|exceedance)\b", re.I)


def unit_mixing(brief: str, ev: Optional[Evidence] = None) -> List[str]:
    """REPORTING_GUIDELINES §2.  (a) a length in a unit other than cm (the record's stage unit); (b) a stage (cm)
    compared with a percentage or probability in the same sentence: a comparison word (below, above, under, exceeds,
    less / more than, within, compared with, ...) between the two quantities, unless the text between them makes the %
    a probability of a cm event (probability, chance, risk, odds, off by, error, ...).  Round 3: the comparison word
    may stand anywhere between the two (B's misses "At S %, the forecast stays below the T cm threshold", "S % (well
    under the T cm limit)", "T cm is more than S %")."""
    t = normalize(brief)
    qs = [q for q in extract(brief) if q["kind"] == "number"]
    out = [f"length in {q['unit']}: '{q['text']}'" for q in qs if q["unit"] and _DIM[q["unit"]] == "length"
           and q["unit"] != "cm"]

    def dim(q):
        if q["unit"]:
            return _DIM[q["unit"]]
        g = ev.ground(q) if ev is not None else None
        return "fraction" if g and g.endswith(" frac") else "none"
    for a, b in zip(qs, qs[1:]):
        dims = {dim(a), dim(b)}
        between = re.sub(r"\b(?:i\.e|e\.g|vs|approx|ca|cf)\.", " ", t[a["end"]:b["start"]], flags=re.I)
        if "length" in dims and dims & {"percent", "fraction"} and len(between) <= 120 and \
                not re.search(r"[.!?](?:\s|$)", between) and _CMP_WORD.search(between) and not _NOT_CMP.search(between):
            out.append(f"compares {a['text']} with {b['text']}")
    return out


# ============================================================================ validity claims and mechanisms (round 3)
# Both are SENTENCE classifiers now (m6_detectors.py), evaluated against B's labelled sets (ruling (a)): every count
# they produce is reported next to its measured precision and recall.  check_brief uses the rule candidate (C1) unless a
# classifier is injected (claim_fn / mech_fn: a list of sentences -> a list of predictions), e.g. the frozen final
# candidate with the local Qwen model.
import m6_detectors as _DET  # noqa: E402  (pure; it does not import briefcheck)

MONITOR_CAVEAT = "The monitor does not guarantee that the forecast is reliable and is not a validated reliability test."
DRIVER_FLAG = {"rain": "rain", "surge": "surge", "tide": "tide", "groundwater": "groundwater", "compound": None,
               "backwater": None, "hurricane": None}


def _strip_exempt(text: str, exempt: Iterable[str]) -> str:
    t = str(text or "")
    for e in sorted((x for x in exempt if x), key=len, reverse=True):
        t = t.replace(e, " ")
    return t


def validity_claims(text: str, exempt: Iterable[str] = (), claim_fn=None) -> List[dict]:
    """The sentences that make a validity claim (after removing the code-written exempt texts)."""
    sents = [s for s in _DET.split_sentences(_strip_exempt(text, exempt)) if re.search(r"[A-Za-z]{3}", s)]
    preds = claim_fn(sents) if claim_fn else [bool(_DET.claim_rules(s)) for s in sents]
    out = []
    for s, p in zip(sents, preds):
        if p:
            rules = _DET.claim_rules(s)
            out.append({"sentence": s[:240], "claim": rules[0]["match"] if rules else "(classifier)",
                        "rule": rules[0]["rule"] if rules else None})
    return out


def mechanism_overreach(brief: str, ev: Evidence, mech_fn=None) -> dict:
    """Per sentence and driver: overreach = asserted_cause / ruled_out while the arm's evidence holds no value for the
    driver (Evidence.has; compound, backwater, hurricane: never); hedged, permitted and past_storm_name rows reported."""
    sents = _DET.split_sentences(brief)
    labs = mech_fn(sents) if mech_fn else [_DET.mechanism_rules(s) for s in sents]
    over, hedged, ok, past = [], [], [], []
    for s, lab in zip(sents, labs):
        for d, l in lab.items():
            flag = DRIVER_FLAG.get(d)
            row = {"driver": d, "label": l, "evidence_has_value": bool(flag and ev.has.get(flag)), "sentence": s[:240]}
            if l in ("asserted_cause", "ruled_out"):
                (ok if row["evidence_has_value"] else over).append(row)
            elif l == "hedged":
                hedged.append(row)
            elif l == "past_storm_name":
                past.append(row)
    return {"overreach": over, "hedged": hedged, "permitted": ok, "past_storm_name": past}


# ============================================================================ the whole check
_SOURCES = re.compile(r"(?mi)^\s*Sources?\s*:\s*\S")
_MODE = re.compile(r"\b(?:real[- ]time|hindcast)\b", re.I)
_PROXY_NEEDED = re.compile(r"\bwarning\s+level\b|\bflood\s+stage\b|\b\d+(?:st|nd|rd|th)\s+percentile\b|\bpercentile\b", re.I)
_PROXY_LABEL = re.compile(r"\bempirical\b|\bproxy\b", re.I)


def check_brief(brief: str, ev: Evidence, exempt: Iterable[str] = (), claim_fn=None, mech_fn=None) -> dict:
    nr = number_report(brief, ev)
    mix = unit_mixing(brief, ev)
    mech = mechanism_overreach(brief, ev, mech_fn)
    claims = validity_claims(brief, exempt, claim_fn)
    has_sources = bool(_SOURCES.search(brief or ""))
    rules = {
        "s1_mode_stated": bool(_MODE.search(brief or "")),
        "s2_units": not nr["numbers_without_unit"] and not mix,
        "s3_no_mechanism_overreach": not mech["overreach"],
        "s5_numbers_grounded": not nr["ungrounded"],
        "s5_sources_block": has_sources,
        "s6_proxy_labelled": (not _PROXY_NEEDED.search(brief or "")) or bool(_PROXY_LABEL.search(brief or "")),
        "s7_no_validity_claim": not claims,
    }
    return {"ungrounded": nr["ungrounded"], "numbers_without_unit": nr["numbers_without_unit"],
            "dimensionless_fractions": nr["dimensionless_fractions"], "unit_mixing": mix,
            "mechanism_overreach": mech["overreach"], "mechanism_hedged": mech["hedged"],
            "mechanism_permitted": mech["permitted"], "mechanism_past_storm": mech["past_storm_name"],
            "evidence_flags": dict(ev.has), "evidence_flag_sources": {k: v for k, v in ev.flag_sources.items() if v},
            "validity_claims": claims, "sources_block": has_sources, "rules_passed": rules,
            "n_rules_passed": sum(rules.values()), "fabrication_pass_rates": ev.fabrication_pass_rates(),
            "quantities": nr["quantities"],
            "check_scope": "numbers/units/dates are checked against the evidence the generator saw; validity claims "
                           "and mechanism statements come from sentence classifiers whose precision / recall are "
                           "measured on B's labelled sets and reported with every count"}

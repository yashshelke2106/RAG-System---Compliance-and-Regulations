"""Parse figures in compliance text so an answer can be compared with its source.

Handles what a plain digit regex gets wrong: thousands separators in Western and
Indian style (10,000 / 10,00,000), scale words (lakh, crore, million), number words
(twenty-five, five hundred thousand), currencies, percentages and time units.

Time is normalised only where the conversion is exact: weeks/days/hours to hours, and
years to months. "30 days" and "one month" stay different, and so do business days and
calendar days, because in a filing deadline they are.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_SCALES = {"hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000,
           "million": 1_000_000, "crore": 10_000_000, "crores": 10_000_000, "billion": 1_000_000_000}

_alt = lambda words: "|".join(sorted(words, key=len, reverse=True))  # noqa: E731
_WORD = f"(?:{_alt([*_UNITS, *_TENS, *_SCALES])})"
_DIGITS = r"\d+(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
# Not inside identifiers or dotted references: "SHA256", "4.2.1".
_NUM = re.compile(
    rf"(?<![\w.,])(?:(?P<digits>{_DIGITS})(?![A-Za-z_\d]|[.,]\d)(?:[\s-]+(?P<scale>{_alt(_SCALES)})\b)?"
    rf"|(?P<words>{_WORD}(?:(?:\s*-\s*|\s+(?:and\s+)?){_WORD})*)\b)", re.I)

_CURRENCY = {"$": "usd", "us$": "usd", "usd": "usd", "dollar": "usd", "dollars": "usd", "€": "eur", "eur": "eur",
             "euro": "eur", "euros": "eur", "₹": "inr", "rs": "inr", "rs.": "inr", "inr": "inr", "rupee": "inr",
             "rupees": "inr", "£": "gbp", "gbp": "gbp"}
_PREFIX = re.compile(r"((?:US\$|USD|EUR|INR|GBP|Rs\.?|Rupees|[$€₹£])(?:\s*/\s*(?:USD|EUR|INR|GBP|[$€₹£]))*)\s*$", re.I)
# FATF style, "USD/EUR 1 000". Only right after a currency: elsewhere a space separates two numbers.
_SPACED = re.compile(r"(?<=(?:USD|EUR|INR|GBP)[ \u00a0])\d{1,3}(?:[ \u00a0]\d{3})+(?!\d)")
_SUFFIX = re.compile(
    r"^(?:\s*\(\s*[\w,\s-]{1,30}\))?[\s-]*(?:(?P<pct>%|per\s?cent\b|percent\b)"
    r"|(?P<cur>dollars?|rupees?|euros?|USD|EUR|INR|GBP)\b"
    r"|(?:(?P<qual>calendar|business|working|banking)[\s-]+)?(?P<time>minute|hour|day|week|month|year)s?\b)", re.I)
# "five to ten years", "60 or 90 days": the first figure shares the second one's unit.
_RANGE = re.compile(r"^\s*(?:to|and|or|-|–|—)\s*$", re.I)
_TIME = {"minute": ("hours", 1 / 60), "hour": ("hours", 1), "day": ("hours", 24), "week": ("hours", 168),
         "month": ("months", 1), "year": ("months", 12)}

# Formulas aren't figures to check: \\(2^n-1\\), $$...$$, "n^1.58".
_MATH = re.compile(r"\\\(.*?\\\)|\\\[.*?\\\]|\$\$.*?\$\$|\^\s*\{?-?[\d.]+\}?", re.S)
# A footnote number glued to a figure by PDF extraction: "up to $500,000.12 Any property ...".
# Only where a new sentence follows, so "$1,234.56 per day" is left alone.
_GLUED_FOOTNOTE = re.compile(r"(\d{1,3}(?:,\d{2,3})+)\.(\d{1,3})(?=\s+[A-Z(]|\s*$)")

# "on the 31st day" is a deadline. Small ordinals are left out: they are as often written "first" or "second".
_ORDINAL = re.compile(r"\b(\d{2,})(?:st|nd|rd|th)\b")

# Not quantities: citation markers, section/page references, numbered-list bullets.
_NOISE = re.compile(r"\[\d+\]|§\s*\d+(?:\.\d+)*|\b(?:pages?|sections?|paragraphs?|recommendations?)\s+\d+(?:\.\d+)*"
                    r"|(?m:^\s*\d{1,2}[.)]\s)", re.I)


@dataclass(frozen=True)
class Quantity:
    raw: float                             # number as written: 5 for "five years"
    value: float                           # normalised: 60 (months)
    units: frozenset[str] = frozenset()    # "USD/EUR 15,000" carries both currencies
    is_word: bool = False

    @property
    def is_money(self) -> bool:
        return bool(self.units & set(_CURRENCY.values()))


def _word_value(text: str) -> float:
    total, current = 0, 0
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in _UNITS:
            current += _UNITS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w in _SCALES:
            total += max(current, 1) * _SCALES[w]
            current = 0
    return float(total + current)


def _units_of(before: str, after: str) -> tuple[frozenset[str], float]:
    if m := _PREFIX.search(before):
        return frozenset(_CURRENCY[p.strip().lower()] for p in m.group(1).split("/")), 1
    m = _SUFFIX.match(after)
    if not m:
        return frozenset(), 1
    if m.group("pct"):
        return frozenset({"percent"}), 1
    if m.group("cur"):
        return frozenset({_CURRENCY[m.group("cur").lower()]}), 1
    word = m.group("time").lower()
    if word == "day" and (m.group("qual") or "").lower() in ("business", "working", "banking"):
        return frozenset({"business_days"}), 1
    unit, factor = _TIME[word]
    return frozenset({unit}), factor


def quantities(text: str) -> list[Quantity]:
    text = _ORDINAL.sub(r"\1", _NOISE.sub(" ; ", _MATH.sub(" ; ", text)))
    text = _SPACED.sub(lambda m: m.group(0).replace(" ", ",").replace("\u00a0", ","), text)
    found = []
    for m in _NUM.finditer(text):
        if m.group("digits"):
            raw = float(m.group("digits").replace(",", "")) * _SCALES.get((m.group("scale") or "").lower(), 1)
        else:
            raw = _word_value(m.group("words"))
        units, factor = _units_of(text[max(0, m.start() - 16):m.start()], text[m.end():m.end() + 50])
        found.append([m, raw, units, factor])
    for left, right in zip(reversed(found[:-1]), reversed(found[1:])):
        if not left[2] and right[2] and _RANGE.match(text[left[0].end():right[0].start()]):
            left[2], left[3] = right[2], right[3]
        elif left[2] and not right[2] and _RANGE.match(text[left[0].end():right[0].start()]):
            right[2], right[3] = left[2], left[3]        # "$5,000 to 10,000"
    return [Quantity(raw, round(raw * factor, 6), units, bool(m.group("words"))) for m, raw, units, factor in found]


def is_grounded(q: Quantity, source: list[Quantity]) -> bool:
    """True if `source` states the same figure in a compatible unit."""
    for s in source:
        if q.units and s.units:
            if q.units & s.units and abs(q.value - s.value) < 1e-3:
                return True
        elif abs(q.raw - s.raw) < 1e-6:
            # A bare "10" in the source (a list or article number) must not vouch for
            # "10 years"; a bare 50,000 in a table is accepted for an amount of money.
            if not q.units or (q.is_money and s.raw >= 1000):
                return True
    return False


def ungrounded(answer: str, source_text: str) -> list[float]:
    # Read a possible glued footnote both ways: the source may really say $500,000.12.
    source = quantities(source_text) + quantities(_GLUED_FOOTNOTE.sub(r"\1. ", source_text))
    # "one of the duties" is not a figure; "one year" is.
    claims = [q for q in quantities(answer) if q.units or not (q.is_word and q.raw == 1)]
    return sorted({q.raw for q in claims if not is_grounded(q, source)})

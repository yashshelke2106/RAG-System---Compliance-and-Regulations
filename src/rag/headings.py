"""Which lines of a document are headings, and which section each line belongs to.

Regulations and books are organised differently, so there are three kinds of heading:

  named     "Suspicious Activity Reporting — Overview" (FFIEC), "Interpretive Note to
            Recommendation 10" (FATF), "Annex II", "Appendix G: Structuring". Numbered
            lines inside one are steps, footnotes or sub-paragraphs, not sections.
  chapter   "Chapter VI – Customer Due Diligence" (RBI). Its numbered paragraphs are the
            sections, because that is how RBI cites them: paragraph 42.
  numbered  "4.1 Composing neural networks", "10. Customer due diligence".

A numbered title has to look like one (capital letter, short, no equation, not a whole
sentence), so footnotes ("16 Id."), list items and numeric tables aren't taken for headings.
"""
from __future__ import annotations

import re

_NUMBERED = re.compile(r"^(?:§\s*)?(\d{1,3}(?:\.\d{1,3}){0,3})(\.?)\s+([A-Z][^=<>|]{2,90}?)\s*\*?$")
_MANUAL = re.compile(r"^([A-Z][A-Za-z0-9 ,/'&().\-]{3,90}?)\s+[—–-]\s+(Overview|Examination Procedures)$")
_NOTE = re.compile(r"^INTERPRETIVE NOTE TO (RECOMMENDATIONS?) (\d+(?:\s+AND\s+\d+)?)$")
_APPENDIX = re.compile(r"^(Appendix|Annex|APPENDIX|ANNEX)[\s–—-]*([A-Z]{1,2}|[IVX]+|\d+)\s*(?:[:–—-]\s*(\S.{2,90}?))?$")
_BACK_MATTER = re.compile(r"^(?:GENERAL GLOSSARY|GLOSSARY|TABLE OF ACRONYMS|LEGAL BASIS OF REQUIREMENTS\b.*"
                          r"|Bibliography|References)$")
_CHAPTER = re.compile(r"^(?:Chapter|CHAPTER)\s+([IVXLC]+|\d+)\s*[–—:-]\s*(\S.{2,90}?)\s*[-–—]?$")
_PARAGRAPH = re.compile(r"^(\d{1,3})\.\s+(\S.*)$")                      # "28. Notwithstanding anything ..."
_SUBPARAGRAPH = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){1,3})\.?\s+([A-Z(“\"].*)$")        # "4.4 The CNO may also ..."
_ALONE = re.compile(r"^(?:\d{1,3}\.|\d{1,3}(?:\.\d{1,3}){1,3}\.?|Chapter \d{1,3}|Appendix [A-Z])$")
_LEADER = re.compile(r"(?:\.\s*){5,}|…{2,}")                             # "Risk factors ........ 21"
RUNNING_HEAD = re.compile(r"^\d{1,3}(?:\.\d{1,3})*\.?\s+[A-Z].{2,90}?\s+\d{1,4}$")   # "8.4 Double descent 129"


def numbered_heading(line: str) -> tuple[str, str] | None:
    """("4.1", "Composing neural networks"), or None if the line doesn't look like a title."""
    m = _NUMBERED.match(line)
    if not m or len(line) > 110 or RUNNING_HEAD.match(line):
        return None
    number, stop, title = m.groups()
    words, letters = len(title.split()), sum(ch.isalpha() for ch in title)
    if title.endswith((".", ",", ";", ":")) or words > 14 or letters < 0.6 * len(title.replace(" ", "")) \
            or re.search(r"\d\s*[+×*/^]\s*\d", title):
        return None
    if not stop and "." not in number and words > 8:          # "33 Refer to the guidance ...": a footnote
        return None
    return number, title


def named_heading(line: str, position: int = 0) -> str | None:
    """The section's name. `position` is the line's place on its page: an appendix starts a
    page, and the same words further down are a cross-reference or a margin note."""
    if m := _MANUAL.match(line):
        return f"{m[1].strip()} — {m[2]}"
    if m := _NOTE.match(line):
        return f"Interpretive Note to {m[1].capitalize()} {m[2].lower()}"
    if (m := _APPENDIX.match(line)) and position < (3 if m[3] else 1) and not _LEADER.search(line):
        return f"{m[1].capitalize()} {m[2]}" + (f": {m[3]}" if m[3] else "")
    if position == 0 and _BACK_MATTER.match(line):
        return line.capitalize()
    return None


def heading_of(line: str) -> str | None:
    """The label a line would get as a heading, taken on its own; None for ordinary text."""
    line = line.strip()
    if m := _CHAPTER.match(line):
        return f"Chapter {m[1]} – {m[2]}"
    if n := numbered_heading(line):
        return f"§{n[0]} {n[1]}"
    return named_heading(line)


def join_split_headings(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Some PDFs put a heading's number and title on two lines: "10." / "Customer due
    diligence *", "Chapter 5" / "Loss functions". They are joined only when a short title is
    followed by a new sentence, so numbered text that wraps is left as it is."""
    out, i = [], 0
    while i < len(lines):
        page, line = lines[i]
        if _ALONE.match(line) and i + 2 < len(lines):
            title, after = lines[i + 1][1], lines[i + 2][1]
            joined = line + {"C": " – ", "A": ": "}.get(line[0], " ") + title
            plain = line[0].isdigit() or not re.search(r"\d", title)
            if title[:1].isupper() and len(title.split()) <= 12 and plain and re.match(r"[A-Z(“\"•\d]", after) \
                    and heading_of(joined):
                out.append((page, joined))
                i += 2
                continue
        out.append((page, line))
        i += 1
    return out


class Outline:
    """Follows a document line by line and keeps track of the section it is in.

    read() returns what the line is: "heading" (a new section), "paragraph" (a new section
    whose text starts on this same line), "repeat" (the section's title again, as a running
    head) or "text"."""

    def __init__(self) -> None:
        self.label = "Front matter"      # "§4.2 Customer Due Diligence", "Annex II §4.4", "Chapter IV"
        self.chapter = ""                # "Chapter IV – Risk Management"
        self._name = ""                  # the named section we are in, if any
        self._last: tuple[int, ...] = ()  # last paragraph number, where paragraphs run on in sequence
        self._list_item = 0

    def read(self, line: str, position: int = 0) -> str:
        if (m := _CHAPTER.match(line)) and not _LEADER.search(line):
            self.chapter, self.label, self._name = f"Chapter {m[1]} – {m[2]}", f"Chapter {m[1]}", ""
            return "heading"
        if name := named_heading(line, position):
            if name == self._name or self._name.endswith(" " + name):      # the second: a title that wraps
                return "repeat"
            self.label = self._name = name
            self._last = ()
            return "heading"
        if self._name:
            return self._read_subparagraph(line)
        if self.chapter and not re.match(r"§\d+\.\d", self.label):
            m = _PARAGRAPH.match(line)
            if m and self._follows((int(m[1]),)):
                self._last, self.label = (int(m[1]),), f"§{m[1]} {m[2]}"
                return "paragraph"
        return self._read_numbered(line)

    def _read_subparagraph(self, line: str) -> str:
        m = _SUBPARAGRAPH.match(line)
        number = tuple(map(int, m[1].split("."))) if m else ()
        if not m or number <= self._last or number[0] > (self._last or (0,))[0] + 1:
            return "text"
        self._last, self.label = number, f"{self._name} §{m[1]}"
        return "paragraph"

    def _follows(self, number: tuple[int]) -> bool:
        """Paragraphs run 1, 2, 3 ... through the chapters, or start again in each one.
        Anything out of sequence is a footnote or a list item."""
        chapter_start = self.label.startswith("Chapter ")
        if not self._last:
            return chapter_start                 # an extract may begin at any paragraph
        return self._last[0] < number[0] <= self._last[0] + 3 or (chapter_start and number[0] == 1)

    def _read_numbered(self, line: str) -> str:
        found = numbered_heading(line)
        if not found:
            return "text"
        number, title = found
        current = re.match(r"§(\d+)(\.\d)?", self.label)
        if "." not in number:
            no, now = int(number), int(current[1]) if current else 0
            if self.chapter:
                return "text"
            if current and current[2] and no == self._list_item + 1:       # "1. ...", "2. ..." inside §1.4
                self._list_item = no
                return "text"
            if no <= now and len(title.split()) > 6:
                return "text"
        label = f"§{number} {title}"
        if label == self.label:
            return "repeat"
        self.label, self._list_item = label, 0
        return "heading"

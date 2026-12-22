"""Section-aware chunking for real-world PDFs (textbooks, regulatory manuals).

Pipeline per document:
  1. clean_text   - map font glyph names to text (e.g. "/one.oldstyle" -> "1", "/R.c2sc"
                    -> "R"), drop table-of-contents dot-leader lines.
  2. body_lines   - remove what isn't content: lines that repeat (digits normalised) on many
                    pages are running headers and footers ("FFIEC BSA/AML Examination Manual
                    61 2/27/2015"), and whole pages of contents or index. They match many
                    questions and answer none.
  3. sections     - headings.Outline follows the document and labels every line, so a
                    citation can say "§42" or "Interpretive Note to Recommendation 10".
  4. split        - sections are split into ~chunk_size-character windows with overlap, never
                    crossing a section boundary and starting at a sentence or word. Each chunk
                    records the page it starts on AND the page it ends on, so citations and
                    page-based evaluation stay correct for multi-page sections.
"""
from __future__ import annotations

import bisect
import re
from collections import Counter
from dataclasses import dataclass

from .headings import RUNNING_HEAD, Outline, heading_of, join_split_headings, named_heading

__all__ = ["PageText", "boilerplate_lines", "chunk_pages", "clean_text", "heading_of"]

_DIGITS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
           "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_GLYPH_DIGIT = re.compile(r"/(zero|one|two|three|four|five|six|seven|eight|nine)\.(?:oldstyle|osf|lf|tf)")
_GLYPH_LETTER = re.compile(r"/([A-Za-z])\.(?:c2sc|sc|smcp|c2sc\d?)")
_GLYPH_OTHER = re.compile(r"/[A-Za-z]+\.(?:oldstyle|sc|c2sc|smcp|alt\d*|ss\d+)")
_DOT_LEADER = re.compile(r"(?:(?:\.\s*){5,}|…{2,}[….\s]*)[A-Z]{0,2}[–-]?\d*\s*$")     # "Scope ........ 12", "…… 21"
_INDEX_PAGE = re.compile(r"^(?:index|contents|table of contents)$", re.I)
_SECTION_NUMBER = re.compile(r"\d{1,2}(?:\.\d{1,2}){1,3}")
_PAGE_NUMBER = re.compile(r"[#\s./()©\uf8e9–-]|V#")
_HEADING_NUMBER = re.compile(r"#\.|#(?:\.#)+")           # "10." or "4.3" alone on a line, digits normalised


@dataclass
class PageText:
    page: int
    text: str


def clean_text(text: str) -> str:
    text = _GLYPH_DIGIT.sub(lambda m: _DIGITS[m.group(1)], text)
    text = _GLYPH_LETTER.sub(lambda m: m.group(1), text)
    text = _GLYPH_OTHER.sub("", text)
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    lines = [ln for ln in text.splitlines() if not _DOT_LEADER.search(ln)]
    return "\n".join(lines)


def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def boilerplate_lines(pages: list[PageText], min_frac: float = 0.03, min_pages: int = 8) -> set[str]:
    """Digit-normalised lines that appear on many pages: running headers/footers."""
    if len(pages) < 10:
        return set()
    counts = Counter()
    for p in pages:
        counts.update({_norm(ln) for ln in p.text.splitlines() if ln.strip()})
    threshold = max(min_pages, int(min_frac * len(pages)))
    furniture = {line for line, n in counts.items() if n >= threshold and len(line) > 1 and _looks_like_furniture(line)}
    # Short ones ("73", "2/27/2015.V2", "THE FATF RECOMMENDATIONS") only count in the page margins.
    margin = Counter()
    for p in pages:
        margin.update(set(_margin_lines(p)))
    for line, n in margin.items():
        number = n >= threshold and not _HEADING_NUMBER.fullmatch(line) and not _PAGE_NUMBER.sub("", line)
        title = n >= 0.2 * len(pages) and len(line) >= 10 and not line.endswith((".", ",", ";", ":"))
        if number or title:
            furniture.add(MARGIN + line)
    return furniture


MARGIN = "margin:"          # prefix marking lines that are furniture only at the top or bottom of a page


def _margin_lines(page: PageText) -> list[str]:
    lines = [_norm(ln) for ln in page.text.splitlines() if ln.strip()]
    return lines[:5] + lines[-3:]


def _looks_like_furniture(line: str) -> bool:
    """Repeated lines worth removing: not bare words like 'Exercises'/'Figure' that are
    real content markers, but long header/footer strings, page-number-ish lines, and
    numbered titles that repeat on many pages (chapter running heads like '#. RECURSION').
    "10." and "4.3" on their own are heading numbers, not page numbers."""
    return (len(line) >= 25 or (not _HEADING_NUMBER.fullmatch(line) and bool(re.fullmatch(r"[#\s./–-]+", line)))
            or bool(re.match(r"^#(\.#)*\.?\s+[A-Z]", line)))


def _running_head_lines(lines: list[str]) -> int:
    """How many of a page's first lines are a running head set on several lines:
    "4.3" / "Deep neural networks" / "45", or "42" / "4" / "Deep neural networks"."""
    if len(lines) < 4:
        return 0
    a, b, c = lines[:3]
    if _SECTION_NUMBER.fullmatch(a) and b[:1].isupper() and re.fullmatch(r"\d{1,4}", c):
        return 3
    if re.fullmatch(r"\d{1,4}", a) and re.fullmatch(r"\d{1,2}", b) and c[:1].isupper() and len(c.split()) <= 8:
        return 3
    return 0


def body_lines(pages: list[PageText]) -> list[tuple[int, str]]:
    """(page, line) pairs of the actual content, so page numbers survive splitting."""
    cleaned = [PageText(p.page, clean_text(p.text)) for p in pages]
    furniture = boilerplate_lines(cleaned)
    out: list[tuple[int, str]] = []
    for original, page in zip(pages, cleaned):
        raw = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        raw = raw[_running_head_lines(raw):]
        kept = []
        for i, line in enumerate(raw):
            norm, top, bottom = _norm(line), i < 5, i >= len(raw) - 3
            repeated = norm in furniture or ((top or bottom) and MARGIN + norm in furniture)
            running = (i < 2 or bottom) and RUNNING_HEAD.match(line)
            if named_heading(line) or not (repeated or running):      # Outline tells a title from its repeats
                kept.append(line)
        contents = sum(bool(_DOT_LEADER.search(ln)) for ln in original.text.splitlines()) >= 5
        if contents or (kept and _INDEX_PAGE.match(kept[0])):
            continue
        out.extend((page.page, line) for line in kept)
    return out


def _split_with_overlap(text: str, size: int, overlap: int) -> list[tuple[int, str]]:
    """Split into ~`size`-char windows (preferring sentence breaks) with `overlap` chars of
    shared context. Returns (start_offset, chunk_text) pairs."""
    n = len(text)
    if n <= size:
        return [(0, text.strip())] if text.strip() else []
    out: list[tuple[int, str]] = []
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("\n"), window.rfind("; "))
            if cut > size * 0.5:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            out.append((start, piece))
        if end >= n:
            break
        start = max(_snap(text, end - overlap, end), start + 1)
    return out


def _snap(text: str, lo: int, hi: int) -> int:
    """First sentence start in text[lo:hi], else the first word start, so that a chunk
    doesn't open in the middle of a word."""
    window = text[max(lo, 0):hi]
    m = re.search(r"(?<=[.;:!?])\s+(?=\S)", window[: int(len(window) * 0.7)]) or re.search(r"\s+(?=\S)", window)
    return max(lo, 0) + m.end() if m else max(lo, 0)


def _sections(lines: list[tuple[int, str]]) -> list[tuple[str, str, list[tuple[int, str]]]]:
    """Group (page, line) pairs into (label, chapter, lines)."""
    outline = Outline()
    out: list[tuple[str, str, list[tuple[int, str]]]] = []
    current: list[tuple[int, str]] = []
    label, chapter, has_text = outline.label, "", False
    page, position = 0, 0
    for new_page, line in lines:
        position = position + 1 if new_page == page else 0
        page = new_page
        kind = outline.read(line, position)
        if kind == "repeat":
            continue
        if kind != "text":
            if has_text:                 # a heading with nothing under it opens the next section instead
                out.append((label, chapter, current))
                current = []
            label, chapter, has_text = outline.label, outline.chapter, False
        has_text = has_text or kind != "heading"
        current.append((page, line))
    if current:
        out.append((label, chapter, current))
    return out


def chunk_pages(pages: list[PageText], chunk_size: int, chunk_overlap: int) -> list[dict]:
    """Turn page texts into section-tagged chunks: {text, section, heading, page, page_end}."""
    out: list[dict] = []
    for label, chapter, sec_lines in _sections(join_split_headings(body_lines(pages))):
        text_parts, offsets, page_at = [], [], []
        pos = 0
        for page, line in sec_lines:
            offsets.append(pos)
            page_at.append(page)
            text_parts.append(line)
            pos += len(line) + 1
        heading = chapter if chapter.startswith(label) else " › ".join(filter(None, (chapter, label)))
        for start, piece in _split_with_overlap(" ".join(text_parts), chunk_size, chunk_overlap):
            first = page_at[max(0, bisect.bisect_right(offsets, start) - 1)]
            last = page_at[max(0, bisect.bisect_right(offsets, start + len(piece) - 1) - 1)]
            out.append({"text": piece, "section": _short_label(label), "heading": heading[:160],
                        "page": first, "page_end": last})
    return out


def _short_label(label: str) -> str:
    """'§4.2 Customer Due Diligence' -> '§4.2'; other titles are kept (truncated)."""
    m = re.match(r"^(§\d+(?:\.\d+)*)\b", label)
    return m.group(1) if m else label[:80]

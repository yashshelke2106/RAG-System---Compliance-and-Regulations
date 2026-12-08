"""Section-aware chunking for real-world PDFs (textbooks, regulatory manuals).

Pipeline per document:
  1. clean_text      - map font glyph names to text (e.g. "/one.oldstyle" -> "1",
                       "/R.c2sc" -> "R"), drop table-of-contents dot-leader lines.
  2. boilerplate     - lines that repeat (digits normalised) on many pages are running
                       headers/footers ("FFIEC BSA/AML Examination Manual 61 2/27/2015",
                       licence footers) and are removed so they don't pollute chunks.
  3. headings        - numbered headings ("4.1 Composing neural networks", "10. Customer
                       due diligence") and manual-style titles ("Suspicious Activity
                       Reporting — Overview") start a new section. A title must look like
                       a title (starts with a capital, short, not an equation) to avoid the
                       false positives equations and numeric tables produce.
  4. split           - sections are split into ~chunk_size-character windows with overlap,
                       never crossing a section boundary. Each chunk records the page it
                       starts on AND the page it ends on, so citations and page-based
                       evaluation stay correct for multi-page sections.
"""
from __future__ import annotations

import bisect
import re
from collections import Counter
from dataclasses import dataclass

# Legacy pattern (kept for compatibility / tests): "4.2 Customer Due Diligence", "§4.2 ...".
SECTION_RE = re.compile(r"^\s*(?:§\s*)?(\d+(?:\.\d+)*)\s+(.+?)\s*$")

# Numbered heading: "4.1 Title", "10. Title", "§3.2 Title". Title must start with a capital
# letter and be short; up to 4 numeric levels; top level <= 3 digits.
NUMBERED_HEADING = re.compile(r"^\s*(?:§\s*)?(\d{1,3}(?:\.\d{1,3}){0,3})\.?\s+([A-Z][^=<>|]{2,90}?)\s*\*?\s*$")
# Manual-style heading: "Customer Due Diligence — Overview" / "... — Examination Procedures"
MANUAL_HEADING = re.compile(r"^\s*([A-Z][A-Za-z0-9 ,/'&().\-]{3,90}?)\s+[—–-]\s+(Overview|Examination Procedures)\s*$")

_DIGITS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
           "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_GLYPH_DIGIT = re.compile(r"/(zero|one|two|three|four|five|six|seven|eight|nine)\.(?:oldstyle|osf|lf|tf)")
_GLYPH_LETTER = re.compile(r"/([A-Za-z])\.(?:c2sc|sc|smcp|c2sc\d?)")
_GLYPH_OTHER = re.compile(r"/[A-Za-z]+\.(?:oldstyle|sc|c2sc|smcp|alt\d*|ss\d+)")
_DOT_LEADER = re.compile(r"(\.\s*){5,}\d+\s*$")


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
    return {line for line, n in counts.items() if n >= threshold and len(line) > 1 and _looks_like_furniture(line)}


def _looks_like_furniture(line: str) -> bool:
    """Repeated lines worth removing: not bare words like 'Exercises'/'Figure' that are
    real content markers, but long header/footer strings, page-number-ish lines, and
    numbered titles that repeat on many pages (chapter running heads like '#. RECURSION')."""
    return (len(line) >= 25 or bool(re.fullmatch(r"[#\s./–-]+", line))
            or bool(re.match(r"^#(\.#)*\.?\s+[A-Z]", line)))


_RUNNING_HEAD = re.compile(r"^\s*\d{1,3}(?:\.\d{1,3})*\.?\s+[A-Z].{2,90}?\s+\d{1,4}\s*$")


def heading_of(line: str) -> str | None:
    """Return a section label if `line` is a heading, else None."""
    s = line.strip()
    if not s or len(s) > 110 or _RUNNING_HEAD.match(s):   # "8.4 Double descent 129" = page header
        return None
    m = NUMBERED_HEADING.match(s)
    if m:
        title = m.group(2).strip()
        letters = sum(ch.isalpha() for ch in title)
        if letters >= 0.6 * len(title.replace(" ", "")) and not title.endswith((",", ";", ":")) \
                and len(title.split()) <= 14 and not re.search(r"\d\s*[+×*/^]\s*\d", title):
            return f"§{m.group(1)} {title}"
    m = MANUAL_HEADING.match(s)
    if m:
        return f"{m.group(1).strip()} — {m.group(2)}"
    return None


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
        start = max(end - overlap, start + 1)
    return out


def chunk_pages(pages: list[PageText], chunk_size: int, chunk_overlap: int) -> list[dict]:
    """Turn page texts into section-tagged chunks: {text, section, page, page_end}."""
    cleaned = [PageText(p.page, clean_text(p.text)) for p in pages]
    furniture = boilerplate_lines(cleaned)

    # Build sections as lists of (page, line) so page spans survive splitting.
    sections: list[tuple[str, list[tuple[int, str]]]] = []
    current_label, current_lines = "Front matter", []
    for pg in cleaned:
        for raw in pg.text.splitlines():
            line = raw.strip()
            if not line or _norm(line) in furniture or _RUNNING_HEAD.match(line):
                continue
            label = heading_of(line)
            if label and label != current_label:
                if current_lines:
                    sections.append((current_label, current_lines))
                current_label, current_lines = label, []
            current_lines.append((pg.page, line))
    if current_lines:
        sections.append((current_label, current_lines))

    out: list[dict] = []
    for label, lines in sections:
        text_parts, offsets, page_at = [], [], []
        pos = 0
        for page, line in lines:
            offsets.append(pos)
            page_at.append(page)
            text_parts.append(line)
            pos += len(line) + 1
        text = " ".join(text_parts)
        for start, piece in _split_with_overlap(text, chunk_size, chunk_overlap):
            first = page_at[max(0, bisect.bisect_right(offsets, start) - 1)]
            last = page_at[max(0, bisect.bisect_right(offsets, start + len(piece) - 1) - 1)]
            out.append({"text": piece, "section": _short_label(label), "page": first, "page_end": last})
    return out


def _short_label(label: str) -> str:
    """'§4.2 Customer Due Diligence' -> '§4.2'; other titles are kept (truncated)."""
    m = re.match(r"^(§\d+(?:\.\d+)*)\b", label)
    return m.group(1) if m else label[:80]

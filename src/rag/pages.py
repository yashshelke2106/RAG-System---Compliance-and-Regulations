"""Show a cited passage where it stands: the PDF page itself, with the words marked.

render()  a page as an image, side margins trimmed so the text stays readable
locate()  where the quoted sentences are, as boxes relative to that image

Both need PyMuPDF and the PDF file. A server without them still answers; clients then
fall back to the quoted text.
"""
from __future__ import annotations

import difflib
import re
import threading
import unicodedata
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path

_LOCK = threading.Lock()          # PyMuPDF isn't thread-safe
_MARGIN = 28                      # points kept on each side of the text
_TOKEN = re.compile(r"[^\W_]+")
MAX_SPAN = 8                      # pages searched for a quote: a passage covers one or two


class PageUnavailable(Exception):
    """No such page, no PDF on this server, or nothing to render it with."""


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).lower())


@contextmanager
def _opened(path: Path):
    try:
        import pymupdf
    except ImportError as e:
        raise PageUnavailable("PyMuPDF is not installed") from e
    if not path.is_file():
        raise PageUnavailable("the PDF is not on this server")
    with _LOCK, closing(pymupdf.open(str(path))) as doc:
        pymupdf.TOOLS.set_small_glyph_heights(True)      # boxes as tall as the letters, not the line spacing
        try:
            yield doc
        finally:
            pymupdf.TOOLS.set_small_glyph_heights(False)  # process-wide, and ingestion reads text too


def _frame(page):
    """The part of the page that is shown: the width of its text, at full height, so the
    header, the page number and the footnotes stay in view."""
    import pymupdf

    full, words = page.rect, page.get_text("words")
    if words:
        x0 = max(full.x0, min(w[0] for w in words) - _MARGIN)
        x1 = min(full.x1, max(w[2] for w in words) + _MARGIN)
        if x1 - x0 > 0.6 * full.width:                   # not a cover with a few words on it
            return pymupdf.Rect(x0, full.y0, x1, full.y1)
    return full


def render(path: Path, page: int, width: int, trim: bool = True) -> bytes:
    """PNG of a page (1-based), `width` pixels wide."""
    try:
        return _render(str(path), path.stat().st_mtime_ns, page, width, trim)
    except OSError as e:
        raise PageUnavailable("the PDF is not on this server") from e


@lru_cache(maxsize=48)
def _render(path: str, _mtime: int, page: int, width: int, trim: bool) -> bytes:
    with _opened(Path(path)) as doc:
        import pymupdf

        if not 1 <= page <= doc.page_count:
            raise PageUnavailable("no such page")
        pg = doc[page - 1]
        frame = _frame(pg) if trim else pg.rect
        zoom = width / frame.width
        return pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=frame, alpha=False).tobytes("png")


def page_count(path: Path) -> int | None:
    """None if this server can't open the PDF."""
    try:
        return _page_count(str(path), path.stat().st_mtime_ns)
    except (OSError, PageUnavailable):
        return None


@lru_cache(maxsize=256)
def _page_count(path: str, _mtime: int) -> int:
    with _opened(Path(path)) as doc:
        return doc.page_count


def _match(page_tokens: list[str], quote: list[str]) -> tuple[float, set[int]]:
    """How much of a quote is on a page, and which of the page's tokens spell it out. The page
    may interrupt it with a footnote or a running head, so it is matched in pieces around
    the longest one."""
    blocks = difflib.SequenceMatcher(None, page_tokens, quote, autojunk=False).get_matching_blocks()
    longest = max(blocks, key=lambda b: b.size)
    if longest.size < min(4, len(quote)):
        return 0.0, set()
    start = longest.a - longest.b
    near = range(start - 25, start + len(quote) + 26)
    hits = {b.a + k for b in blocks if b.a in near and (b.size >= 3 or b.size == len(quote)) for k in range(b.size)}
    return len(hits) / len(quote), hits


def _lines(boxes: list[tuple[float, float, float, float]]) -> list[list[float]]:
    """Join word boxes that stand on the same line of text."""
    out: list[list[float]] = []
    for x0, y0, x1, y1 in boxes:                       # in reading order
        last = out[-1] if out else None
        if last and min(y1, last[3]) - max(y0, last[1]) > 0.5 * min(y1 - y0, last[3] - last[1]) and x0 >= last[0]:
            last[:] = [last[0], min(last[1], y0), max(last[2], x1), max(last[3], y1)]
        else:
            out.append([x0, y0, x1, y1])
    return out


def locate(path: Path, first: int, last: int, quotes: list[str]) -> dict:
    """{"page": page to show, "marks": {page: [[x0, y0, x1, y1], ...]}}. One box per line of
    text, as fractions of the image render() returns. Quotes come most important first: the
    page to show is the one with the first quote that can be found."""
    wanted = [t for t in map(_tokens, quotes) if t]
    with _opened(path) as doc:
        if not 1 <= first <= doc.page_count:
            raise PageUnavailable("no such page")
        span = range(first, min(max(last, first), first + MAX_SPAN - 1, doc.page_count) + 1)
        words = {n: doc[n - 1].get_text("words") for n in span}
        frames = {n: _frame(doc[n - 1]) for n in span}
    pages = {}
    for n in span:
        flat = [(t, i) for i, w in enumerate(words[n]) for t in _tokens(w[4])]
        pages[n] = [t for t, _ in flat], [i for _, i in flat]

    show, hits = 0, {n: set() for n in span}
    for q in wanted:
        share = {n: _match(tokens, q) for n, (tokens, _) in pages.items() if tokens}
        best = max(share, key=lambda n: share[n][0], default=None)
        if best is None or sum(s for s, _ in share.values()) < 0.6:
            continue
        show = show or best
        for n, (s, found) in share.items():
            # Whole on one page, or running over from one to the next.
            if n == best or (share[best][0] < 0.85 and s > 0.15):
                hits[n] |= {pages[n][1][t] for t in found}
    marks = {}
    for n in span:
        f = frames[n]
        if hits[n]:
            marks[n] = [[round((x0 - f.x0) / f.width, 5), round((y0 - f.y0) / f.height, 5),
                         round((x1 - f.x0) / f.width, 5), round((y1 - f.y0) / f.height, 5)]
                        for x0, y0, x1, y1 in _lines([words[n][i][:4] for i in sorted(hits[n])])]
    return {"page": show or first, "marks": marks}

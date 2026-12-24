"""PDF ingestion: read PDFs -> per-page text -> section-aware chunks with metadata."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from .access import load_acl, roles_for_doc
from .chunking import PageText, chunk_pages
from .config import settings
from .pages import page_count
from .schemas import Chunk

log = logging.getLogger(__name__)


def doc_title(doc_id: str) -> str:
    """Turn 'AML-Policy.pdf' into 'AML Policy'."""
    stem = Path(doc_id).stem
    return stem.replace("-", " ").replace("_", " ").strip()


def publications(path: Path) -> list[tuple[str, int]]:
    """(title, pages) of each publication inside a merged PDF, as recorded in MANIFEST.json
    by scripts/download_corpus.py; [] for an ordinary PDF. The KYC/AML compendium is three
    regulations in one file, and an answer has to cite the regulation, not the file."""
    try:
        entry = json.loads((path.parent / "MANIFEST.json").read_text(encoding="utf-8")).get(path.name, {})
        source = entry.get("source")
        return [(p["part"], int(p["pages"])) for p in source] if isinstance(source, list) else []
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def publication_list(doc_id: str, seen: dict[tuple[int, str], int]) -> list[dict]:
    """What a document contains, for people: [{title, first_page, pages}]. `seen` maps
    (page offset, title) to the last indexed page. The real length can be more, because
    contents and index pages aren't indexed; without the PDF, the indexed part has to do."""
    path = settings.data_dir / doc_id
    length = dict(publications(path))
    whole = None if length else page_count(path)
    return [{"title": title, "first_page": offset + 1, "pages": length.get(title) or whole or last - offset}
            for (offset, title), last in sorted(seen.items())]


def content_hash(path: Path) -> str:
    """Changes when the PDF does, or when the manifest names its publications differently."""
    parts = publications(path)
    return hashlib.sha256(path.read_bytes() + (repr(parts).encode() if parts else b"")).hexdigest()


# Control characters some PDFs emit for unmapped glyphs, and lone surrogates. Postgres
# rejects NUL and surrogates in text columns, so one of them would fail the whole ingest.
_UNSTORABLE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f\ud800-\udfff]")


def clean_text(text: str | None) -> str:
    return _UNSTORABLE.sub("", text or "")


def read_pdf_pages(path: Path, extractor: str | None = None) -> list[PageText]:
    """Per-page text. PDF_EXTRACTOR=pymupdf (default when installed) keeps word spacing
    much better than pypdf on books set with tight kerning; pypdf is the fallback."""
    import os

    extractor = (extractor or os.environ.get("PDF_EXTRACTOR", "auto")).lower()
    if extractor in ("auto", "pymupdf"):
        try:
            import pymupdf

            with pymupdf.open(str(path)) as doc:
                return [PageText(page=i, text=clean_text(pg.get_text("text"))) for i, pg in enumerate(doc, start=1)]
        except ImportError:
            if extractor == "pymupdf":
                raise
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [PageText(page=i, text=clean_text(page.extract_text())) for i, page in enumerate(reader.pages, start=1)]


CHUNKER_VERSION = 3      # bump when chunking.py, headings.py, Chunk.titled_text or text extraction change


def extractor_name() -> str:
    """The extractor read_pdf_pages will actually use."""
    import importlib.util
    import os

    name = os.environ.get("PDF_EXTRACTOR", "auto").lower()
    if name == "auto":
        return "pymupdf" if importlib.util.find_spec("pymupdf") else "pypdf"
    return name


def index_fingerprint(chunk_size: int | None = None, chunk_overlap: int | None = None) -> str:
    """Identifies everything besides the PDF itself that shapes the stored chunks and
    vectors, including what is embedded with them (Chunk.titled_text). If it changes,
    unchanged PDFs still have to be re-ingested."""
    raw = "|".join(map(str, (
        CHUNKER_VERSION, extractor_name(), settings.embedding_model, chunk_size or settings.chunk_size,
        settings.chunk_overlap if chunk_overlap is None else chunk_overlap)))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def chunk_id_for(doc_id: str, page: int, section: str, idx: int) -> str:
    raw = f"{doc_id}|{page}|{section}|{idx}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def ingest_pdf(path: Path, acl: dict | None = None, chunk_size: int | None = None,
               chunk_overlap: int | None = None) -> list[Chunk]:
    doc_id = path.name
    allowed = roles_for_doc(doc_id, acl if acl is not None else load_acl())
    pages = read_pdf_pages(path)
    parts = publications(path)
    if sum(n for _, n in parts) != len(pages):
        if parts:
            log.warning("%s: MANIFEST.json lists %d pages but the PDF has %d; citing it as one document",
                        doc_id, sum(n for _, n in parts), len(pages))
        parts = [(doc_title(doc_id), len(pages))]
    size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap

    chunks: list[Chunk] = []
    offset = 0
    for title, n_pages in parts:
        for rc in chunk_pages(pages[offset:offset + n_pages], size, overlap):
            chunks.append(Chunk(
                chunk_id=chunk_id_for(doc_id, rc["page"], rc["section"], len(chunks)),
                text=rc["text"], doc_id=doc_id, doc_title=title, section=rc["section"], heading=rc["heading"],
                page=rc["page"], page_end=rc["page_end"], page_offset=offset, allowed_roles=allowed))
        offset += n_pages
    return chunks


def ingest_dir(data_dir: Path | None = None, chunk_size: int | None = None,
               chunk_overlap: int | None = None) -> list[Chunk]:
    data_dir = Path(data_dir) if data_dir else settings.data_dir
    all_chunks: list[Chunk] = []
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {data_dir}")
    acl = load_acl()
    for pdf in pdfs:
        all_chunks.extend(ingest_pdf(pdf, acl, chunk_size, chunk_overlap))
    return all_chunks

"""PDF ingestion: read PDFs -> per-page text -> section-aware chunks with metadata."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .access import load_acl, roles_for_doc
from .chunking import PageText, chunk_pages
from .config import settings
from .schemas import Chunk


def _doc_title(doc_id: str) -> str:
    """Turn 'AML-Policy.pdf' into 'AML Policy'."""
    stem = Path(doc_id).stem
    return stem.replace("-", " ").replace("_", " ").strip()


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
            import fitz  # PyMuPDF

            with fitz.open(str(path)) as doc:
                return [PageText(page=i, text=clean_text(pg.get_text("text"))) for i, pg in enumerate(doc, start=1)]
        except ImportError:
            if extractor == "pymupdf":
                raise
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [PageText(page=i, text=clean_text(page.extract_text())) for i, page in enumerate(reader.pages, start=1)]


CHUNKER_VERSION = 2      # bump when chunking.py or text extraction changes its output


def extractor_name() -> str:
    """The extractor read_pdf_pages will actually use."""
    import importlib.util
    import os

    name = os.environ.get("PDF_EXTRACTOR", "auto").lower()
    if name == "auto":
        return "pymupdf" if importlib.util.find_spec("fitz") else "pypdf"
    return name


def index_fingerprint(chunk_size: int | None = None, chunk_overlap: int | None = None) -> str:
    """Identifies everything besides the PDF itself that shapes the stored chunks and
    vectors. If it changes, unchanged PDFs still have to be re-ingested."""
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
    title = _doc_title(doc_id)
    pages = read_pdf_pages(path)
    raw_chunks = chunk_pages(pages, chunk_size or settings.chunk_size,
                             settings.chunk_overlap if chunk_overlap is None else chunk_overlap)
    chunks: list[Chunk] = []
    for idx, rc in enumerate(raw_chunks):
        chunks.append(
            Chunk(
                chunk_id=chunk_id_for(doc_id, rc["page"], rc["section"], idx),
                text=rc["text"],
                doc_id=doc_id,
                doc_title=title,
                section=rc["section"],
                page=rc["page"],
                allowed_roles=allowed,
                page_end=rc.get("page_end", rc["page"]),
            )
        )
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

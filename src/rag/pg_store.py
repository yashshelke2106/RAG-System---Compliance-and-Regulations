"""Postgres-backed index: pgvector (HNSW, cosine) + full-text search + SQL ACL.

Access control is a WHERE clause on chunks.allowed_roles, so restricted rows are
excluded by the database itself, inside both the vector and the text search.

Ingestion is incremental: each PDF is hashed; files are skipped when neither the PDF
nor the chunking/embedding settings (index_fingerprint) changed. Changed files are
re-chunked and replaced in one transaction (version + 1), ACL changes without content
changes only rewrite the roles, and --prune removes documents that are no longer in
the data folder.
"""
from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .access import Principal, load_acl, roles_for_doc
from .config import settings
from .schemas import Chunk
from .wording import DocumentWords

log = logging.getLogger(__name__)

_COLS = "chunk_id, text, doc_id, doc_title, section, page, allowed_roles, page_end, page_offset, heading"
_WORD = re.compile(r"[a-z0-9]+")


def _acl_clause(principal: Principal | None) -> tuple[str, list]:
    if principal is None:
        return "FALSE", []
    if principal.is_admin:
        return "TRUE", []
    return "(allowed_roles && %s::text[] OR '*' = ANY(allowed_roles))", [sorted(principal.roles)]


def _row_to_chunk(r) -> Chunk:
    return Chunk(chunk_id=r[0], text=r[1], doc_id=r[2], doc_title=r[3], section=r[4],
                 page=r[5], allowed_roles=tuple(r[6]), page_end=r[7] or r[5], page_offset=r[8], heading=r[9])


def or_tsquery(query: str) -> str:
    """Natural-language questions rarely contain every term of the answer, so the
    lexical query ORs the words (BM25-like) instead of websearch_to_tsquery's AND."""
    words = [w for w in _WORD.findall(query.lower()) if len(w) > 1]
    return " | ".join(dict.fromkeys(words))


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    acl_changed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


class PgIndex:
    def __init__(
        self,
        pool=None,
        embed_texts: Callable[[list[str]], np.ndarray] | None = None,
        embed_query: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        from .db import get_pool

        self.pool = pool or get_pool()
        if embed_texts is None or embed_query is None:
            from . import embeddings

            embed_texts = embed_texts or embeddings.embed_texts
            embed_query = embed_query or embeddings.embed_query
        self._embed_texts, self._embed_query = embed_texts, embed_query
        self._words: tuple[str, DocumentWords] | None = None       # and the index version they belong to

    # ---- search ------------------------------------------------------------
    def dense(self, query, top_k, principal):
        where, params = _acl_clause(principal)
        vec = np.asarray(self._embed_query(query), dtype="float32")
        sql = (f"SELECT {_COLS}, 1 - (embedding <=> %s) AS score FROM chunks "
               f"WHERE {where} ORDER BY embedding <=> %s LIMIT %s")
        with self.pool.connection() as conn:
            rows = conn.execute(sql, [vec, *params, vec, top_k]).fetchall()
        return [(_row_to_chunk(r), float(r[10])) for r in rows]

    def lexical(self, query, top_k, principal):
        tsq = or_tsquery(query)
        if not tsq:
            return []
        where, params = _acl_clause(principal)
        sql = (f"SELECT {_COLS}, ts_rank_cd(tsv, q) AS score "
               f"FROM chunks, to_tsquery('english', %s) q "
               f"WHERE tsv @@ q AND {where} ORDER BY score DESC LIMIT %s")
        with self.pool.connection() as conn:
            rows = conn.execute(sql, [tsq, *params, top_k]).fetchall()
        return [(_row_to_chunk(r), float(r[10])) for r in rows]

    def following(self, chunks, principal):
        """chunk_id -> the passage after it, where the same section goes on."""
        where, params = _acl_clause(principal)
        sql = (f"SELECT {', '.join('n.' + c for c in _COLS.split(', '))}, c.chunk_id "
               f"FROM chunks c JOIN (SELECT * FROM chunks WHERE {where}) n "
               "ON (n.doc_id, n.seq, n.section, n.heading) = (c.doc_id, c.seq + 1, c.section, c.heading) "
               "WHERE c.chunk_id = ANY(%s)")
        with self.pool.connection() as conn:
            rows = conn.execute(sql, [*params, [c.chunk_id for c in chunks]]).fetchall()
        return {r[10]: _row_to_chunk(r) for r in rows}

    def words(self, principal):
        version = self.version()
        if self._words is None or self._words[0] != version:
            with self.pool.connection() as conn:
                rows = conn.execute(f"SELECT {_COLS} FROM chunks").fetchall()
            self._words = version, DocumentWords.of(map(_row_to_chunk, rows))
        return self._words[1].for_reader(principal)

    def n_chunks(self) -> int:
        with self.pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def version(self) -> str:
        """Changes whenever any document's content or ACL changes -> cache invalidation."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT doc_id, version, array_to_string(allowed_roles, ','), index_fingerprint "
                "FROM documents ORDER BY doc_id"
            ).fetchall()
        return hashlib.sha1(repr(rows).encode()).hexdigest()[:12]

    def matches_config(self) -> bool:
        """False if any document was embedded or chunked with other settings than the
        ones this process runs with, e.g. EMBEDDING_MODEL changed but ingest didn't run."""
        from .ingest import index_fingerprint

        with self.pool.connection() as conn:
            n = conn.execute("SELECT count(*) FROM documents WHERE index_fingerprint <> %s",
                             (index_fingerprint(),)).fetchone()[0]
        return n == 0

    def ping(self) -> bool:
        try:
            with self.pool.connection() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:  # noqa: BLE001
            return False

    def documents(self) -> list[dict]:
        from .ingest import publication_list

        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT doc_id, title, version, allowed_roles, n_chunks, ingested_at FROM documents ORDER BY doc_id"
            ).fetchall()
            parts = conn.execute(
                "SELECT doc_id, page_offset, doc_title, max(coalesce(page_end, page)) FROM chunks "
                "GROUP BY doc_id, page_offset, doc_title").fetchall()
        seen: dict[str, dict[tuple[int, str], int]] = {}
        for doc_id, offset, title, last in parts:
            seen.setdefault(doc_id, {})[(offset, title)] = last
        return [dict(zip(["doc_id", "title", "version", "allowed_roles", "n_chunks", "ingested_at"], r))
                | {"publications": publication_list(r[0], seen.get(r[0], {}))} for r in rows]

    # ---- ingestion -----------------------------------------------------------
    def sync(self, data_dir: Path | None = None, prune: bool = False) -> SyncReport:
        from .ingest import content_hash, doc_title, index_fingerprint, ingest_pdf

        data_dir = Path(data_dir) if data_dir else settings.data_dir
        acl = load_acl()
        fingerprint = index_fingerprint()
        report = SyncReport()
        pdfs = sorted(data_dir.glob("*.pdf"))
        with self.pool.connection() as conn:
            existing = {r[0]: (r[1], list(r[2]), r[3], r[4]) for r in conn.execute(
                "SELECT doc_id, sha256, allowed_roles, version, index_fingerprint FROM documents")}

        for pdf in pdfs:
            doc_id, sha = pdf.name, content_hash(pdf)
            roles = list(roles_for_doc(doc_id, acl))
            old = existing.get(doc_id)
            if old and old[0] == sha and old[3] == fingerprint:
                if sorted(old[1]) != sorted(roles):
                    with self.pool.connection() as conn, conn.transaction():
                        conn.execute("UPDATE documents SET allowed_roles=%s, version=version+1 "
                                     "WHERE doc_id=%s", (roles, doc_id))
                        conn.execute("UPDATE chunks SET allowed_roles=%s WHERE doc_id=%s", (roles, doc_id))
                    report.acl_changed.append(doc_id)
                else:
                    report.unchanged.append(doc_id)
                continue

            chunks = ingest_pdf(pdf, acl)
            vecs = self._embed_texts([c.titled_text for c in chunks]) if chunks else []
            version = (old[2] + 1) if old else 1
            with self.pool.connection() as conn, conn.transaction():
                conn.execute("DELETE FROM documents WHERE doc_id=%s", (doc_id,))  # cascades to chunks
                conn.execute(
                    "INSERT INTO documents (doc_id, title, sha256, version, allowed_roles, n_pages, n_chunks, "
                    "index_fingerprint) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                    (doc_id, doc_title(doc_id), sha, version, roles,
                     max((c.page for c in chunks), default=0), len(chunks), fingerprint))
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO chunks (chunk_id, doc_id, doc_title, section, heading, page, page_end, "
                        "page_offset, text, allowed_roles, embedding, seq) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                        [(c.chunk_id, c.doc_id, c.doc_title, c.section, c.heading, c.page, c.page_end or c.page,
                          c.page_offset, c.text, roles, np.asarray(v, dtype="float32"), i)
                         for i, (c, v) in enumerate(zip(chunks, vecs))])
            (report.updated if old else report.added).append(doc_id)
            log.info("ingested %s v%d (%d chunks)", doc_id, version, len(chunks))

        if prune:
            gone = sorted(set(existing) - {p.name for p in pdfs})
            if gone:
                with self.pool.connection() as conn, conn.transaction():
                    conn.execute("DELETE FROM documents WHERE doc_id = ANY(%s)", (gone,))
                report.removed = gone
        return report

"""Search-index abstraction so the retriever doesn't care where chunks live.

  * LocalIndex - FAISS + BM25 files on disk. Zero infrastructure; dev and CI.
  * PgIndex    - Postgres: pgvector HNSW for dense search, tsvector/GIN for
                 lexical search, and the ACL enforced in the SQL WHERE clause
                 (see pg_store.py). What the docker-compose stack runs.

Both apply access control *inside* the search, before fusion and reranking.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from functools import partial
from typing import Protocol

from .access import Principal, can_access
from .config import settings
from .schemas import Chunk
from .wording import DocumentWords

log = logging.getLogger(__name__)
_META = "index_meta.json"


class SearchIndex(Protocol):
    def dense(self, query: str, top_k: int, principal: Principal | None) -> list[tuple[Chunk, float]]: ...
    def lexical(self, query: str, top_k: int, principal: Principal | None) -> list[tuple[Chunk, float]]: ...
    def following(self, chunks: list[Chunk], principal: Principal | None) -> dict[str, Chunk]: ...
    def words(self, principal: Principal | None) -> Mapping[str, int]: ...
    def n_chunks(self) -> int: ...
    def version(self) -> str: ...
    def ping(self) -> bool: ...
    def matches_config(self) -> bool: ...
    def documents(self) -> list[dict]: ...


def same_section(a: Chunk, b: Chunk) -> bool:
    return (a.doc_id, a.section, a.heading) == (b.doc_id, b.section, b.heading)


def build_local_index(chunks: list[Chunk]) -> None:
    """Build and save FAISS + BM25, stamped with the settings that produced them."""
    from .bm25_store import BM25Store
    from .ingest import index_fingerprint
    from .vector_store import FaissStore

    for store in (FaissStore(), BM25Store()):
        store.build(chunks)
        store.save()
    (settings.index_dir / _META).write_text(json.dumps({"fingerprint": index_fingerprint()}), encoding="utf-8")


class LocalIndex:
    def __init__(self, faiss_store=None, bm25_store=None) -> None:
        from .bm25_store import BM25Store
        from .vector_store import FaissStore

        self.faiss = faiss_store or FaissStore.load()
        self.bm25 = bm25_store or BM25Store.load()
        self.fingerprint = ""
        if faiss_store is None:
            meta = settings.index_dir / _META
            self.fingerprint = json.loads(meta.read_text(encoding="utf-8"))["fingerprint"] if meta.exists() else ""
            if not self.matches_config():
                log.warning("the local index was built with other chunking or embedding settings (or an older "
                            "version); rebuild it with `python -m src.rag.cli build`")
        self._version = self._compute_version()
        self._place = {c.chunk_id: i for i, c in enumerate(self.bm25.chunks)}
        self._words = DocumentWords.of(self.bm25.chunks)

    def dense(self, query, top_k, principal):
        return self.faiss.search(query, top_k, allow=partial(can_access, principal))

    def lexical(self, query, top_k, principal):
        return self.bm25.search(query, top_k, allow=partial(can_access, principal))

    def following(self, chunks, principal):
        """chunk_id -> the passage after it, where the same section goes on."""
        found = {}
        for c in chunks:
            after = self.bm25.chunks[self._place[c.chunk_id] + 1:][:1]
            if after and same_section(c, after[0]) and can_access(principal, after[0]):
                found[c.chunk_id] = after[0]
        return found

    def words(self, principal):
        return self._words.for_reader(principal)

    def n_chunks(self) -> int:
        return len(self.bm25.chunks)

    def matches_config(self) -> bool:
        from .ingest import index_fingerprint

        return self.fingerprint == index_fingerprint()

    def version(self) -> str:
        return self._version

    def documents(self) -> list[dict]:
        """One entry per PDF, like PgIndex.documents()."""
        from .ingest import doc_title, publication_list

        docs: dict[str, dict] = {}
        seen: dict[str, dict[tuple[int, str], int]] = {}
        for c in self.bm25.chunks:
            d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": doc_title(c.doc_id), "version": None,
                                           "allowed_roles": list(c.allowed_roles), "n_chunks": 0, "ingested_at": None})
            d["n_chunks"] += 1
            parts = seen.setdefault(c.doc_id, {})
            key = (c.page_offset, c.doc_title)
            parts[key] = max(parts.get(key, 0), c.page_end or c.page)
        return [d | {"publications": publication_list(doc_id, seen[doc_id])} for doc_id, d in sorted(docs.items())]

    def _compute_version(self) -> str:
        h = hashlib.sha1(self.fingerprint.encode())
        for c in self.bm25.chunks:
            h.update(f"{c.chunk_id}|{','.join(getattr(c, 'allowed_roles', ('*',)))}|{c.text}".encode())
        return h.hexdigest()[:12]

    def ping(self) -> bool:
        return self.n_chunks() > 0


def get_index() -> SearchIndex:
    if settings.store_backend == "postgres":
        from .pg_store import PgIndex

        return PgIndex()
    return LocalIndex()

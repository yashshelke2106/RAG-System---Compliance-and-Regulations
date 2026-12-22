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
from functools import partial
from typing import Protocol

from .access import Principal, can_access
from .config import settings
from .schemas import Chunk

log = logging.getLogger(__name__)
_META = "index_meta.json"


class SearchIndex(Protocol):
    def dense(self, query: str, top_k: int, principal: Principal | None) -> list[tuple[Chunk, float]]: ...
    def lexical(self, query: str, top_k: int, principal: Principal | None) -> list[tuple[Chunk, float]]: ...
    def n_chunks(self) -> int: ...
    def version(self) -> str: ...
    def ping(self) -> bool: ...
    def matches_config(self) -> bool: ...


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

    def dense(self, query, top_k, principal):
        return self.faiss.search(query, top_k, allow=partial(can_access, principal))

    def lexical(self, query, top_k, principal):
        return self.bm25.search(query, top_k, allow=partial(can_access, principal))

    def n_chunks(self) -> int:
        return len(self.bm25.chunks)

    def matches_config(self) -> bool:
        from .ingest import index_fingerprint

        return self.fingerprint == index_fingerprint()

    def version(self) -> str:
        return self._version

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

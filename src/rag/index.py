"""Search-index abstraction so the retriever doesn't care where chunks live.

  * LocalIndex - FAISS + BM25 files on disk. Zero infrastructure; dev and CI.
  * PgIndex    - Postgres: pgvector HNSW for dense search, tsvector/GIN for
                 lexical search, and the ACL enforced in the SQL WHERE clause
                 (see pg_store.py). What the docker-compose stack runs.

Both apply access control *inside* the search, before fusion and reranking.
"""
from __future__ import annotations

import hashlib
from functools import partial
from typing import Protocol

from .access import Principal, can_access
from .config import settings
from .schemas import Chunk


class SearchIndex(Protocol):
    def dense(self, query: str, top_k: int, principal: Principal | None) -> list[tuple[Chunk, float]]: ...
    def lexical(self, query: str, top_k: int, principal: Principal | None) -> list[tuple[Chunk, float]]: ...
    def n_chunks(self) -> int: ...
    def version(self) -> str: ...
    def ping(self) -> bool: ...


class LocalIndex:
    def __init__(self, faiss_store=None, bm25_store=None) -> None:
        from .bm25_store import BM25Store
        from .vector_store import FaissStore

        self.faiss = faiss_store or FaissStore.load()
        self.bm25 = bm25_store or BM25Store.load()

    def dense(self, query, top_k, principal):
        return self.faiss.search(query, top_k, allow=partial(can_access, principal))

    def lexical(self, query, top_k, principal):
        return self.bm25.search(query, top_k, allow=partial(can_access, principal))

    def n_chunks(self) -> int:
        return len(self.bm25.chunks)

    def version(self) -> str:
        h = hashlib.sha1()
        for c in self.bm25.chunks:
            h.update(f"{c.chunk_id}|{','.join(getattr(c, 'allowed_roles', ('*',)))}".encode())
        return h.hexdigest()[:12]

    def ping(self) -> bool:
        return self.n_chunks() > 0


def get_index() -> SearchIndex:
    if settings.store_backend == "postgres":
        from .pg_store import PgIndex

        return PgIndex()
    return LocalIndex()

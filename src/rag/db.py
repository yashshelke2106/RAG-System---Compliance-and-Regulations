"""Postgres connection pool and a tiny forward-only migration runner.

Migrations are plain SQL files in migrations/, applied in filename order and
recorded in schema_migrations. `{dim}` in a file is replaced by EMBEDDING_DIM.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .config import ROOT, settings

log = logging.getLogger(__name__)
MIGRATIONS_DIR = ROOT / "migrations"
_pool = None


def get_pool(url: str | None = None):
    global _pool
    if _pool is None:
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool

        def _configure(conn):
            register_vector(conn)
            conn.execute(f"SET hnsw.ef_search = {int(settings.hnsw_ef_search)}")
            conn.commit()

        _pool = ConnectionPool(
            url or settings.database_url, min_size=1, max_size=10,
            configure=_configure, kwargs={"autocommit": False}, open=True,
        )
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def migrate(url: str | None = None, dim: int | None = None) -> list[str]:
    """Apply pending migrations; returns names applied. Uses its own connection
    because the pool's configure hook needs the vector type to exist."""
    import psycopg

    dim = dim or settings.embedding_dim
    applied: list[str] = []
    with psycopg.connect(url or settings.database_url, autocommit=True) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations "
                     "(name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ DEFAULT now())")
        done = {r[0] for r in conn.execute("SELECT name FROM schema_migrations")}
        for f in sorted(Path(MIGRATIONS_DIR).glob("*.sql")):
            if f.name in done:
                continue
            sql = f.read_text(encoding="utf-8").replace("{dim}", str(int(dim)))
            with conn.transaction():
                conn.execute(sql)
                conn.execute("INSERT INTO schema_migrations(name) VALUES (%s)", (f.name,))
            log.info("applied migration %s", f.name)
            applied.append(f.name)
    return applied

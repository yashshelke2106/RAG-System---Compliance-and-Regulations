-- {dim} is substituted with EMBEDDING_DIM at migrate time.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    sha256        TEXT NOT NULL,
    version       INTEGER NOT NULL DEFAULT 1,
    allowed_roles TEXT[] NOT NULL DEFAULT ARRAY['*'],
    n_pages       INTEGER NOT NULL DEFAULT 0,
    n_chunks      INTEGER NOT NULL DEFAULT 0,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    doc_title     TEXT NOT NULL,
    section       TEXT NOT NULL,
    page          INTEGER NOT NULL,
    text          TEXT NOT NULL,
    allowed_roles TEXT[] NOT NULL DEFAULT ARRAY['*'],
    embedding     vector({dim}) NOT NULL,
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_roles_gin ON chunks USING gin (allowed_roles);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (doc_id);

-- Audit trail: one row per query (who asked, what they were shown, latency, cost).
CREATE TABLE IF NOT EXISTS audit_log (
    request_id      TEXT PRIMARY KEY,
    ts              TIMESTAMPTZ NOT NULL DEFAULT now(),
    user_id         TEXT,
    roles           TEXT[] NOT NULL DEFAULT '{}',
    record          JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_log_ts ON audit_log (ts DESC);
CREATE INDEX IF NOT EXISTS audit_log_user ON audit_log (user_id, ts DESC);

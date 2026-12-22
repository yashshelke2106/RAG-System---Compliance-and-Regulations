-- Fingerprint of the chunking and embedding settings a document was ingested with.
-- Existing rows get '' (unknown), so the next ingest rebuilds them once.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS index_fingerprint TEXT NOT NULL DEFAULT '';

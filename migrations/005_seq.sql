-- Where a passage stands in its document, so the one after it can be read along with it.
-- Existing rows don't know their place; clearing the fingerprint makes the next ingest rebuild them once.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS seq INTEGER NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS chunks_doc_seq ON chunks (doc_id, seq);
UPDATE documents SET index_fingerprint = '';

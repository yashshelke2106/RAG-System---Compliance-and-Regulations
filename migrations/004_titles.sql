-- Section path and publication page numbers for citations ("RBI ... Directions, 2025 §42, page 43").
-- Text search covers the titles too: "The bank shall ..." doesn't say whose rule it is.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS heading TEXT NOT NULL DEFAULT '';
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page_offset INTEGER NOT NULL DEFAULT 0;
ALTER TABLE chunks DROP COLUMN IF EXISTS tsv;          -- drops its index as well
ALTER TABLE chunks ADD COLUMN tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', doc_title || ' ' || heading || ' ' || text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

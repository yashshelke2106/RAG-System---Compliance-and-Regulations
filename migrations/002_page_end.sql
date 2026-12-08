-- Last page a chunk covers (multi-page sections), for citations and page-based eval.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page_end INTEGER;

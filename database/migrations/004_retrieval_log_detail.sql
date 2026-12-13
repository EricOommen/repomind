-- Richer retrieval logs. Safe to run repeatedly.

-- Timing for every retrieval stage that can run (vector/bm25/rerank already
-- exist). A stage that didn't run for a question stays NULL, not 0.
ALTER TABLE retrieval_logs ADD COLUMN IF NOT EXISTS identifier_latency_ms INTEGER;
ALTER TABLE retrieval_logs ADD COLUMN IF NOT EXISTS graph_latency_ms INTEGER;
ALTER TABLE retrieval_logs ADD COLUMN IF NOT EXISTS summary_latency_ms INTEGER;
ALTER TABLE retrieval_logs ADD COLUMN IF NOT EXISTS rewrite_latency_ms INTEGER;

-- What retrieval actually searched for. Differs from `query` when a
-- follow-up ("what does it return?") was rewritten to stand alone.
ALTER TABLE retrieval_logs ADD COLUMN IF NOT EXISTS search_query TEXT;

-- What was retrieved, as it was at the time: file, lines, symbol, plus the
-- commit that was indexed. retrieved_chunk_ids alone goes stale, because a
-- re-index replaces every chunk with new ids.
ALTER TABLE retrieval_logs ADD COLUMN IF NOT EXISTS retrieved_snapshot JSONB;
ALTER TABLE retrieval_logs ADD COLUMN IF NOT EXISTS indexed_commit TEXT;

-- Retention cleanup deletes by age.
CREATE INDEX IF NOT EXISTS retrieval_logs_created_at_idx ON retrieval_logs (created_at);
CREATE INDEX IF NOT EXISTS messages_created_at_idx ON messages (created_at);

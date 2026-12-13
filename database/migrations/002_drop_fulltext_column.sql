-- Keyword search moved from Postgres full-text search (ts_rank) to real BM25
-- with a code-aware tokenizer (backend/app/retrieval/bm25_search.py), so the
-- generated tsvector column and its GIN index are no longer used.
-- 001_init.sql no longer creates them; this removes them from databases
-- created before that change. Safe to run repeatedly (migrations run on
-- every startup).
DROP INDEX IF EXISTS code_chunks_fts_idx;
ALTER TABLE code_chunks DROP COLUMN IF EXISTS content_tsv;

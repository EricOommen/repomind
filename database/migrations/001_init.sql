-- RepoMind initial schema (Postgres + pgvector)
-- Run this once against your Supabase/Postgres database, or let the app's
-- startup routine (app/database/session.py) apply it idempotently.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm; -- identifier-name matching (keyword_search.py); BM25 itself runs in Python (bm25_search.py)

-- ---------------------------------------------------------------------------
-- users: minimal — this is a single-tenant portfolio demo, not a SaaS product.
-- Kept so the schema can grow into multi-user later without a migration.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id              SERIAL PRIMARY KEY,
    api_key_hash    TEXT UNIQUE,          -- optional: hashed key for demo access control
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- repositories: one row per (owner/repo), tracks the currently indexed commit
-- so we never silently serve stale code references.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS repositories (
    id              SERIAL PRIMARY KEY,
    owner           TEXT NOT NULL,
    name            TEXT NOT NULL,
    url             TEXT NOT NULL,
    default_branch  TEXT,
    stars           INTEGER,
    languages       JSONB,                -- {"Python": 82.3, "JavaScript": 17.7}
    indexed_commit  TEXT,                 -- sha of the commit currently indexed
    indexed_at      TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (owner, name)
);

-- ---------------------------------------------------------------------------
-- files: one row per indexed source file within a repository + commit.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS files (
    id              SERIAL PRIMARY KEY,
    repository_id   INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    path            TEXT NOT NULL,
    language        TEXT,
    size_bytes      INTEGER,
    commit_sha      TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (repository_id, path, commit_sha)
);

-- ---------------------------------------------------------------------------
-- code_chunks: the retrieval unit. One row per function/method/class/fallback
-- window, with its embedding and structural metadata.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS code_chunks (
    id              SERIAL PRIMARY KEY,
    repository_id   INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    file_id         INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    content         TEXT NOT NULL,
    embedding       vector(384),          -- migration 006 removes the fixed size (Gemini: 768)
    language        TEXT,
    chunk_type      TEXT,                 -- 'function' | 'method' | 'class' | 'module' | 'fallback'
    class_name      TEXT,
    function_name   TEXT,
    start_line      INTEGER NOT NULL,
    end_line        INTEGER NOT NULL,
    metadata        JSONB,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS code_chunks_repo_idx ON code_chunks (repository_id);
CREATE INDEX IF NOT EXISTS code_chunks_function_name_trgm_idx ON code_chunks USING GIN (function_name gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- chunk_relationships: the lightweight code graph (GraphRAG-inspired).
-- relation_type: 'CALLS' | 'IMPORTS' | 'CONTAINS' | 'INHERITS_FROM'
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunk_relationships (
    id                  SERIAL PRIMARY KEY,
    repository_id       INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    source_chunk_id     INTEGER REFERENCES code_chunks(id) ON DELETE CASCADE,
    target_chunk_id     INTEGER REFERENCES code_chunks(id) ON DELETE CASCADE,
    -- targets aren't always resolved to a known chunk (e.g. external library calls),
    -- so we also keep the raw symbol name for unresolved edges.
    target_symbol       TEXT,
    relation_type        TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunk_rel_repo_idx ON chunk_relationships (repository_id);
CREATE INDEX IF NOT EXISTS chunk_rel_source_idx ON chunk_relationships (source_chunk_id);
CREATE INDEX IF NOT EXISTS chunk_rel_target_idx ON chunk_relationships (target_chunk_id);
CREATE INDEX IF NOT EXISTS chunk_rel_target_symbol_idx ON chunk_relationships (target_symbol);

-- ---------------------------------------------------------------------------
-- ingestion_jobs: DB-backed job queue. Render's free tier has no separate
-- background worker, so a worker loop inside the FastAPI process polls this
-- table; status survives a Render restart because it's persisted here, not
-- held in process memory.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id              SERIAL PRIMARY KEY,
    repository_url  TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending', -- pending|running|completed|failed
    progress_stage  TEXT,                 -- human-readable current step
    error_message   TEXT,
    files_indexed   INTEGER,
    chunks_indexed  INTEGER,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at      TIMESTAMPTZ,
    finished_at     TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS ingestion_jobs_status_idx ON ingestion_jobs (status);

-- ---------------------------------------------------------------------------
-- conversations / messages: persisted chat history per repository.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS conversations (
    id              SERIAL PRIMARY KEY,
    repository_id   INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id              SERIAL PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,        -- 'user' | 'assistant'
    content         TEXT NOT NULL,
    citations       JSONB,
    retrieval_log_id INTEGER,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS messages_conversation_idx ON messages (conversation_id);

-- ---------------------------------------------------------------------------
-- retrieval_logs: one row per query, capturing which strategy was used and
-- what was retrieved — this backs both Langfuse-style debugging and the
-- evaluation harness's latency / comparison numbers.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS retrieval_logs (
    id                  SERIAL PRIMARY KEY,
    repository_id       INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    query               TEXT NOT NULL,
    route               TEXT,             -- query router's chosen strategy
    retrieved_chunk_ids INTEGER[],
    vector_latency_ms   INTEGER,
    bm25_latency_ms     INTEGER,
    rerank_latency_ms   INTEGER,
    generation_latency_ms INTEGER,
    total_latency_ms    INTEGER,
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS retrieval_logs_repo_idx ON retrieval_logs (repository_id);

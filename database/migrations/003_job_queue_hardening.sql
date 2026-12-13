-- Job queue hardening. Safe to run repeatedly (migrations run on every startup).

-- Random public job IDs. The API exposes these instead of the sequential
-- primary key, so job status can't be enumerated by guessing 1, 2, 3...
-- (gen_random_uuid() is built into Postgres 13+.)
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS public_id UUID NOT NULL DEFAULT gen_random_uuid();
CREATE UNIQUE INDEX IF NOT EXISTS ingestion_jobs_public_id_idx ON ingestion_jobs (public_id);

-- Normalized "owner/name", so repeated submissions of the same repo (with or
-- without a trailing slash, .git, different letter case) find the job that's
-- already queued instead of creating another one.
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS repo_key TEXT;
CREATE INDEX IF NOT EXISTS ingestion_jobs_repo_key_status_idx ON ingestion_jobs (repo_key, status);

-- How many times a worker has picked the job up. A job orphaned by a crash
-- is re-queued at startup; if it keeps getting interrupted (e.g. the repo
-- makes the process run out of memory) it fails instead of looping forever.
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0;

-- Re-index even if the repository's latest commit was already indexed
-- (e.g. after improving the parser). Normally unchanged commits are skipped.
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS force BOOLEAN NOT NULL DEFAULT false;

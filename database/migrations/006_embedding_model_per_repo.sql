-- Switchable embedding providers. Safe to run repeatedly.
--
-- Embeddings can now come from Gemini's API (768 numbers by default) or the
-- local MiniLM model (384), so the vector column no longer fixes a size.
-- Vectors from different models live in different spaces and can't be
-- compared, so each repository records the model that indexed it, and
-- searches against a repository indexed with another model are refused.
ALTER TABLE code_chunks ALTER COLUMN embedding TYPE vector;

ALTER TABLE repositories ADD COLUMN IF NOT EXISTS embedding_model TEXT;

-- Every repository indexed before this migration used local MiniLM.
UPDATE repositories r SET embedding_model = 'local:sentence-transformers/all-MiniLM-L6-v2@384'
WHERE r.embedding_model IS NULL
  AND EXISTS (SELECT 1 FROM code_chunks c WHERE c.repository_id = r.id);

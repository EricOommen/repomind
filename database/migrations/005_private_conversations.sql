-- Private conversations. Safe to run repeatedly.
--
-- Conversations used to be addressed by their sequential id, and /chat
-- loaded any id's history with no check: anyone could count through ids and
-- read other people's questions (including anything they pasted). The API
-- now only accepts this random token, and only for the repository the
-- conversation belongs to. Possession of the token is what grants access,
-- like an unguessable share link.
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS public_id UUID NOT NULL DEFAULT gen_random_uuid();
CREATE UNIQUE INDEX IF NOT EXISTS conversations_public_id_idx ON conversations (public_id);

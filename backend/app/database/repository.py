"""
Data access layer: all raw-SQL reads/writes against Postgres (chunks,
embeddings, relationships, jobs, conversations, retrieval logs) live here so
the rest of the app works with plain Python objects instead of SQL.

Raw SQL (not the ORM) is used for anything touching pgvector or full-text
search, since those need Postgres-specific operators the ORM doesn't model.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.retrieval.embeddings import active_embedding_model

from app.ingestion.chunker import Chunk
from app.ingestion.github_loader import RepoMetadata
from app.ingestion.treesitter_parser import CodeEdge


# ---------------------------------------------------------------------------
# Repositories
# ---------------------------------------------------------------------------

def upsert_repository(session: Session, url: str, meta: RepoMetadata) -> int:
    row = session.execute(text("""
        INSERT INTO repositories (owner, name, url, default_branch, stars, languages, indexed_commit,
                                  embedding_model, indexed_at)
        VALUES (:owner, :name, :url, :branch, :stars, :languages, :commit, :embedding_model, now())
        ON CONFLICT (owner, name) DO UPDATE SET
            default_branch = EXCLUDED.default_branch,
            stars = EXCLUDED.stars,
            languages = EXCLUDED.languages,
            indexed_commit = EXCLUDED.indexed_commit,
            embedding_model = EXCLUDED.embedding_model,
            indexed_at = now()
        RETURNING id
    """), {
        # GitHub owner/repo names are case-insensitive; store one form so
        # Pallets/ItsDangerous and pallets/itsdangerous are the same repository.
        "owner": meta.owner.lower(), "name": meta.name.lower(), "url": url,
        "branch": meta.default_branch, "stars": meta.stars,
        "languages": json.dumps(meta.languages), "commit": meta.commit_sha,
        "embedding_model": active_embedding_model(),
    }).fetchone()
    return row[0]


def get_repository_id(session: Session, owner: str, name: str) -> int | None:
    row = session.execute(
        text("SELECT id FROM repositories WHERE LOWER(owner) = LOWER(:o) AND LOWER(name) = LOWER(:n)"),
        {"o": owner, "n": name},
    ).fetchone()
    return row[0] if row else None


def clear_repository_data(session: Session, repository_id: int) -> None:
    # files/code_chunks/chunk_relationships all cascade from repositories,
    # but we clear explicitly here for a clean re-ingest without deleting the
    # repositories row itself (which would lose conversation history).
    session.execute(text("DELETE FROM chunk_relationships WHERE repository_id = :r"), {"r": repository_id})
    session.execute(text("DELETE FROM code_chunks WHERE repository_id = :r"), {"r": repository_id})
    session.execute(text("DELETE FROM files WHERE repository_id = :r"), {"r": repository_id})


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def insert_file(session: Session, repository_id: int, path: str, language: str, size_bytes: int, commit_sha: str) -> int:
    row = session.execute(text("""
        INSERT INTO files (repository_id, path, language, size_bytes, commit_sha)
        VALUES (:repo_id, :path, :language, :size, :commit)
        ON CONFLICT (repository_id, path, commit_sha) DO UPDATE SET size_bytes = EXCLUDED.size_bytes
        RETURNING id
    """), {"repo_id": repository_id, "path": path, "language": language, "size": size_bytes, "commit": commit_sha}).fetchone()
    return row[0]


# ---------------------------------------------------------------------------
# Code chunks
# ---------------------------------------------------------------------------

def insert_chunks(
    session: Session, repository_id: int, file_id_by_path: dict[str, int],
    chunks: list[Chunk], vectors,
) -> dict[str, int]:
    """Inserts chunks + embeddings, returns a lookup of chunk_id -> db id,
    used afterwards to resolve relationship edges to real chunk ids."""
    id_by_chunk_id: dict[str, int] = {}
    for chunk, vector in zip(chunks, vectors):
        file_id = file_id_by_path[chunk.file_path]
        row = session.execute(text("""
            INSERT INTO code_chunks
                (repository_id, file_id, content, embedding, language, chunk_type,
                 class_name, function_name, start_line, end_line, metadata)
            VALUES
                (:repo_id, :file_id, :content, :embedding, :language, :chunk_type,
                 :class_name, :function_name, :start_line, :end_line, :metadata)
            RETURNING id
        """), {
            "repo_id": repository_id, "file_id": file_id, "content": chunk.text,
            "embedding": json.dumps(vector.tolist()), "language": chunk.language,
            "chunk_type": chunk.chunk_type, "class_name": chunk.class_name,
            "function_name": chunk.function_name, "start_line": chunk.start_line,
            "end_line": chunk.end_line, "metadata": json.dumps({}),
        }).fetchone()
        id_by_chunk_id[chunk.chunk_id] = row[0]
    return id_by_chunk_id


def build_symbol_index(session: Session, repository_id: int) -> dict[str, list[int]]:
    """Maps a symbol name (bare function/method name, and qualified Class.method)
    to the chunk id(s) that define it — used to resolve relationship edges.

    IMPORTS edges are attributed to the *file* (see treesitter_parser.py),
    not a function/class, so this index also maps each file path to its
    module-level chunk id (falling back to any chunk in that file), so those
    edges have something concrete to attach to as their source.
    """
    rows = session.execute(text("""
        SELECT cc.id, cc.class_name, cc.function_name, cc.chunk_type, f.path
        FROM code_chunks cc JOIN files f ON f.id = cc.file_id
        WHERE cc.repository_id = :r
    """), {"r": repository_id}).fetchall()

    index: dict[str, list[int]] = {}
    file_fallback: dict[str, int] = {}
    for row in rows:
        if row.function_name:
            index.setdefault(row.function_name, []).append(row.id)
            if row.class_name:
                index.setdefault(f"{row.class_name}.{row.function_name}", []).append(row.id)
        if row.class_name and not row.function_name:
            index.setdefault(row.class_name, []).append(row.id)

        if row.chunk_type == "module" or row.path not in file_fallback:
            file_fallback[row.path] = row.id

    for path, chunk_id in file_fallback.items():
        index.setdefault(path, [chunk_id])

    return index


# ---------------------------------------------------------------------------
# Relationships (the code graph)
# ---------------------------------------------------------------------------

def insert_edges(session: Session, repository_id: int, edges: list[CodeEdge], symbol_index: dict[str, list[int]]) -> int:
    """Resolves each edge's target_symbol to a real chunk id where possible
    (an unresolved edge — e.g. a call into an external library — is still
    stored, just with target_chunk_id = NULL, so graph queries can still
    report 'calls an external symbol' rather than silently dropping it)."""
    inserted = 0
    for edge in edges:
        source_ids = symbol_index.get(edge.source_symbol, [])
        target_ids = symbol_index.get(edge.target_symbol, [])
        if not source_ids:
            continue  # can't attribute this edge to any known chunk; skip
        source_id = source_ids[0]
        target_id = target_ids[0] if target_ids else None

        session.execute(text("""
            INSERT INTO chunk_relationships
                (repository_id, source_chunk_id, target_chunk_id, target_symbol, relation_type)
            VALUES (:repo_id, :source_id, :target_id, :target_symbol, :relation_type)
        """), {
            "repo_id": repository_id, "source_id": source_id, "target_id": target_id,
            "target_symbol": edge.target_symbol, "relation_type": edge.relation_type,
        })
        inserted += 1
    return inserted


# ---------------------------------------------------------------------------
# Conversations / messages
# ---------------------------------------------------------------------------

def create_conversation(session: Session, repository_id: int) -> int:
    row = session.execute(text(
        "INSERT INTO conversations (repository_id) VALUES (:r) RETURNING id"
    ), {"r": repository_id}).fetchone()
    return row[0]


def conversation_token(session: Session, conversation_id: int) -> str:
    """The random public token for a conversation: the only identifier the
    API exposes (internal ids are sequential and guessable)."""
    return str(session.execute(
        text("SELECT public_id FROM conversations WHERE id = :id"), {"id": conversation_id},
    ).scalar())


_UUID_PATTERN = r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"


def find_conversation(session: Session, token: str, repository_id: int) -> int | None:
    """Internal id of the conversation with this token, *if* it belongs to
    this repository. None for unknown tokens, malformed tokens, and tokens
    from another repository's conversation."""
    import re
    if not re.match(_UUID_PATTERN, token or ""):
        return None
    row = session.execute(text("""
        SELECT id FROM conversations
        WHERE public_id = CAST(:t AS uuid) AND repository_id = :r
    """), {"t": token, "r": repository_id}).fetchone()
    return row[0] if row else None


def get_conversation_messages(session: Session, conversation_id: int, limit: int = 200) -> list[dict]:
    """Messages for re-displaying a conversation (e.g. after a page refresh)."""
    rows = session.execute(text("""
        SELECT role, content, citations, created_at FROM messages
        WHERE conversation_id = :c ORDER BY id ASC LIMIT :limit
    """), {"c": conversation_id, "limit": limit}).mappings().fetchall()
    return [
        {"role": r["role"], "content": r["content"], "citations": r["citations"] or [],
         "created_at": r["created_at"].isoformat()}
        for r in rows
    ]


def add_message(
    session: Session, conversation_id: int, role: str, content: str,
    citations: list | None = None, retrieval_log_id: int | None = None,
) -> int:
    row = session.execute(text("""
        INSERT INTO messages (conversation_id, role, content, citations, retrieval_log_id)
        VALUES (:conv_id, :role, :content, :citations, :log_id)
        RETURNING id
    """), {
        "conv_id": conversation_id, "role": role, "content": content,
        "citations": json.dumps(citations or []), "log_id": retrieval_log_id,
    }).fetchone()
    return row[0]


def get_conversation_history(session: Session, conversation_id: int, limit: int = 20) -> list[dict]:
    """The most recent `limit` messages, oldest first.

    Ordered by id, not created_at: a question and its answer are saved in the
    same transaction, where now() returns one timestamp for both, so
    created_at can't tell them apart. ids always increase.
    (The previous version took the *oldest* 20 messages, so after 10 turns
    the latest ones, the ones a follow-up refers to, were dropped.)
    """
    rows = session.execute(text("""
        SELECT role, content FROM (
            SELECT id, role, content FROM messages
            WHERE conversation_id = :c ORDER BY id DESC LIMIT :limit
        ) recent ORDER BY id ASC
    """), {"c": conversation_id, "limit": limit}).fetchall()
    history = [{"role": r.role, "content": r.content} for r in rows]
    # The cut can land between a question and its answer; start on a question.
    while history and history[0]["role"] != "user":
        history.pop(0)
    return history


# ---------------------------------------------------------------------------
# Retrieval logs (backs eval harness latency numbers + basic observability)
# ---------------------------------------------------------------------------

def log_retrieval(
    session: Session, repository_id: int, query: str, route: str,
    retrieved_chunk_ids: list[int], latencies: dict, tokens: dict,
    search_query: str | None = None, snapshot: list[dict] | None = None,
) -> int:
    """One row per question. Stages that didn't run are stored as NULL
    (absent from `latencies`), never as 0."""
    row = session.execute(text("""
        INSERT INTO retrieval_logs
            (repository_id, query, search_query, route, retrieved_chunk_ids, retrieved_snapshot,
             indexed_commit,
             vector_latency_ms, bm25_latency_ms, identifier_latency_ms, rerank_latency_ms,
             graph_latency_ms, summary_latency_ms, rewrite_latency_ms,
             generation_latency_ms, total_latency_ms, prompt_tokens, completion_tokens)
        VALUES
            (:repo_id, :query, :search_query, :route, :chunk_ids, CAST(:snapshot AS JSONB),
             (SELECT indexed_commit FROM repositories WHERE id = :repo_id),
             :vector, :bm25, :identifier, :rerank, :graph, :summary, :rewrite,
             :generation, :total, :prompt_tokens, :completion_tokens)
        RETURNING id
    """), {
        "repo_id": repository_id, "query": query, "search_query": search_query or query,
        "route": route, "chunk_ids": retrieved_chunk_ids,
        "snapshot": json.dumps(snapshot or []),
        **{k: latencies.get(k) for k in
           ("vector", "bm25", "identifier", "rerank", "graph", "summary", "rewrite", "generation", "total")},
        "prompt_tokens": tokens.get("prompt"), "completion_tokens": tokens.get("completion"),
    }).fetchone()
    return row[0]


def delete_expired_records(session: Session, retention_days: int) -> dict:
    """Retention: delete retrieval logs, conversations (and their messages)
    and finished jobs older than `retention_days`. Questions can contain
    pasted stack traces, config or secrets, so they shouldn't be kept
    forever. A conversation is kept while it has any recent message."""
    if retention_days <= 0:
        return {}
    params = {"days": retention_days}
    logs = session.execute(text(
        "DELETE FROM retrieval_logs WHERE created_at < now() - make_interval(days => :days)"
    ), params).rowcount
    conversations = session.execute(text("""
        DELETE FROM conversations c
        WHERE c.created_at < now() - make_interval(days => :days)
          AND NOT EXISTS (
              SELECT 1 FROM messages m
              WHERE m.conversation_id = c.id AND m.created_at >= now() - make_interval(days => :days)
          )
    """), params).rowcount
    jobs = session.execute(text("""
        DELETE FROM ingestion_jobs
        WHERE status IN ('completed', 'failed')
          AND COALESCE(finished_at, created_at) < now() - make_interval(days => :days)
    """), params).rowcount
    return {"retrieval_logs": logs, "conversations": conversations, "jobs": jobs}


# ---------------------------------------------------------------------------
# Ingestion jobs (DB-backed queue — see app/services/ingestion_worker.py)
# ---------------------------------------------------------------------------

_JOB_PUBLIC_COLUMNS = """
    public_id::text AS job_id, repository_url, status, progress_stage, error_message,
    files_indexed, chunks_indexed, created_at, started_at, finished_at
"""


def find_active_job(session: Session, repo_key: str) -> dict | None:
    """A pending or running job for the same repository, if one exists."""
    row = session.execute(text(f"""
        SELECT {_JOB_PUBLIC_COLUMNS} FROM ingestion_jobs
        WHERE repo_key = :k AND status IN ('pending', 'running')
        ORDER BY id DESC LIMIT 1
    """), {"k": repo_key}).mappings().fetchone()
    return dict(row) if row else None


def create_job(session: Session, repository_url: str, repo_key: str, force: bool = False) -> dict:
    row = session.execute(text(f"""
        INSERT INTO ingestion_jobs (repository_url, repo_key, status, force)
        VALUES (:url, :key, 'pending', :force)
        RETURNING {_JOB_PUBLIC_COLUMNS}
    """), {"url": repository_url, "key": repo_key, "force": force}).mappings().fetchone()
    return dict(row)


def get_job(session: Session, public_id: str) -> dict | None:
    """Look a job up by its public (random) ID. Returns only public fields."""
    row = session.execute(text(f"""
        SELECT {_JOB_PUBLIC_COLUMNS} FROM ingestion_jobs WHERE public_id = CAST(:id AS uuid)
    """), {"id": public_id}).mappings().fetchone()
    return dict(row) if row else None


def requeue_orphaned_jobs(session: Session) -> int:
    """Jobs left 'running' by a crash or restart go back to 'pending'.

    Called once at startup. Assumes a single backend instance: with several,
    another live instance's running job would be re-queued too, and you'd
    need a heartbeat timestamp plus a timeout instead.
    """
    result = session.execute(text("""
        UPDATE ingestion_jobs SET status = 'pending', progress_stage = NULL
        WHERE status = 'running'
    """))
    return result.rowcount or 0


def claim_next_pending_job(session: Session) -> dict | None:
    """Atomically claims the oldest pending job using SELECT ... FOR UPDATE SKIP LOCKED,
    so multiple worker instances (if you ever scale beyond one) never double-process
    the same job. Each claim counts as an attempt."""
    row = session.execute(text("""
        UPDATE ingestion_jobs
        SET status = 'running', started_at = now(), attempts = attempts + 1
        WHERE id = (
            SELECT id FROM ingestion_jobs WHERE status = 'pending'
            ORDER BY created_at ASC LIMIT 1 FOR UPDATE SKIP LOCKED
        )
        RETURNING id, repository_url, attempts, force
    """)).mappings().fetchone()
    return dict(row) if row else None


def update_job_progress(session: Session, job_id: int, stage: str) -> None:
    session.execute(text(
        "UPDATE ingestion_jobs SET progress_stage = :stage WHERE id = :id"
    ), {"stage": stage, "id": job_id})


def complete_job(session: Session, job_id: int, files_indexed: int, chunks_indexed: int) -> None:
    session.execute(text("""
        UPDATE ingestion_jobs SET status = 'completed', finished_at = now(),
               files_indexed = :files, chunks_indexed = :chunks
        WHERE id = :id
    """), {"files": files_indexed, "chunks": chunks_indexed, "id": job_id})


def fail_job(session: Session, job_id: int, error_message: str) -> None:
    session.execute(text("""
        UPDATE ingestion_jobs SET status = 'failed', finished_at = now(), error_message = :err
        WHERE id = :id
    """), {"err": error_message, "id": job_id})

"""
Full ingestion pipeline: clone -> load files -> chunk (Tree-sitter + fallback)
-> embed -> store chunks+relationships -> record file metadata.

Called by the worker loop (app/services/ingestion_worker.py) for each claimed
job, so this module itself has no knowledge of the job queue — it just does
the ingestion work and raises on failure.
"""
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database.repository import (
    build_symbol_index, clear_repository_data, insert_chunks, insert_edges,
    insert_file, upsert_repository,
)
from app.ingestion.chunker import chunk_repo
from app.ingestion.github_loader import (
    IngestionError, cleanup, clone_repo, fetch_repo_metadata, load_source_files, remote_head_commit, validate_github_url,
)
from app.retrieval.embeddings import EmbeddingUnavailableError, active_embedding_model, embed_documents


def repo_key_from_url(url: str) -> tuple[str, str]:
    return validate_github_url(url)


def _chunk_title(c) -> str:
    """"path · Class.method" (or just the path for module/window chunks):
    the title the embedding model sees alongside the code."""
    if c.class_name and c.function_name:
        symbol = f"{c.class_name}.{c.function_name}"
    else:
        symbol = c.function_name or c.class_name
    return f"{c.file_path} · {symbol}" if symbol else c.file_path


def _already_indexed(session: Session, owner: str, name: str, url: str) -> dict | None:
    """If the repo's latest commit is exactly what's indexed, return the
    existing counts; re-indexing would clone and embed identical code."""
    row = session.execute(text("""
        SELECT r.id, r.indexed_commit, r.embedding_model,
               (SELECT count(*) FROM files f WHERE f.repository_id = r.id) AS files,
               (SELECT count(*) FROM code_chunks c WHERE c.repository_id = r.id) AS chunks
        FROM repositories r
        WHERE LOWER(r.owner) = LOWER(:o) AND LOWER(r.name) = LOWER(:n)
    """), {"o": owner, "n": name}).fetchone()
    if row is None or not row.indexed_commit or not row.chunks:
        return None
    if row.embedding_model != active_embedding_model():
        return None  # indexed with another embedding model: must re-embed
    head = remote_head_commit(url)
    if head and head == row.indexed_commit:
        return {"repository_id": row.id, "repo_key": f"{owner}/{name}",
                "files_indexed": row.files, "chunks_indexed": row.chunks, "edges_indexed": None,
                "skipped": True}
    return None


def ingest_repository(session: Session, url: str, on_progress=None, force: bool = False) -> dict:
    """Synchronous end-to-end ingestion. on_progress(stage: str) is an
    optional callback used by the worker to persist progress_stage.
    Unless `force`, a repository whose latest commit is already indexed is
    skipped."""
    def progress(stage: str):
        if on_progress:
            on_progress(stage)

    if not force:
        progress("checking_for_changes")
        owner, name = validate_github_url(url)
        unchanged = _already_indexed(session, owner, name, url)
        if unchanged is not None:
            progress("already_up_to_date")
            return unchanged

    progress("fetching_metadata")
    meta = fetch_repo_metadata(url)

    progress("cloning")
    repo_dir, cloned_commit = clone_repo(url)
    if cloned_commit:
        # Authoritative: the commit actually indexed (see clone_repo).
        meta.commit_sha = cloned_commit
    try:
        progress("loading_files")
        files = load_source_files(repo_dir)
        if not files:
            raise IngestionError("No supported source files found in this repository.")

        progress("chunking")
        chunks, edges = chunk_repo(files)

        progress("embedding")
        try:
            vectors = embed_documents([(_chunk_title(c), c.text) for c in chunks])
        except EmbeddingUnavailableError as e:
            # Shown to the user as-is (an IngestionError message), e.g. when the
            # free-tier embedding quota runs out partway through a big repo.
            raise IngestionError(f"{e} The repository has {len(chunks)} chunks to embed.") from e

        progress("storing")
        repository_id = upsert_repository(session, url, meta)
        clear_repository_data(session, repository_id)

        file_id_by_path = {}
        for f in files:
            file_id_by_path[f.path] = insert_file(
                session, repository_id, f.path, f.language, len(f.content), meta.commit_sha,
            )

        insert_chunks(session, repository_id, file_id_by_path, chunks, vectors)
        session.flush()  # chunk ids must be visible before symbol resolution below

        progress("building_graph")
        symbol_index = build_symbol_index(session, repository_id)
        edges_inserted = insert_edges(session, repository_id, edges, symbol_index)

        session.commit()

        return {
            "repository_id": repository_id,
            "repo_key": f"{meta.owner}/{meta.name}",
            "files_indexed": len(files),
            "chunks_indexed": len(chunks),
            "edges_indexed": edges_inserted,
        }
    finally:
        cleanup(repo_dir)

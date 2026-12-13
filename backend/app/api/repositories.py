"""Repository ingestion endpoints: submit a repo, poll job status, fetch metadata."""
import re

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import text

from app.database.repository import create_job, find_active_job, get_job
from app.database.session import get_session
from app.ingestion.github_loader import IngestionError, validate_github_url
from app.rate_limit import enforce_ingest_rate_limit

router = APIRouter(prefix="/repositories", tags=["repositories"])


class IngestRequest(BaseModel):
    repo_url: str
    # Re-index even if the latest commit is already indexed (e.g. after a
    # parser improvement). Normally an unchanged commit is skipped.
    force: bool = False


def _db():
    session = get_session()
    try:
        yield session
    finally:
        session.close()


@router.post("/ingest")
def ingest(req: IngestRequest, session=Depends(_db), _rl=Depends(enforce_ingest_rate_limit)):
    try:
        owner, name = validate_github_url(req.repo_url)
    except IngestionError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Same repo already queued or indexing: return that job instead of
    # cloning and embedding the same code again.
    repo_key = f"{owner.lower()}/{name.lower()}"
    existing = find_active_job(session, repo_key)
    if existing is not None:
        return {**existing, "deduplicated": True}

    job = create_job(session, req.repo_url, repo_key, force=req.force)
    session.commit()
    return {**job, "deduplicated": False}


_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


@router.get("/jobs/{job_id}")
def job_status(job_id: str, session=Depends(_db)):
    if not _UUID_RE.match(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    job = get_job(session, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/{owner}/{name}")
def get_repository(owner: str, name: str, session=Depends(_db)):
    row = session.execute(text("""
        SELECT id, owner, name, url, default_branch, stars, languages, indexed_commit, indexed_at
        FROM repositories WHERE LOWER(owner) = LOWER(:owner) AND LOWER(name) = LOWER(:name)
    """), {"owner": owner, "name": name}).mappings().fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Repository not indexed yet")

    chunk_count = session.execute(text(
        "SELECT COUNT(*) FROM code_chunks WHERE repository_id = :id"
    ), {"id": row["id"]}).scalar()

    return {**dict(row), "chunk_count": chunk_count}


@router.get("/{owner}/{name}/files")
def list_files(owner: str, name: str, session=Depends(_db)):
    """Powers the frontend's Code Explorer screen: one row per indexed file,
    with how many functions/classes/methods were extracted from it."""
    repo_row = session.execute(
        text("SELECT id FROM repositories WHERE LOWER(owner) = LOWER(:owner) AND LOWER(name) = LOWER(:name)"),
        {"owner": owner, "name": name},
    ).fetchone()
    if repo_row is None:
        raise HTTPException(status_code=404, detail="Repository not indexed yet")

    rows = session.execute(text("""
        SELECT f.path, f.language,
               COUNT(cc.id) FILTER (WHERE cc.chunk_type IN ('function', 'method')) AS function_count,
               COUNT(cc.id) FILTER (WHERE cc.chunk_type = 'class') AS class_count
        FROM files f
        LEFT JOIN code_chunks cc ON cc.file_id = f.id
        WHERE f.repository_id = :repo_id
        GROUP BY f.path, f.language
        ORDER BY f.path
    """), {"repo_id": repo_row[0]}).mappings().fetchall()

    return {"files": [dict(r) for r in rows]}


@router.get("/{owner}/{name}/symbols")
def list_symbols(owner: str, name: str, file: str, session=Depends(_db)):
    """Functions/methods/classes within a single file, for the Code
    Explorer's file-detail view."""
    repo_row = session.execute(
        text("SELECT id FROM repositories WHERE LOWER(owner) = LOWER(:owner) AND LOWER(name) = LOWER(:name)"),
        {"owner": owner, "name": name},
    ).fetchone()
    if repo_row is None:
        raise HTTPException(status_code=404, detail="Repository not indexed yet")

    rows = session.execute(text("""
        SELECT cc.id, cc.chunk_type, cc.class_name, cc.function_name,
               cc.start_line, cc.end_line
        FROM code_chunks cc
        JOIN files f ON f.id = cc.file_id
        WHERE cc.repository_id = :repo_id AND f.path = :path
        ORDER BY cc.start_line
    """), {"repo_id": repo_row[0], "path": file}).mappings().fetchall()

    return {"symbols": [dict(r) for r in rows]}

"""
In-process ingestion worker.

Render's free web-service tier gives you one process and no separate
background worker — so instead of an in-memory task queue (which loses all
state on a restart, and Render's free tier *will* restart/sleep you), jobs
are persisted in the `ingestion_jobs` table and a loop running inside the
same FastAPI process polls for pending work.

If the process restarts mid-job, the job would otherwise sit as 'running'
forever, so at startup any 'running' job is put back to 'pending'. That
assumes a single backend instance (see requeue_orphaned_jobs). Each pickup
counts as an attempt, and a job interrupted max_job_attempts times fails
instead of looping (e.g. a repo that makes the process run out of memory).
"""
import asyncio
import logging

from app.config import settings
import time

from app.database.repository import (
    claim_next_pending_job, complete_job, delete_expired_records, fail_job,
    requeue_orphaned_jobs, update_job_progress,
)
from app.database.session import get_session
from app.ingestion.github_loader import IngestionError
from app.services.ingestion_service import ingest_repository

_INTERNAL_ERROR_MESSAGE = "Indexing failed because of an internal error. Please try again later."

logger = logging.getLogger("repomind.worker")

_worker_task: asyncio.Task | None = None


async def _process_one_job() -> bool:
    """Returns True if a job was claimed and processed (success or failure)."""
    session = get_session()
    try:
        job = claim_next_pending_job(session)
        if job is None:
            session.rollback()
            return False
        session.commit()
    except Exception:
        session.rollback()
        raise

    job_id, url = job["id"], job["repository_url"]
    logger.info("Processing ingestion job %s for %s (attempt %s)", job_id, url, job["attempts"])

    if job["attempts"] > settings.max_job_attempts:
        _record_failure(job_id, f"Indexing was interrupted {job['attempts'] - 1} times, so it was stopped. "
                                "The repository may be too large for this server.")
        session.close()
        return True

    try:
        def on_progress(stage: str):
            progress_session = get_session()
            try:
                update_job_progress(progress_session, job_id, stage)
                progress_session.commit()
            finally:
                progress_session.close()

        # ingest_repository is synchronous, CPU/IO-bound (cloning, parsing,
        # embedding) — run it off the event loop so it doesn't stall other
        # requests (e.g. /chat) being served by this same FastAPI process.
        result = await asyncio.to_thread(ingest_repository, session, url, on_progress, job["force"])

        done_session = get_session()
        try:
            complete_job(done_session, job_id, result["files_indexed"], result["chunks_indexed"])
            done_session.commit()
        finally:
            done_session.close()

        logger.info("Job %s completed: %s", job_id, result)
    except Exception as e:
        logger.exception("Job %s failed", job_id)
        session.rollback()
        # Our own IngestionErrors are written for users ("repository is too
        # large"). Anything else can carry internals (SQL, file paths), and
        # job status is publicly readable, so users get a generic message and
        # the details stay in the server log above.
        _record_failure(job_id, str(e) if isinstance(e, IngestionError) else _INTERNAL_ERROR_MESSAGE)
    finally:
        session.close()

    return True


def _record_failure(job_id: int, message: str) -> None:
    fail_session = get_session()
    try:
        fail_job(fail_session, job_id, message)
        fail_session.commit()
    finally:
        fail_session.close()


_RETENTION_INTERVAL_SECONDS = 3600
_last_retention_run = 0.0


def run_retention_if_due(now: float | None = None) -> dict | None:
    """Delete expired chats/logs/jobs, at most once an hour."""
    global _last_retention_run
    now = now if now is not None else time.monotonic()
    if settings.log_retention_days <= 0:
        return None
    ran_recently = _last_retention_run and (now - _last_retention_run) < _RETENTION_INTERVAL_SECONDS
    if ran_recently:
        return None
    _last_retention_run = now
    session = get_session()
    try:
        deleted = delete_expired_records(session, settings.log_retention_days)
        session.commit()
        if any(deleted.values()):
            logger.info("Retention cleanup deleted %s", deleted)
        return deleted
    except Exception:
        session.rollback()
        logger.exception("Retention cleanup failed")
        return None
    finally:
        session.close()


async def worker_loop():
    logger.info("Ingestion worker loop started (poll interval=%ss)", settings.worker_poll_interval_seconds)
    while True:
        await asyncio.to_thread(run_retention_if_due)
        try:
            processed = await _process_one_job()
        except Exception:
            logger.exception("Worker loop iteration failed")
            processed = False
        if not processed:
            await asyncio.sleep(settings.worker_poll_interval_seconds)


def start_worker() -> None:
    global _worker_task
    if _worker_task is None:
        session = get_session()
        try:
            requeued = requeue_orphaned_jobs(session)
            session.commit()
            if requeued:
                logger.warning("Re-queued %s job(s) left running by a previous process", requeued)
        finally:
            session.close()
        _worker_task = asyncio.create_task(worker_loop())


def stop_worker() -> None:
    global _worker_task
    if _worker_task is not None:
        _worker_task.cancel()
        _worker_task = None

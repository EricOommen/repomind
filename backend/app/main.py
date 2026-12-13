"""
RepoMind API — FastAPI backend.

Routers:
  app/api/repositories.py  — POST /repositories/ingest, GET /repositories/jobs/{id}, GET /repositories/{owner}/{name}
  app/api/chat.py           — POST /chat
  app/api/evaluation.py     — GET /evaluation/latest
  GET /health, /health/ready — liveness; readiness (database reachable)
  GET /meta                 — facts the UI shows (e.g. chat retention period)
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api import chat, evaluation, repositories
from app.config import settings
from app.database.session import get_session, run_migrations
from app.services import tracing
from app.services.ingestion_worker import start_worker, stop_worker


@asynccontextmanager
async def lifespan(app: FastAPI):
    run_migrations()
    start_worker()
    yield
    stop_worker()
    tracing.flush()   # send any buffered traces before the process exits


app = FastAPI(title="RepoMind API", version="0.3.0", lifespan=lifespan)
logger = logging.getLogger("repomind.api")


# Registered before CORS, so CORS wraps it: an unexpected error still gets
# CORS headers and the browser can read the JSON message. (A plain
# exception handler for Exception runs outside CORS in Starlette, so the
# browser would only report a CORS failure.)
@app.middleware("http")
async def json_errors(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Something went wrong on the server. Please try again."},
        )


app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_allow_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(repositories.router)
app.include_router(chat.router)
app.include_router(evaluation.router)


@app.get("/meta")
def meta():
    """Facts the frontend shows users, e.g. how long chats are kept."""
    return {
        "log_retention_days": settings.log_retention_days,
        "tracing_enabled": tracing.is_enabled(),
    }


@app.get("/health")
def health():
    """Liveness: the process is up. Deliberately doesn't touch the database,
    so a paused database doesn't make the platform restart a healthy server
    in a loop. Point Render's health check here."""
    return {"status": "ok"}


@app.get("/health/ready")
def ready():
    """Readiness: can the server actually answer questions right now?
    Checks the database (e.g. a paused free-tier Supabase project)."""
    try:
        session = get_session()
        try:
            session.execute(text("SELECT 1"))
        finally:
            session.close()
    except Exception:
        logger.exception("Readiness check: database unreachable")
        return JSONResponse(status_code=503, content={"status": "unavailable", "database": "unreachable"})
    return {"status": "ok", "database": "ok"}

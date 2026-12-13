"""
Database engine/session setup + idempotent migration runner.

Running the migration file on startup (rather than requiring a separate
`alembic upgrade` step) keeps the free-tier deployment simple: Render's
Docker container just needs DATABASE_URL set, and the schema self-heals on
boot. For anything beyond a portfolio demo you'd want real Alembic
migrations instead of this.
"""
from pathlib import Path

from sqlalchemy import create_engine, make_url, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

_MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "database" / "migrations"

def normalize_database_url(url: str) -> str:
    """Point plain postgres URLs at the psycopg (v3) driver.

    requirements.txt installs psycopg 3, but SQLAlchemy 2.0 maps a bare
    `postgresql://` (or Heroku/Supabase-style `postgres://`) URL to psycopg2,
    which isn't installed, so the app would fail at startup. Connection
    strings copied from Supabase/Render are bare, so fix them up here
    instead of making every user remember the `+psycopg` suffix.
    """
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def connect_args_for(url: str) -> dict:
    """Supabase's transaction pooler (port 6543) hands each transaction to
    whichever server connection is free, so a statement prepared on one
    connection may not exist on the next. psycopg prepares statements
    automatically after 5 executions, which then fails with "prepared
    statement does not exist". prepare_threshold=None turns that off.

    The session pooler (port 5432) keeps one server connection per client
    and supports prepared statements; it's the one the README recommends."""
    if make_url(url).port == 6543:
        return {"prepare_threshold": None}
    return {}


def _create_engine(url: str):
    url = normalize_database_url(url)
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args_for(url))


engine = _create_engine(settings.database_url) if settings.database_url else None
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False) if engine else None


def get_session() -> Session:
    if SessionLocal is None:
        raise RuntimeError(
            "DATABASE_URL is not configured. RepoMind's job queue, relationship "
            "graph, and conversation history all require Postgres — set "
            "DATABASE_URL (e.g. a free Supabase project) in your .env."
        )
    return SessionLocal()


def run_migrations() -> None:
    if engine is None:
        return
    sql_files = sorted(_MIGRATIONS_DIR.glob("*.sql"))
    with engine.begin() as conn:
        for sql_file in sql_files:
            conn.execute(text(sql_file.read_text()))

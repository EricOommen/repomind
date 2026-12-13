"""
SQLAlchemy ORM models mirroring database/migrations/001_init.sql.

We use raw SQL (via session.execute(text(...))) for the hot-path retrieval
queries (vector search, FTS, graph traversal) because those need
Postgres/pgvector-specific operators that don't map cleanly onto the ORM —
but these models give us a typed, inspectable schema for everything else
(ingestion, job queue, conversations) and let `Base.metadata` double-check
the raw-SQL migration stays in sync.
"""
from __future__ import annotations

from sqlalchemy import (
    ARRAY, Column, DateTime, ForeignKey, Integer, String, Text, func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    api_key_hash = Column(String, unique=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Repository(Base):
    __tablename__ = "repositories"
    id = Column(Integer, primary_key=True)
    owner = Column(String, nullable=False)
    name = Column(String, nullable=False)
    url = Column(String, nullable=False)
    default_branch = Column(String)
    stars = Column(Integer)
    languages = Column(JSONB)
    indexed_commit = Column(String)
    indexed_at = Column(DateTime(timezone=True))
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    files = relationship("File", back_populates="repository", cascade="all, delete-orphan")
    chunks = relationship("CodeChunk", back_populates="repository", cascade="all, delete-orphan")

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"


class File(Base):
    __tablename__ = "files"
    id = Column(Integer, primary_key=True)
    repository_id = Column(Integer, ForeignKey("repositories.id", ondelete="CASCADE"), nullable=False)
    path = Column(String, nullable=False)
    language = Column(String)
    size_bytes = Column(Integer)
    commit_sha = Column(String)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    repository = relationship("Repository", back_populates="files")


class CodeChunk(Base):
    __tablename__ = "code_chunks"
    id = Column(Integer, primary_key=True)
    repository_id = Column(Integer, ForeignKey("repositories.id", ondelete="CASCADE"), nullable=False)
    file_id = Column(Integer, ForeignKey("files.id", ondelete="CASCADE"), nullable=False)
    content = Column(Text, nullable=False)
    # embedding column intentionally omitted here — pgvector type is managed via raw SQL
    language = Column(String)
    chunk_type = Column(String)
    class_name = Column(String)
    function_name = Column(String)
    start_line = Column(Integer, nullable=False)
    end_line = Column(Integer, nullable=False)
    metadata_ = Column("metadata", JSONB)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    repository = relationship("Repository", back_populates="chunks")


class ChunkRelationship(Base):
    __tablename__ = "chunk_relationships"
    id = Column(Integer, primary_key=True)
    repository_id = Column(Integer, ForeignKey("repositories.id", ondelete="CASCADE"), nullable=False)
    source_chunk_id = Column(Integer, ForeignKey("code_chunks.id", ondelete="CASCADE"))
    target_chunk_id = Column(Integer, ForeignKey("code_chunks.id", ondelete="CASCADE"))
    target_symbol = Column(String)
    relation_type = Column(String, nullable=False)  # CALLS | IMPORTS | CONTAINS | INHERITS_FROM
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"
    id = Column(Integer, primary_key=True)
    repository_url = Column(String, nullable=False)
    status = Column(String, nullable=False, default="pending")
    progress_stage = Column(String)
    error_message = Column(Text)
    files_indexed = Column(Integer)
    chunks_indexed = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    started_at = Column(DateTime(timezone=True))
    finished_at = Column(DateTime(timezone=True))


class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(Integer, primary_key=True)
    repository_id = Column(Integer, ForeignKey("repositories.id", ondelete="CASCADE"), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"
    id = Column(Integer, primary_key=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    citations = Column(JSONB)
    retrieval_log_id = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    conversation = relationship("Conversation", back_populates="messages")


class RetrievalLog(Base):
    __tablename__ = "retrieval_logs"
    id = Column(Integer, primary_key=True)
    repository_id = Column(Integer, ForeignKey("repositories.id", ondelete="CASCADE"), nullable=False)
    query = Column(Text, nullable=False)
    route = Column(String)
    retrieved_chunk_ids = Column(ARRAY(Integer))
    vector_latency_ms = Column(Integer)
    bm25_latency_ms = Column(Integer)
    rerank_latency_ms = Column(Integer)
    generation_latency_ms = Column(Integer)
    total_latency_ms = Column(Integer)
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

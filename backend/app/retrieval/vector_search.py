"""Dense vector search against pgvector."""
import json
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.retrieval.embeddings import EmbeddingModelMismatch, active_embedding_model


@dataclass
class VectorHit:
    chunk_id: int
    file_path: str
    content: str
    language: str
    chunk_type: str
    class_name: str | None
    function_name: str | None
    start_line: int
    end_line: int
    score: float  # cosine similarity, higher is better


def ensure_embedding_model(session: Session, repository_id: int) -> None:
    """Refuse to vector-search a repository indexed with a different
    embedding model: its vectors live in another space (often another
    dimension), so similarity scores against today's query vector would be
    meaningless or an error. Call before embedding the query, so a mismatch
    doesn't cost an API call."""
    indexed_with = session.execute(
        text("SELECT embedding_model FROM repositories WHERE id = :r"), {"r": repository_id},
    ).scalar()
    current = active_embedding_model()
    if indexed_with != current:
        raise EmbeddingModelMismatch(
            f"This repository was indexed with a different embedding model ({indexed_with or 'unknown'}) "
            f"than the server now uses ({current}). Index it again from the dashboard to ask questions about it."
        )


def vector_search(session: Session, repository_id: int, query_vector, top_k: int | None = None) -> list[VectorHit]:
    top_k = top_k or settings.vector_top_k
    ensure_embedding_model(session, repository_id)
    rows = session.execute(text("""
        SELECT cc.id, f.path AS file_path, cc.content, cc.language, cc.chunk_type,
               cc.class_name, cc.function_name, cc.start_line, cc.end_line,
               1 - (cc.embedding <=> :qvec) AS score
        FROM code_chunks cc
        JOIN files f ON f.id = cc.file_id
        WHERE cc.repository_id = :repo_id
        ORDER BY cc.embedding <=> :qvec
        LIMIT :top_k
    """), {
        "repo_id": repository_id,
        "qvec": json.dumps(query_vector.tolist() if hasattr(query_vector, "tolist") else list(query_vector)),
        "top_k": top_k,
    }).fetchall()

    return [
        VectorHit(
            chunk_id=r.id, file_path=r.file_path, content=r.content, language=r.language,
            chunk_type=r.chunk_type, class_name=r.class_name, function_name=r.function_name,
            start_line=r.start_line, end_line=r.end_line, score=float(r.score),
        )
        for r in rows
    ]

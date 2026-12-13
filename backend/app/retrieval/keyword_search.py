"""
Identifier-name matching via trigram similarity (pg_trgm).

Questions often name a function or class directly ("where is create_user
implemented?"). This finds chunks whose function/class name closely matches
some part of the question, tolerating small differences (typos, partial
names, snake_case vs spaces).

It uses `word_similarity(name, question)`, which compares the name with the
best-matching *part* of the question. Plain `similarity()` compared the name
with the whole question, so longer questions diluted the score below the
threshold (measured: 0.156 vs word_similarity's 1.0 on the same question).

Its results form their own ranked list for RRF (see hybrid_search.py),
rather than being merged by raw score with BM25, whose scores are on a
different scale.

Full-text keyword ranking lives in bm25_search.py.
"""
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings


@dataclass
class KeywordHit:
    chunk_id: int
    file_path: str
    content: str
    language: str
    chunk_type: str
    class_name: str | None
    function_name: str | None
    start_line: int
    end_line: int
    score: float  # BM25 score or trigram word similarity; higher is better


def identifier_search(session: Session, repository_id: int, query: str, top_k: int | None = None) -> list[KeywordHit]:
    top_k = top_k or settings.bm25_top_k
    rows = session.execute(text("""
        WITH named AS (
            SELECT cc.*, f.path AS file_path,
                   COALESCE(cc.function_name, cc.class_name) AS name
            FROM code_chunks cc JOIN files f ON f.id = cc.file_id
            WHERE cc.repository_id = :repo_id
        )
        SELECT id, file_path, content, language, chunk_type, class_name, function_name,
               start_line, end_line, word_similarity(name, :query) AS score
        FROM named
        WHERE name IS NOT NULL
          -- very short names (get, run, id) match too many questions by accident
          AND char_length(name) >= 4
          AND word_similarity(name, :query) >= :threshold
        ORDER BY score DESC, char_length(name) DESC
        LIMIT :top_k
    """), {
        "repo_id": repository_id, "query": query, "top_k": top_k,
        "threshold": settings.identifier_similarity_threshold,
    }).fetchall()

    return [
        KeywordHit(
            chunk_id=r.id, file_path=r.file_path, content=r.content, language=r.language,
            chunk_type=r.chunk_type, class_name=r.class_name, function_name=r.function_name,
            start_line=r.start_line, end_line=r.end_line, score=float(r.score),
        )
        for r in rows
    ]

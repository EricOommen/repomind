"""
Hybrid retrieval: fuses three rankings with Reciprocal Rank Fusion (RRF),
then reranks the fused candidates with a cross-encoder.

  1. vector search      (meaning; pgvector cosine similarity)
  2. BM25               (words, rare ones weighted up; bm25_search.py)
  3. identifier names   (function/class name trigram match; keyword_search.py)

RRF(d) = sum over ranking lists r of 1 / (k + rank_r(d))

RRF is rank-based rather than score-based, so it combines cleanly across
methods whose raw scores live on totally different scales (cosine similarity,
BM25, trigram similarity) without ad-hoc normalization, unlike a weighted
sum of normalized scores, which is sensitive to each method's score
distribution.
"""
import time
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.config import settings
from app.retrieval.embeddings import chunk_text_for_model, embed_query, rerank, reranker_enabled
from app.retrieval.bm25_search import bm25_search
from app.retrieval.keyword_search import identifier_search
from app.retrieval.vector_search import ensure_embedding_model, vector_search


@dataclass
class FusedChunk:
    chunk_id: int
    file_path: str
    content: str
    language: str
    chunk_type: str
    class_name: str | None
    function_name: str | None
    start_line: int
    end_line: int
    vector_rank: int | None = None
    bm25_rank: int | None = None
    identifier_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0

    @property
    def symbol(self) -> str:
        if self.function_name and self.class_name and self.chunk_type == "method":
            return f"{self.class_name}.{self.function_name}"
        return self.function_name or self.class_name or ""


def reciprocal_rank_fusion(
    vector_hits: list, keyword_hits: list, identifier_hits: list | None = None,
    k: int | None = None,
) -> list[FusedChunk]:
    """Fuse up to three ranked lists. A chunk's score is the sum of
    1 / (k + rank) over every list it appears in, so chunks that several
    methods agree on rise above chunks only one method liked."""
    k = k or settings.rrf_k
    scores: dict[int, float] = {}
    chunk_by_id: dict[int, FusedChunk] = {}
    ranks: dict[str, dict[int, int]] = {"vector": {}, "bm25": {}, "identifier": {}}

    named_lists = (("vector", vector_hits), ("bm25", keyword_hits), ("identifier", identifier_hits or []))
    for list_name, hits in named_lists:
        for rank, hit in enumerate(hits, start=1):
            if hit.chunk_id in ranks[list_name]:
                continue  # a chunk counts once per list, at its best rank
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            ranks[list_name][hit.chunk_id] = rank
            if hit.chunk_id not in chunk_by_id:
                chunk_by_id[hit.chunk_id] = FusedChunk(
                    chunk_id=hit.chunk_id, file_path=hit.file_path, content=hit.content,
                    language=hit.language, chunk_type=hit.chunk_type, class_name=hit.class_name,
                    function_name=hit.function_name, start_line=hit.start_line, end_line=hit.end_line,
                )

    fused = []
    for chunk_id, rrf_score in scores.items():
        fc = chunk_by_id[chunk_id]
        fc.rrf_score = rrf_score
        fc.vector_rank = ranks["vector"].get(chunk_id)
        fc.bm25_rank = ranks["bm25"].get(chunk_id)
        fc.identifier_rank = ranks["identifier"].get(chunk_id)
        fused.append(fc)

    # Ties broken by chunk id so results are deterministic.
    fused.sort(key=lambda f: (-f.rrf_score, f.chunk_id))
    return fused


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


def fused_candidates(session: Session, repository_id: int, query: str, timings: dict | None = None) -> list[FusedChunk]:
    """Run all three retrievers and fuse them (no reranking). If `timings` is
    given, each stage's milliseconds are recorded in it."""
    timings = timings if timings is not None else {}
    ensure_embedding_model(session, repository_id)
    t0 = time.monotonic()
    vector_hits = vector_search(session, repository_id, embed_query(query), settings.vector_top_k)
    timings["vector"] = _ms(t0)
    t0 = time.monotonic()
    bm25_hits = bm25_search(session, repository_id, query, settings.bm25_top_k)
    timings["bm25"] = _ms(t0)
    t0 = time.monotonic()
    identifier_hits = identifier_search(session, repository_id, query, settings.bm25_top_k)
    timings["identifier"] = _ms(t0)
    return reciprocal_rank_fusion(vector_hits, bm25_hits, identifier_hits)


def rerank_candidates(query: str, candidates: list[FusedChunk]) -> list[FusedChunk]:
    """Cross-encoder reranking when RERANKER=local; otherwise the candidates
    keep their incoming (RRF) order."""
    if not candidates:
        return []
    if not reranker_enabled():
        return list(candidates)
    scores = rerank(query, [chunk_text_for_model(c.file_path, c.symbol, c.content) for c in candidates])
    for c, score in zip(candidates, scores):
        c.rerank_score = score
    return sorted(candidates, key=lambda c: -c.rerank_score)


def hybrid_search(session: Session, repository_id: int, query: str, timings: dict | None = None) -> list[FusedChunk]:
    timings = timings if timings is not None else {}
    fused = fused_candidates(session, repository_id, query, timings)
    t0 = time.monotonic()
    reranked = rerank_candidates(query, fused[: settings.hybrid_top_k])
    timings["rerank"] = _ms(t0)
    return reranked[: settings.final_top_k]

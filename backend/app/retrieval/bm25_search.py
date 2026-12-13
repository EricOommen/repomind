"""
Real BM25 keyword search with a code-aware tokenizer.

Why not Postgres full-text search (ts_rank)? Two measured problems:
  - plainto_tsquery ANDs every question word, so a natural question like
    "Where is create_record implemented?" matched 0 chunks (the code never
    says "implemented"). BM25 scores any-word matches and ranks by how many
    and how rare they are.
  - ts_rank has no notion of how common a word is across the repo, so a
    chunk repeating `self` outranked the chunk containing the rare word the
    question was actually about. BM25's IDF weights rare words (identifiers)
    far above ubiquitous ones (self, return, def).

The index is built per repository in memory from the chunks in Postgres and
cached. It is rebuilt when the repository's `indexed_at` changes (i.e. after
a re-index) or after a process restart. At RepoMind's scale (one repo, a few
thousand chunks) a build is quick; this design would not suit millions of
documents, where a search engine or a BM25 Postgres extension fits better.
"""
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.retrieval.keyword_search import KeywordHit

# --- Tokenizer -------------------------------------------------------------

# Identifier-ish runs; dots, parens, operators etc. act as separators, so
# `self.validate(name)` yields self / validate / name.
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
# camelCase / PascalCase boundaries: createUser -> create|User,
# HTTPResponse -> HTTP|Response, parseV2Data -> parse|V2|Data
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# English filler that appears in questions and comments. Code words like
# `self` and `return` are deliberately NOT removed: BM25's IDF already
# down-weights words that appear everywhere.
_STOPWORDS = frozenset("""
a an and are as at be by can could did do does done for from has have how i
if in into is it its me my of on or our should so than that the their them
then there these this those to us was we were what when where which who why
will with would you your
""".split())


def tokenize(text_: str) -> list[str]:
    """Split code or a question into lowercase search terms.

    Each identifier contributes its parts plus one joined form, so
    `create_user`, `createUser` and `CreateUser` all produce
    ["create", "user", "createuser"]. The parts let "create user" match;
    the joined form gives an extra (rare, hence high-IDF) match when the
    question names the identifier itself.
    """
    tokens: list[str] = []
    for word in _WORD_RE.findall(text_):
        parts = [p for p in _CAMEL_RE.sub("_", word).lower().split("_") if p]
        if len(parts) > 1:
            tokens.extend(parts)
            tokens.append("".join(parts))
        elif parts:
            tokens.append(parts[0])
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


class _LuceneIdfBM25(BM25Okapi):
    """BM25 with Lucene/Elasticsearch's IDF: log(1 + (N - n + 0.5) / (n + 0.5)).

    rank-bm25's BM25Okapi uses the classic log((N - n + 0.5) / (n + 0.5)),
    which is exactly 0 for a word in half the chunks and negative above that
    (rank-bm25 then floors it). Measured effect: on a 2-chunk repo every word
    got IDF 0 and BM25 returned nothing for "process data handler". The
    Lucene form keeps the same ordering by rarity but is always positive.
    """

    def _calc_idf(self, nd):
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


# --- Per-repository index cache --------------------------------------------

@dataclass
class _RepoIndex:
    version: str            # repositories.indexed_at at build time
    chunk_ids: list[int]
    bm25: _LuceneIdfBM25 | None  # None when the repo has no chunks


_cache: "OrderedDict[int, _RepoIndex]" = OrderedDict()
_lock = threading.Lock()


def _current_version(session: Session, repository_id: int) -> str | None:
    row = session.execute(
        text("SELECT indexed_at FROM repositories WHERE id = :r"), {"r": repository_id},
    ).fetchone()
    return str(row[0]) if row else None


def _build_index(session: Session, repository_id: int, version: str) -> _RepoIndex:
    rows = session.execute(text("""
        SELECT cc.id, cc.content, f.path
        FROM code_chunks cc JOIN files f ON f.id = cc.file_id
        WHERE cc.repository_id = :r
        ORDER BY cc.id
    """), {"r": repository_id}).fetchall()
    if not rows:
        return _RepoIndex(version=version, chunk_ids=[], bm25=None)

    # The file path is indexed too, so "auth middleware" can match
    # auth/middleware.py even if the code never spells it out.
    corpus = [tokenize(f"{r.path} {r.content}") or ["__empty__"] for r in rows]
    return _RepoIndex(version=version, chunk_ids=[r.id for r in rows], bm25=_LuceneIdfBM25(corpus))


def _get_index(session: Session, repository_id: int) -> _RepoIndex | None:
    version = _current_version(session, repository_id)
    if version is None:
        return None
    with _lock:
        cached = _cache.get(repository_id)
        if cached is not None and cached.version == version:
            _cache.move_to_end(repository_id)
            return cached
        # Built under the lock so concurrent first queries don't each build
        # the same index. Builds are short at this scale.
        index = _build_index(session, repository_id, version)
        _cache[repository_id] = index
        _cache.move_to_end(repository_id)
        while len(_cache) > settings.bm25_cache_max_repos:
            _cache.popitem(last=False)
        return index


def clear_cache() -> None:
    with _lock:
        _cache.clear()


# --- Search ----------------------------------------------------------------

def bm25_search(session: Session, repository_id: int, query: str, top_k: int | None = None) -> list[KeywordHit]:
    top_k = top_k or settings.bm25_top_k
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    index = _get_index(session, repository_id)
    if index is None or index.bm25 is None:
        return []

    scores = index.bm25.get_scores(query_tokens)
    order = np.argsort(-scores)[:top_k]
    ranked = [(index.chunk_ids[i], float(scores[i])) for i in order if scores[i] > 0]
    if not ranked:
        return []

    ids = [chunk_id for chunk_id, _ in ranked]
    rows = session.execute(text("""
        SELECT cc.id, f.path AS file_path, cc.content, cc.language, cc.chunk_type,
               cc.class_name, cc.function_name, cc.start_line, cc.end_line
        FROM code_chunks cc JOIN files f ON f.id = cc.file_id
        WHERE cc.id = ANY(:ids)
    """), {"ids": ids}).fetchall()
    row_by_id = {r.id: r for r in rows}

    hits = []
    for chunk_id, score in ranked:
        r = row_by_id.get(chunk_id)
        if r is None:  # chunk deleted by a re-index racing this query
            continue
        hits.append(KeywordHit(
            chunk_id=r.id, file_path=r.file_path, content=r.content, language=r.language,
            chunk_type=r.chunk_type, class_name=r.class_name, function_name=r.function_name,
            start_line=r.start_line, end_line=r.end_line, score=score,
        ))
    return hits


def bm25_scores(session: Session, repository_id: int, query: str, chunk_ids: list[int]) -> dict[int, float]:
    """BM25 score of specific chunks for a query. Orders capped graph results
    when no reranker is configured (RERANKER=none): cheap, and it prefers
    callers whose code shares the question's rarer words."""
    query_tokens = tokenize(query)
    index = _get_index(session, repository_id)
    if not query_tokens or index is None or index.bm25 is None:
        return {cid: 0.0 for cid in chunk_ids}
    scores = index.bm25.get_scores(query_tokens)
    position = {cid: i for i, cid in enumerate(index.chunk_ids)}
    return {cid: float(scores[position[cid]]) if cid in position else 0.0 for cid in chunk_ids}

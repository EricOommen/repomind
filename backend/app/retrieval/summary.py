"""
Retrieval for overview questions ("explain the architecture", "what does
this project do").

Hybrid search returns the 5 chunks most similar to the question's words,
which suits "how does X work" but not an overview: "architecture" matches
whatever chunk happens to mention it. An overview needs breadth, so this
picks:

  1. the repository README (its first chunk), if there is one;
  2. the most depended-on files, measured with the code graph: a file's
     score is how many *other* files call into it or inherit from it.
     Each contributes its most-used chunk (e.g. the core class);
  3. hybrid search results to fill any remaining slots, one per file.
"""
import re
from collections import defaultdict

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.retrieval.hybrid_search import FusedChunk, fused_candidates

_COLUMNS = """
    cc.id, f.path AS file_path, cc.content, cc.language, cc.chunk_type,
    cc.class_name, cc.function_name, cc.start_line, cc.end_line
"""


# Tests, docs and examples describe or exercise the code; they aren't its
# architecture. (Tests also inherit from each other, which would otherwise
# make them look "depended on".)
_NON_CORE = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs|testing|examples?|docs?|benchmarks?)/"
    r"|(^|/)test_[^/]*$|_test\.\w+$|\.(test|spec)\.\w+$|(^|/)conftest\.py$",
    re.IGNORECASE,
)


def _is_core(path: str) -> bool:
    return not _NON_CORE.search(path)


def _to_chunk(r) -> FusedChunk:
    return FusedChunk(
        chunk_id=r.id, file_path=r.file_path, content=r.content, language=r.language,
        chunk_type=r.chunk_type, class_name=r.class_name, function_name=r.function_name,
        start_line=r.start_line, end_line=r.end_line,
    )


def _fetch(session: Session, ids: list[int]) -> dict[int, FusedChunk]:
    if not ids:
        return {}
    rows = session.execute(text(f"""
        SELECT {_COLUMNS} FROM code_chunks cc JOIN files f ON f.id = cc.file_id
        WHERE cc.id = ANY(:ids)
    """), {"ids": ids}).fetchall()
    return {r.id: _to_chunk(r) for r in rows}


def summary_search(session: Session, repository_id: int, question: str) -> list[FusedChunk]:
    limit = settings.summary_max_chunks
    picked: list[FusedChunk] = []
    files_used: set[str] = set()

    # 1) README at the repository root
    readme = session.execute(text(f"""
        SELECT {_COLUMNS} FROM code_chunks cc JOIN files f ON f.id = cc.file_id
        WHERE cc.repository_id = :r AND f.path ~* '^readme(\\.[a-z]+)?$'
        ORDER BY cc.start_line LIMIT 1
    """), {"r": repository_id}).fetchone()
    if readme:
        picked.append(_to_chunk(readme))
        files_used.add(readme.file_path)

    # 2) most depended-on files, by distinct other files pointing into them
    edges = session.execute(text("""
        SELECT DISTINCT tgt.id AS chunk_id, tgt.file_id AS target_file, src.file_id AS source_file
        FROM chunk_relationships cr
        JOIN code_chunks tgt ON tgt.id = cr.target_chunk_id
        JOIN code_chunks src ON src.id = cr.source_chunk_id
        WHERE cr.repository_id = :r
          AND cr.relation_type IN ('CALLS', 'INHERITS_FROM')
          AND src.file_id <> tgt.file_id
    """), {"r": repository_id}).fetchall()

    file_sources: dict[int, set[int]] = defaultdict(set)
    chunk_sources: dict[int, set[int]] = defaultdict(set)
    chunk_file: dict[int, int] = {}
    for e in edges:
        file_sources[e.target_file].add(e.source_file)
        chunk_sources[e.chunk_id].add(e.source_file)
        chunk_file[e.chunk_id] = e.target_file

    best_chunk_per_file: dict[int, int] = {}
    for chunk_id, sources in chunk_sources.items():
        f = chunk_file[chunk_id]
        current = best_chunk_per_file.get(f)
        if current is None or len(sources) > len(chunk_sources[current]):
            best_chunk_per_file[f] = chunk_id

    central_files = sorted(file_sources, key=lambda f: -len(file_sources[f]))
    candidate_ids = [best_chunk_per_file[f] for f in central_files if f in best_chunk_per_file]
    by_id = _fetch(session, candidate_ids)
    for chunk_id in candidate_ids:
        if len(picked) >= limit:
            break
        c = by_id.get(chunk_id)
        if c and c.file_path not in files_used and _is_core(c.file_path):
            picked.append(c)
            files_used.add(c.file_path)

    # 3) fill remaining slots with hybrid results, one per file
    if len(picked) < limit:
        for c in fused_candidates(session, repository_id, question):
            if len(picked) >= limit:
                break
            if c.file_path not in files_used and _is_core(c.file_path):
                picked.append(c)
                files_used.add(c.file_path)

    return picked

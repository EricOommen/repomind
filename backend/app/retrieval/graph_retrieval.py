"""
Graph-based retrieval over the code relationship graph (CALLS/IMPORTS/
CONTAINS/INHERITS_FROM), built during ingestion (see app/database/repository.py
insert_edges, app/ingestion/treesitter_parser.py for extraction).

This answers the class of question a vector/keyword index structurally
cannot: "which functions call X?", "what does this class inherit from?",
"what does this file import?" — these require traversing explicit edges,
not similarity search.
"""
import re
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings


@dataclass
class GraphChunk:
    chunk_id: int
    file_path: str
    content: str
    language: str
    chunk_type: str
    class_name: str | None
    function_name: str | None
    start_line: int
    end_line: int
    relation: str          # how this chunk relates to the queried symbol
    distance: int = 1      # hop count from the query symbol

    @property
    def symbol(self) -> str:
        if self.function_name and self.class_name and self.chunk_type == "method":
            return f"{self.class_name}.{self.function_name}"
        return self.function_name or self.class_name or ""


_CHUNK_COLUMNS = """
    cc.id, f.path AS file_path, cc.content, cc.language, cc.chunk_type,
    cc.class_name, cc.function_name, cc.start_line, cc.end_line
"""


def _row_to_chunk(row, relation: str, distance: int = 1) -> GraphChunk:
    return GraphChunk(
        chunk_id=row.id, file_path=row.file_path, content=row.content,
        language=row.language, chunk_type=row.chunk_type, class_name=row.class_name,
        function_name=row.function_name, start_line=row.start_line, end_line=row.end_line,
        relation=relation, distance=distance,
    )


def find_callers(session: Session, repository_id: int, symbol: str) -> list[GraphChunk]:
    """'Which functions call `symbol`?' — traverse CALLS edges where the
    target resolves to a chunk whose function_name (optionally qualified
    Class.method) matches, and return the calling chunks."""
    rows = session.execute(text(f"""
        SELECT {_CHUNK_COLUMNS}
        FROM chunk_relationships cr
        JOIN code_chunks cc ON cc.id = cr.source_chunk_id
        JOIN files f ON f.id = cc.file_id
        JOIN code_chunks target ON target.id = cr.target_chunk_id
        WHERE cr.repository_id = :repo_id
          AND cr.relation_type = 'CALLS'
          AND (target.function_name = :symbol
               OR (target.class_name || '.' || target.function_name) = :symbol)
    """), {"repo_id": repository_id, "symbol": symbol}).fetchall()
    return [_row_to_chunk(r, relation="CALLS") for r in rows]


def find_callees(session: Session, repository_id: int, symbol: str) -> list[GraphChunk]:
    """'What does `symbol` call?' — the inverse of find_callers."""
    rows = session.execute(text(f"""
        SELECT {_CHUNK_COLUMNS}
        FROM chunk_relationships cr
        JOIN code_chunks source ON source.id = cr.source_chunk_id
        JOIN code_chunks cc ON cc.id = cr.target_chunk_id
        JOIN files f ON f.id = cc.file_id
        WHERE cr.repository_id = :repo_id
          AND cr.relation_type = 'CALLS'
          AND (source.function_name = :symbol
               OR (source.class_name || '.' || source.function_name) = :symbol)
    """), {"repo_id": repository_id, "symbol": symbol}).fetchall()
    return [_row_to_chunk(r, relation="CALLS") for r in rows]


def find_subclasses(session: Session, repository_id: int, class_name: str) -> list[GraphChunk]:
    """'What inherits from `class_name`?' (its children; see find_parents for the reverse)."""
    rows = session.execute(text(f"""
        SELECT {_CHUNK_COLUMNS}
        FROM chunk_relationships cr
        JOIN code_chunks cc ON cc.id = cr.source_chunk_id
        JOIN files f ON f.id = cc.file_id
        WHERE cr.repository_id = :repo_id
          AND cr.relation_type = 'INHERITS_FROM'
          AND cr.target_symbol = :class_name
    """), {"repo_id": repository_id, "class_name": class_name}).fetchall()
    return [_row_to_chunk(r, relation="INHERITS_FROM") for r in rows]


def find_parents(session: Session, repository_id: int, class_name: str) -> list[GraphChunk]:
    """'What does `class_name` extend / inherit from?' (the inverse of find_subclasses).

    Returns the parent class chunks that exist in this repo, followed by the
    class's own definition. The definition matters because its first line
    (`class UserService(BaseService):`) names every parent, including ones
    from external libraries (e.g. pydantic's BaseModel) that have no chunk.
    """
    child_filter = """
        cr.repository_id = :repo_id
        AND cr.relation_type = 'INHERITS_FROM'
        AND child.class_name = :class_name
        AND child.function_name IS NULL
    """
    params = {"repo_id": repository_id, "class_name": class_name}
    parent_rows = session.execute(text(f"""
        SELECT DISTINCT {_CHUNK_COLUMNS}
        FROM chunk_relationships cr
        JOIN code_chunks child ON child.id = cr.source_chunk_id
        JOIN code_chunks cc ON cc.id = cr.target_chunk_id
        JOIN files f ON f.id = cc.file_id
        WHERE {child_filter}
    """), params).fetchall()
    child_rows = session.execute(text(f"""
        SELECT DISTINCT {_CHUNK_COLUMNS}
        FROM chunk_relationships cr
        JOIN code_chunks child ON child.id = cr.source_chunk_id
        JOIN code_chunks cc ON cc.id = child.id
        JOIN files f ON f.id = cc.file_id
        WHERE {child_filter}
    """), params).fetchall()
    return ([_row_to_chunk(r, relation="PARENT_OF") for r in parent_rows]
            + [_row_to_chunk(r, relation="INHERITS_FROM") for r in child_rows])


def _module_stem(name: str) -> str:
    """'signer.py' -> 'signer', 'services.user' -> 'services/user', 'utils' -> 'utils'."""
    name = name.strip().strip("`'\"")
    if re.search(r"\.(py|js|jsx|ts|tsx|java|mjs|cjs)$", name):
        return name.rsplit(".", 1)[0]
    return name.replace(".", "/")


def find_importers(session: Session, repository_id: int, module_name: str) -> list[GraphChunk]:
    """'Which files import `module_name`?'

    Matches the module as a whole path segment, so `user` matches `user`,
    `.user`, `services.user`, './user' or "../user", but not `user_utils` or
    `superuser` (the earlier substring match did)."""
    stem = _module_stem(module_name)
    segment = re.escape(stem.split("/")[-1])
    pattern = r"(^|[./'\"])" + segment + r"($|[./'\"])"
    rows = session.execute(text(f"""
        SELECT DISTINCT {_CHUNK_COLUMNS}
        FROM chunk_relationships cr
        JOIN code_chunks cc ON cc.id = cr.source_chunk_id
        JOIN files f ON f.id = cc.file_id
        WHERE cr.repository_id = :repo_id
          AND cr.relation_type = 'IMPORTS'
          AND cr.target_symbol ~* :pattern
        ORDER BY f.path
    """), {"repo_id": repository_id, "pattern": pattern}).fetchall()
    return [_row_to_chunk(r, relation="IMPORTS") for r in rows]


def find_imports_of(session: Session, repository_id: int, name: str) -> list[GraphChunk]:
    """'What does `name` import?' (the inverse of find_importers).

    `name` can be a file ('signer.py'), a module path ('services.user') or a
    class/function, which resolves to the file defining it. Returns the
    file's module-level chunk(s), which contain its import statements."""
    stem = _module_stem(name)
    path_pattern = r"(^|/)" + re.escape(stem) + r"\.\w+$"
    rows = session.execute(text(f"""
        SELECT DISTINCT {_CHUNK_COLUMNS}
        FROM chunk_relationships cr
        JOIN code_chunks cc ON cc.id = cr.source_chunk_id
        JOIN files f ON f.id = cc.file_id
        WHERE cr.repository_id = :repo_id
          AND cr.relation_type = 'IMPORTS'
          AND (
            f.path ~* :path_pattern
            OR f.id IN (
                SELECT file_id FROM code_chunks
                WHERE repository_id = :repo_id
                  AND (class_name = :name OR function_name = :name)
            )
          )
        ORDER BY f.path, cc.start_line
    """), {"repo_id": repository_id, "path_pattern": path_pattern, "name": name}).fetchall()
    return [_row_to_chunk(r, relation="IMPORTED_BY_FILE") for r in rows]


def find_members(session: Session, repository_id: int, class_name: str) -> list[GraphChunk]:
    """'What methods does `class_name` contain?'"""
    rows = session.execute(text(f"""
        SELECT {_CHUNK_COLUMNS}
        FROM chunk_relationships cr
        JOIN code_chunks cc ON cc.id = cr.target_chunk_id
        JOIN files f ON f.id = cc.file_id
        JOIN code_chunks source ON source.id = cr.source_chunk_id
        WHERE cr.repository_id = :repo_id
          AND cr.relation_type = 'CONTAINS'
          AND source.class_name = :class_name
          AND source.function_name IS NULL
    """), {"repo_id": repository_id, "class_name": class_name}).fetchall()
    return [_row_to_chunk(r, relation="CONTAINS") for r in rows]


# --- Symbol extraction from a natural-language question -------------------
# A lightweight heuristic: pull out backtick-quoted or bare identifier-looking
# tokens (snake_case / camelCase / PascalCase) as candidate symbols. Good
# enough for a query router; not a full NL-to-symbol resolver.
import re

_IDENTIFIER_RE = re.compile(
    r"`([A-Za-z_][\w]*)`"                                   # `backtick_quoted`
    r"|\b([A-Za-z_][A-Za-z0-9_]*)\(\)"                       # call_syntax()
    r"|\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b"                  # bare snake_case (no parens needed)
    r"|\b([a-z_][\w]*(?:\.[a-z_][\w]*)+)\b"                  # dotted.module.path
    r"|\b([A-Z][a-zA-Z0-9_]*)\b"                             # bare PascalCase / capitalized word
)

# A bare capitalized word (3rd regex group) is ambiguous: it could be a class
# name (PascalCase) or just the first word of a sentence ("Which", "Does",
# "Explain"...). Filter common sentence-starters / question words so the
# router isn't fed English words as candidate symbols.
_COMMON_WORDS = {
    "which", "does", "explain", "what", "where", "how", "why", "who", "when",
    "find", "show", "could", "would", "should", "can", "the", "this", "that",
    "compare", "describe", "list", "give", "tell", "are", "is",
}

# Used only as a last-resort fallback (see below) when nothing matched the
# stricter code-identifier patterns above — ordinary English stop words and
# the question's own trigger verbs, so we don't hand the router "functions"
# or "call" itself as if it were the symbol being asked about. A false
# positive here is low-risk: the query router only uses the first candidate,
# and a graph lookup for a symbol that doesn't actually exist simply returns
# no rows, which the orchestrator (app/services/rag_service.py) already
# treats as "fall back to hybrid search" — so over-extracting here never
# produces a wrong answer, only an occasional wasted graph lookup.
_ENGLISH_STOPWORDS = _COMMON_WORDS | {
    "functions", "function", "call", "calls", "called", "calling", "method",
    "methods", "class", "classes", "file", "files", "code", "repository",
    "repo", "project", "does", "implement", "implemented", "implements",
    "work", "works", "working", "about", "with", "from", "into", "that",
    "there", "here", "has", "have", "has", "for", "and", "its", "it's",
    # relationship trigger words: these say what is being asked, never which
    # symbol it's about ("which files import hashlib" -> hashlib, not import)
    "import", "imports", "imported", "importing", "importer", "importers",
    "use", "uses", "used", "using", "usage", "usages",
    "invoke", "invokes", "invoked", "invoking", "reference", "references", "referenced",
    "extend", "extends", "extended", "inherit", "inherits", "inherited",
    "subclass", "subclasses", "parent", "base", "super", "child", "derived",
    "caller", "callers", "callee", "callees", "member", "members",
    "module", "modules", "package", "packages", "library", "libraries",
    "dependency", "dependencies", "defined", "declared", "located", "places",
    "place", "all", "any", "other", "same", "list", "show", "find", "the",
}


def extract_candidate_symbols(question: str) -> list[str]:
    symbols = []
    for m in _IDENTIFIER_RE.finditer(question):
        sym = m.group(1) or m.group(2) or m.group(3) or m.group(4) or m.group(5)
        if not sym or len(sym) <= 2:
            continue
        # A bare capitalized word (group 5) is ambiguous: it could be a real
        # PascalCase class name or just a capitalized English word at a
        # sentence boundary ("Which", "Does"...) — filter only those, since
        # every other group already implies code-identifier syntax
        # (backticks, parens, snake_case, or a dotted path).
        if m.group(5) and sym.lower() in _COMMON_WORDS:
            continue
        symbols.append(sym)

    if not symbols:
        # Last-resort fallback: a bare lowercase word with no underscore and
        # no parens (e.g. "setup", "handler") is syntactically identical to
        # an English word, so it's excluded from the strict pass above to
        # keep that pass precise. Only reached when the strict pass found
        # nothing at all, trading some precision for recall.
        for word in re.findall(r"\b[a-z][a-z0-9]{2,}\b", question):
            if word not in _ENGLISH_STOPWORDS:
                symbols.append(word)
    # de-duplicate, preserve order
    seen = set()
    out = []
    for s in symbols:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out

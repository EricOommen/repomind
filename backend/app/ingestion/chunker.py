"""
Unified chunking entry point.

Tree-sitter (app/ingestion/treesitter_parser.py) handles python, javascript,
typescript, java with real syntax-tree parsing. Everything else (go, ruby,
c, cpp, rust, markdown, json, yaml, ...) falls back to fixed-size overlapping
windows — still usable for retrieval, just without structural metadata.
"""
from dataclasses import dataclass, field

from app.ingestion.github_loader import SourceFile
from app.ingestion.treesitter_parser import (
    TREE_SITTER_LANGUAGES, CodeEdge, ParsedChunk, parse_file,
)

FALLBACK_CHUNK_LINES = 60
FALLBACK_OVERLAP_LINES = 10


@dataclass
class Chunk:
    """Normalized chunk shape used by the rest of the pipeline, regardless of
    whether it came from tree-sitter or the fallback windower."""
    file_path: str
    language: str
    start_line: int
    end_line: int
    chunk_type: str
    class_name: str | None
    function_name: str | None
    text: str
    chunk_id: str = field(default="")

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = f"{self.file_path}:{self.start_line}-{self.end_line}"

    @property
    def symbol(self) -> str:
        if self.function_name and self.class_name and self.chunk_type == "method":
            return f"{self.class_name}.{self.function_name}"
        return self.function_name or self.class_name or ""


def _from_parsed(p: ParsedChunk) -> Chunk:
    return Chunk(
        file_path=p.file_path, language=p.language, start_line=p.start_line,
        end_line=p.end_line, chunk_type=p.chunk_type, class_name=p.class_name,
        function_name=p.function_name, text=p.text,
    )


def _chunk_fallback(source: SourceFile) -> list[Chunk]:
    lines = source.content.splitlines()
    chunks: list[Chunk] = []
    step = FALLBACK_CHUNK_LINES - FALLBACK_OVERLAP_LINES
    for start in range(0, len(lines), step):
        end = min(start + FALLBACK_CHUNK_LINES, len(lines))
        text = "\n".join(lines[start:end])
        if text.strip():
            chunks.append(Chunk(
                file_path=source.path, language=source.language,
                start_line=start + 1, end_line=end, chunk_type="fallback",
                class_name=None, function_name=None, text=text,
            ))
        if end == len(lines):
            break
    return chunks


def chunk_file(source: SourceFile) -> tuple[list[Chunk], list[CodeEdge]]:
    if source.language in TREE_SITTER_LANGUAGES:
        parsed_chunks, edges = parse_file(source)
        if parsed_chunks:
            return [_from_parsed(p) for p in parsed_chunks], edges
    return _chunk_fallback(source), []


def chunk_repo(files: list[SourceFile]) -> tuple[list[Chunk], list[CodeEdge]]:
    all_chunks: list[Chunk] = []
    all_edges: list[CodeEdge] = []
    for f in files:
        chunks, edges = chunk_file(f)
        all_chunks.extend(chunks)
        all_edges.extend(edges)
    return all_chunks, all_edges

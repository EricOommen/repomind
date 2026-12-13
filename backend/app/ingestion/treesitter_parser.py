"""
Tree-sitter based structure-aware parsing.

Replaces naive fixed-size chunking with real syntax trees: each function,
method, and class becomes its own retrieval unit with precise line ranges,
and we additionally extract CALLS / IMPORTS / CONTAINS / INHERITS_FROM
edges for the code relationship graph (see app/retrieval/graph.py).

Supported languages (the blueprint's "initially support Python, JavaScript,
TypeScript and Java"): python, javascript, typescript, java. Anything else
falls back to the fixed-size window chunker in app/ingestion/chunker.py.
"""
import logging
from dataclasses import dataclass, field

import tree_sitter_java as tsjava
import tree_sitter_javascript as tsjs
import tree_sitter_python as tspython
import tree_sitter_typescript as tsts
from tree_sitter import Language, Parser, Query, QueryCursor

from app.ingestion.github_loader import SourceFile

_log = logging.getLogger(__name__)

TREE_SITTER_LANGUAGES = {"python", "javascript", "typescript", "java"}


@dataclass
class ParsedChunk:
    file_path: str
    language: str
    start_line: int
    end_line: int
    chunk_type: str       # function | method | class | module
    class_name: str | None
    function_name: str | None
    text: str
    chunk_id: str = field(default="")

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = f"{self.file_path}:{self.start_line}-{self.end_line}"


@dataclass
class CodeEdge:
    file_path: str
    source_symbol: str     # qualified-ish name of the containing function/class, e.g. "UserService.create_user"
    source_start_line: int
    target_symbol: str     # the called/imported/inherited name (unresolved — resolution happens at store time)
    relation_type: str     # CALLS | IMPORTS | CONTAINS | INHERITS_FROM


def _load_language(lang: str) -> Language:
    if lang == "python":
        return Language(tspython.language())
    if lang == "javascript":
        return Language(tsjs.language())
    if lang == "typescript":
        return Language(tsts.language_typescript())
    if lang == "java":
        return Language(tsjava.language())
    raise ValueError(f"Unsupported tree-sitter language: {lang}")


_PARSERS: dict[str, Parser] = {}


def _get_parser(lang: str) -> Parser:
    if lang not in _PARSERS:
        _PARSERS[lang] = Parser(_load_language(lang))
    return _PARSERS[lang]


# --- Queries per language: capture definitions + call/import/inheritance sites ---

_DEFINITION_QUERIES = {
    "python": """
        (function_definition name: (identifier) @func.name) @func.def
        (class_definition name: (identifier) @class.name) @class.def
    """,
    "javascript": """
        (function_declaration name: (identifier) @func.name) @func.def
        (method_definition name: (property_identifier) @func.name) @func.def
        (class_declaration name: (identifier) @class.name) @class.def
        (variable_declarator name: (identifier) @func.name value: (arrow_function)) @func.def
    """,
    "typescript": """
        (function_declaration name: (identifier) @func.name) @func.def
        (method_definition name: (property_identifier) @func.name) @func.def
        (class_declaration name: (type_identifier) @class.name) @class.def
        (interface_declaration name: (type_identifier) @class.name) @class.def
        (variable_declarator name: (identifier) @func.name value: (arrow_function)) @func.def
    """,
    "java": """
        (method_declaration name: (identifier) @func.name) @func.def
        (class_declaration name: (identifier) @class.name) @class.def
        (interface_declaration name: (identifier) @class.name) @class.def
    """,
}

_CALL_QUERIES = {
    # Captures both plain calls (foo()) and attribute/method calls (self.foo(), obj.foo())
    # — for the latter we capture just the attribute name, e.g. "foo" from "self.foo()".
    "python": """
        (call function: (identifier) @call.name)
        (call function: (attribute attribute: (identifier) @call.name))
    """,
    "javascript": """
        (call_expression function: (identifier) @call.name)
        (call_expression function: (member_expression property: (property_identifier) @call.name))
    """,
    "typescript": """
        (call_expression function: (identifier) @call.name)
        (call_expression function: (member_expression property: (property_identifier) @call.name))
    """,
    "java": "(method_invocation name: (identifier) @call.name)",
}

_IMPORT_QUERIES = {
    "python": """
        (import_statement name: (dotted_name) @import.name)
        (import_from_statement module_name: (dotted_name) @import.name)
        (import_from_statement module_name: (relative_import) @import.name)
    """,
    "javascript": '(import_statement source: (string) @import.name)',
    "typescript": '(import_statement source: (string) @import.name)',
    "java": "(import_declaration (scoped_identifier) @import.name)",
}

# Parents a class inherits from. `implements` (TS, Java) is recorded as
# INHERITS_FROM too: for "what does X build on / what implements Y" questions
# the distinction rarely matters, and it keeps the graph to four edge types.
_INHERITANCE_QUERIES = {
    # Bases appear as Base, Base[T] (generics), mod.Base, or mod.Base[T].
    # Keyword arguments (metaclass=...) are nested deeper and not matched.
    "python": """
        (class_definition superclasses: (argument_list (identifier) @super.name))
        (class_definition superclasses: (argument_list (subscript value: (identifier) @super.name)))
        (class_definition superclasses: (argument_list (attribute attribute: (identifier) @super.name)))
        (class_definition superclasses: (argument_list (subscript value: (attribute attribute: (identifier) @super.name))))
    """,
    "javascript": "(class_heritage (identifier) @super.name)",
    # TS nests the parent inside extends_clause, unlike JS
    "typescript": """
        (extends_clause (identifier) @super.name)
        (implements_clause (type_identifier) @super.name)
        (implements_clause (generic_type (type_identifier) @super.name))
        (extends_type_clause (type_identifier) @super.name)
        (extends_type_clause (generic_type (type_identifier) @super.name))
    """,
    "java": """
        (superclass (type_identifier) @super.name)
        (superclass (generic_type (type_identifier) @super.name))
        (super_interfaces (type_list (type_identifier) @super.name))
        (super_interfaces (type_list (generic_type (type_identifier) @super.name)))
        (extends_interfaces (type_list (type_identifier) @super.name))
        (extends_interfaces (type_list (generic_type (type_identifier) @super.name)))
    """,
}


def _run_query(language: Language, root_node, query_src: str) -> dict:
    query = Query(language, query_src)
    cursor = QueryCursor(query)
    return cursor.captures(root_node)


def parse_file(source: SourceFile) -> tuple[list[ParsedChunk], list[CodeEdge]]:
    lang = source.language
    if lang not in TREE_SITTER_LANGUAGES:
        return [], []

    language = _load_language(lang)
    parser = _get_parser(lang)
    code_bytes = source.content.encode("utf-8", errors="ignore")
    tree = parser.parse(code_bytes)
    root = tree.root_node

    chunks: list[ParsedChunk] = []
    edges: list[CodeEdge] = []
    covered_lines: set[int] = set()

    # --- Definitions (functions/methods/classes) ---
    def_captures = _run_query(language, root, _DEFINITION_QUERIES[lang])
    func_def_nodes = list(def_captures.get("func.def", []))
    class_def_nodes = list(def_captures.get("class.def", []))
    def_nodes = func_def_nodes + class_def_nodes

    # Name lookups are kept separate per def kind (func vs class) so a class's
    # own name is never confused with a nested method's name sharing its span.
    # Within the correct candidate list, the own name is always the one with
    # the smallest start_byte inside the node's span (it appears right after
    # the "def"/"class"/"function" keyword, before any nested definitions).
    func_name_nodes = list(def_captures.get("func.name", []))
    class_name_nodes = list(def_captures.get("class.name", []))

    def _name_for(node, candidates) -> str | None:
        matches = [n for n in candidates if n.start_byte >= node.start_byte and n.end_byte <= node.end_byte]
        if not matches:
            return None
        matches.sort(key=lambda n: n.start_byte)
        return matches[0].text.decode("utf-8", errors="ignore")

    class_nodes = class_def_nodes

    def _enclosing_class(node) -> str | None:
        best = None
        best_span = None
        for c in class_nodes:
            if c.start_byte <= node.start_byte and node.end_byte <= c.end_byte and c is not node:
                span = c.end_byte - c.start_byte
                if best_span is None or span < best_span:
                    best = _name_for(c, class_name_nodes)
                    best_span = span
        return best

    def _chunk_bounds(node) -> tuple[int, int, int, int]:
        """Expand a definition to include what belongs to it but sits outside
        its node: decorators, `export`, and `const` for arrow functions.
        Returns (start_byte, end_byte, start_line, end_line).

        Without this, `@app.post("/login")` landed in a module chunk, separated
        from `def login`, and "which function handles /login?" lost its answer.
        Java annotations are already inside the method node.
        """
        outer = node
        # `const add = () => ...`: include `const` when it declares only this function
        if (outer.type == "variable_declarator" and outer.parent is not None
                and outer.parent.type in ("lexical_declaration", "variable_declaration")
                and outer.parent.named_child_count == 1):
            outer = outer.parent
        # Python: decorators wrap the definition in a decorated_definition node
        if outer.parent is not None and outer.parent.type == "decorated_definition":
            outer = outer.parent
        # JS/TS: `export` (and class decorators, which attach to the export statement)
        if outer.parent is not None and outer.parent.type == "export_statement":
            outer = outer.parent
        # TS/JS method decorators are separate siblings just before the method
        start = outer
        prev = outer.prev_named_sibling
        while prev is not None and prev.type == "decorator":
            start = prev
            prev = prev.prev_named_sibling
        return start.start_byte, outer.end_byte, start.start_point[0] + 1, outer.end_point[0] + 1

    for node in def_nodes:
        is_class = node in class_nodes
        name = _name_for(node, class_name_nodes if is_class else func_name_nodes) or ""
        enclosing_class = _enclosing_class(node)
        chunk_type = "class" if is_class else ("method" if enclosing_class else "function")

        start_byte, end_byte, start_line, end_line = _chunk_bounds(node)
        text = code_bytes[start_byte:end_byte].decode("utf-8", errors="ignore")

        chunks.append(ParsedChunk(
            file_path=source.path, language=lang, start_line=start_line, end_line=end_line,
            chunk_type=chunk_type, class_name=enclosing_class if not is_class else name,
            function_name=None if is_class else name, text=text,
        ))
        covered_lines.update(range(start_line, end_line + 1))

        if enclosing_class:
            edges.append(CodeEdge(
                file_path=source.path, source_symbol=enclosing_class,
                source_start_line=start_line, target_symbol=f"{enclosing_class}.{name}",
                relation_type="CONTAINS",
            ))

    # --- Calls (CALLS edges), attributed to the nearest enclosing def ---
    try:
        call_captures = _run_query(language, root, _CALL_QUERIES[lang])
        for call_node in call_captures.get("call.name", []):
            caller = None
            caller_span = None
            caller_node = None
            # Prefer the innermost (smallest-span) enclosing function/method over
            # the outer class, so a call inside a method attributes to the method.
            for def_node in func_def_nodes:
                if def_node.start_byte <= call_node.start_byte <= def_node.end_byte:
                    span = def_node.end_byte - def_node.start_byte
                    if caller_span is None or span < caller_span:
                        caller = _name_for(def_node, func_name_nodes)
                        caller_span = span
                        caller_node = def_node
            if caller and caller_node is not None:
                qualifying_class = _enclosing_class(caller_node)
                if qualifying_class:
                    caller = f"{qualifying_class}.{caller}"
            if caller:
                edges.append(CodeEdge(
                    file_path=source.path, source_symbol=caller,
                    source_start_line=call_node.start_point[0] + 1,
                    target_symbol=call_node.text.decode("utf-8", errors="ignore"),
                    relation_type="CALLS",
                ))
    except Exception:
        # Edge extraction is best-effort: one odd file shouldn't fail the whole
        # ingestion, but the failure must be visible rather than silently
        # producing a graph with missing edges.
        _log.warning("calls edge extraction failed for %s (%s)", source.path, lang, exc_info=True)

    # --- Imports (IMPORTS edges), attributed to the file itself ---
    try:
        import_captures = _run_query(language, root, _IMPORT_QUERIES[lang])
        for imp_node in import_captures.get("import.name", []):
            edges.append(CodeEdge(
                file_path=source.path, source_symbol=source.path,
                source_start_line=imp_node.start_point[0] + 1,
                target_symbol=imp_node.text.decode("utf-8", errors="ignore").strip('"\''),
                relation_type="IMPORTS",
            ))
    except Exception:
        # Edge extraction is best-effort: one odd file shouldn't fail the whole
        # ingestion, but the failure must be visible rather than silently
        # producing a graph with missing edges.
        _log.warning("imports edge extraction failed for %s (%s)", source.path, lang, exc_info=True)


    # --- Inheritance (INHERITS_FROM edges) ---
    try:
        super_captures = _run_query(language, root, _INHERITANCE_QUERIES[lang])
        for super_node in super_captures.get("super.name", []):
            # The innermost class containing the parent's name owns it
            # (matters for nested classes).
            containing = [c for c in class_nodes if c.start_byte <= super_node.start_byte <= c.end_byte]
            owner_node = min(containing, key=lambda c: c.end_byte - c.start_byte, default=None)
            owning_class = _name_for(owner_node, class_name_nodes) if owner_node is not None else None
            if owning_class:
                edges.append(CodeEdge(
                    file_path=source.path, source_symbol=owning_class,
                    source_start_line=super_node.start_point[0] + 1,
                    target_symbol=super_node.text.decode("utf-8", errors="ignore"),
                    relation_type="INHERITS_FROM",
                ))
    except Exception:
        # Edge extraction is best-effort: one odd file shouldn't fail the whole
        # ingestion, but the failure must be visible rather than silently
        # producing a graph with missing edges.
        _log.warning("inheritance edge extraction failed for %s (%s)", source.path, lang, exc_info=True)


    # --- Module-level code not covered by any function/class def ---
    lines = source.content.splitlines()
    uncovered = [i + 1 for i in range(len(lines)) if (i + 1) not in covered_lines]
    for start, end in _contiguous_ranges(uncovered):
        text = "\n".join(lines[start - 1:end])
        if text.strip():
            chunks.append(ParsedChunk(
                file_path=source.path, language=lang, start_line=start, end_line=end,
                chunk_type="module", class_name=None, function_name=None, text=text,
            ))

    return chunks, edges


def _contiguous_ranges(nums: list[int]) -> list[tuple[int, int]]:
    if not nums:
        return []
    ranges = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        ranges.append((start, prev))
        start = prev = n
    ranges.append((start, prev))
    return ranges

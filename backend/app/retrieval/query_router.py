"""
Query router: classifies a question into a retrieval strategy before running
it, rather than always running the same hybrid pipeline.

This is a lightweight, rule-based classifier (regex cues), not an LLM call,
which keeps routing fast, free and predictable. The upgrade path for fuzzier
phrasing is semantic routing (embedding the question and comparing it with
example questions per route), or feeding graph results into RRF as another
ranked list so no routing decision is needed.

Two decisions are made:
  1. the route, from the question's wording;
  2. the target symbol. Questions often name two symbols ("which functions in
     UserService call create_record?"), so each pattern says which side of
     its trigger words the target sits on, instead of always taking the first
     symbol. "Which functions call X" -> X is after "call"; "what does X call"
     -> X is before it; "where is X used" -> before "used".
"""
import re
from dataclasses import dataclass
from enum import Enum


class RetrievalRoute(str, Enum):
    GRAPH_CALLERS = "graph_callers"            # who calls / where is X used
    GRAPH_CALLEES = "graph_callees"            # what does X call
    GRAPH_PARENTS = "graph_parents"            # what does X extend / inherit from
    GRAPH_SUBCLASSES = "graph_subclasses"      # what extends X / subclasses of X
    GRAPH_IMPORTERS = "graph_importers"        # which files import X
    GRAPH_IMPORTS_OF = "graph_imports_of"      # what does X import
    GRAPH_MEMBERS = "graph_members"            # what methods does X have
    EXACT_IDENTIFIER = "exact_identifier"      # where is X implemented / defined
    SEMANTIC_HYBRID = "semantic_hybrid"        # default: vector + BM25 + identifier, reranked
    SUMMARY = "summary"                        # explain the architecture / overview


@dataclass
class RouteDecision:
    route: RetrievalRoute
    symbol: str | None = None    # target symbol for a graph query
    reason: str = ""


# (pattern, side) pairs. `side` says where the target symbol sits relative to
# the matched words: "after", "before", or "any" (first symbol).
_W = r"(?:\w+\s+){0,6}?"  # up to a few words in between ("which functions in UserService call")

_CALLEES = [  # checked before callers: "what does X call" also contains "call"
    (r"\bwhat\s+" + _W + r"(?:does|do)\b.+?\b(?:call|invoke|use)\b", "before"),
    (r"\bcallees?\s+of\b", "after"),
]
_CALLERS = [
    (r"^\s*(?:does|do|is)\b.+?\b(?:calls?|invokes?|uses?)\b", "after"),           # does A call B?
    (r"\b(?:(?:who|what)\s+|which\s+" + _W + r")(?:calls?|invokes?|uses?|references?)\b", "after"),
    (r"\b(?:callers?|usages?|uses)\s+of\b", "after"),
    (r"\breferences?\s+to\b", "after"),
    (r"\bwhere\s+(?:is|are)\b.+?\b(?:used|called|invoked|referenced)\b", "before"),
    (r"\b(?:is|are)\b.+?\bcalled\s+by\b", "before"),                              # what is X called by
]
_PARENTS = [
    (r"\bdoes\b.+?\b(?:extend|inherit)", "before"),
    (r"\b(?:parent|base|super)\s?class(?:es)?\s+of\b", "after"),
    (r"\b(?:parent|base|super)\s?class(?:es)?\b", "before"),                       # X's base class
    (r"\bwhat\s+is\b.+?\bderived\s+from\b", "before"),
]
_SUBCLASSES = [
    (r"\b(?:what|which|who)\b.*?\b(?:extends?|inherits?\s+from|implements?)\b", "after"),
    (r"\b(?:sub\s?class(?:es)?|child\s+class(?:es)?)\s+of\b", "after"),
    (r"\b(?:sub\s?class(?:es)?|child\s+class(?:es)?)\b", "any"),
    (r"\bderived\s+from\b", "after"),
]
_IMPORTS_OF = [  # checked before importers: "what does X import"
    (r"\bwhat\s+" + _W + r"(?:does|do)\b.+?\bimport\b", "before"),
    (r"\b(?:imports|dependencies)\s+(?:of|in)\b", "after"),
]
_IMPORTERS = [
    (r"\b(?:(?:who|what)\s+|which\s+" + _W + r")imports?\b", "after"),
    (r"\bimporters?\s+of\b", "after"),
    (r"\bwhere\s+(?:is|are)\b.+?\bimported\b", "before"),
]
_MEMBERS = [
    (r"\bwhat\s+(?:methods?|functions?|members?)\s+(?:does|do)\b.+?\bhave\b", "before"),
    (r"\b(?:members|methods)\s+(?:of|in)\b", "after"),
]
_EXACT = [
    r"\bwhere\s+(?:is|are)\b.*\b(?:implemented|defined|declared)\b", r"\bfind\b.*\bfunction\b", r"\blocate\b",
]
_SUMMARY = [
    r"\barchitecture\b", r"\boverview\b", r"\bexplain\s+(?:the|this)\s+(?:project|repo|repository|codebase)\b",
    r"\bwhat\s+does\s+this\s+(?:project|repo|repository|library)\s+do\b", r"\bsummari[sz]e\b",
    r"\bhow\s+is\s+(?:the|this)\s+(?:project|repo|repository|codebase)\s+(?:structured|organi[sz]ed)\b",
]

_GRAPH_RULES = [
    (RetrievalRoute.GRAPH_CALLEES, _CALLEES, "question asks what a symbol calls"),
    (RetrievalRoute.GRAPH_CALLERS, _CALLERS, "question asks who calls / uses a symbol"),
    (RetrievalRoute.GRAPH_PARENTS, _PARENTS, "question asks what a class inherits from"),
    (RetrievalRoute.GRAPH_SUBCLASSES, _SUBCLASSES, "question asks which classes inherit from a class"),
    (RetrievalRoute.GRAPH_IMPORTS_OF, _IMPORTS_OF, "question asks what a module imports"),
    (RetrievalRoute.GRAPH_IMPORTERS, _IMPORTERS, "question asks which files import a module"),
    (RetrievalRoute.GRAPH_MEMBERS, _MEMBERS, "question asks about class members"),
]


def _pick_symbol(question: str, symbols: list[str], match: re.Match, side: str) -> str | None:
    """Choose the target among the candidate symbols by where each sits
    relative to the trigger verb (the last word of the matched pattern):
    "after" -> the closest symbol after it, "before" -> the closest before
    it. Falls back to the first symbol."""
    if not symbols:
        return None
    verb_text = match.group(0).rstrip()
    verb_start = match.start() + (len(verb_text) - len(verb_text.split()[-1]))
    positioned = []
    for sym in symbols:
        m = re.search(r"(?<![\w.])" + re.escape(sym) + r"(?!\w)", question)
        if m:
            positioned.append((m.start(), sym))
    if side == "after":
        after = sorted(p for p in positioned if p[0] > verb_start)
        if after:
            return after[0][1]
    elif side == "before":
        before = sorted(p for p in positioned if p[0] < verb_start)
        if before:
            return before[-1][1]
    return symbols[0]


def route_query(question: str, candidate_symbols: list[str]) -> RouteDecision:
    q = question.strip()

    for route, rules, reason in _GRAPH_RULES:
        for pattern, side in rules:
            m = re.search(pattern, q, re.IGNORECASE)
            if m:
                symbol = _pick_symbol(q, candidate_symbols, m, side)
                if symbol:
                    return RouteDecision(route, symbol, reason)

    if any(re.search(p, q, re.IGNORECASE) for p in _SUMMARY):
        return RouteDecision(RetrievalRoute.SUMMARY, None, "question asks for a high-level overview")
    symbol = candidate_symbols[0] if candidate_symbols else None
    if symbol and any(re.search(p, q, re.IGNORECASE) for p in _EXACT):
        return RouteDecision(RetrievalRoute.EXACT_IDENTIFIER, symbol, "question names a specific symbol to locate")
    return RouteDecision(RetrievalRoute.SEMANTIC_HYBRID, symbol, "no specific pattern matched; default hybrid retrieval")

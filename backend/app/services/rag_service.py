"""
RAG orchestration: the one place that ties together query routing, the
chosen retrieval strategy (graph traversal or hybrid vector+BM25+rerank),
grounded generation, conversation persistence, and retrieval logging.

The /chat endpoint (app/api/chat.py) and the evaluation harness
(app/evaluation/evaluator.py) both call this module, so routing/retrieval
behavior is identical whether you're chatting or benchmarking it.
"""
import time
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.database.repository import (
    add_message, conversation_token, create_conversation, find_conversation,
    get_conversation_history, log_retrieval,
)
from app.generation.llm import generate_answer, looks_like_followup, rewrite_followup
from app.generation.prompt import build_context_items
from app.config import settings
from app.retrieval.graph_retrieval import (
    extract_candidate_symbols, find_callees, find_callers, find_importers,
    find_imports_of, find_members, find_parents, find_subclasses,
)
from app.retrieval.bm25_search import bm25_scores
from app.retrieval.embeddings import reranker_enabled
from app.retrieval.hybrid_search import hybrid_search, rerank_candidates
from app.retrieval.query_router import RetrievalRoute, route_query
from app.retrieval.summary import summary_search
from app.services.tracing import chat_trace, chunks_for_trace, observe


class ConversationNotFound(Exception):
    """The token doesn't exist, is malformed, belongs to another repository,
    or the conversation was deleted by retention cleanup."""


@dataclass
class ChatResult:
    answer: str
    citations: list[dict]
    route: str
    retrieved_chunks_debug: list[dict]
    conversation_id: str        # the conversation's random public token, never the internal id
    retrieval_log_id: int | None
    search_query: str = ""      # what retrieval actually searched for (rewritten follow-ups differ)
    uncited: bool = False       # context was given but the answer cited none of it


_GRAPH_ROUTE_FUNCS = {
    RetrievalRoute.GRAPH_CALLERS: find_callers,
    RetrievalRoute.GRAPH_CALLEES: find_callees,
    RetrievalRoute.GRAPH_PARENTS: find_parents,
    RetrievalRoute.GRAPH_SUBCLASSES: find_subclasses,
    RetrievalRoute.GRAPH_IMPORTERS: find_importers,
    RetrievalRoute.GRAPH_IMPORTS_OF: find_imports_of,
    RetrievalRoute.GRAPH_MEMBERS: find_members,
}


@dataclass
class RetrievalOutcome:
    chunks: list
    route: str
    timings: dict          # stage -> ms; stages that didn't run are absent
    note: str | None       # extra instruction for the prompt (e.g. results were capped)


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


def _retrieve(session: Session, repository_id: int, question: str) -> RetrievalOutcome:
    timings: dict[str, int] = {}
    decision = route_query(question, extract_candidate_symbols(question))

    if decision.route in _GRAPH_ROUTE_FUNCS and decision.symbol:
        t0 = time.monotonic()
        chunks = _GRAPH_ROUTE_FUNCS[decision.route](session, repository_id, decision.symbol)
        timings["graph"] = _ms(t0)
        if chunks:
            note = None
            total = len(chunks)
            if total > settings.graph_max_chunks:
                # A popular function can have dozens of callers. Sending all
                # of them bloats the prompt (cost, latency, free-tier limits)
                # and buries the useful ones, so keep the most relevant and
                # tell the model how many exist.
                t0 = time.monotonic()
                if reranker_enabled():
                    chunks = rerank_candidates(question, chunks)[: settings.graph_max_chunks]
                else:
                    scores = bm25_scores(session, repository_id, question, [c.chunk_id for c in chunks])
                    chunks = sorted(chunks, key=lambda c: -scores.get(c.chunk_id, 0.0))[: settings.graph_max_chunks]
                timings["rerank"] = _ms(t0)
                note = (f"The code graph found {total} matching code locations for `{decision.symbol}`; "
                        f"only the {len(chunks)} most relevant are shown below. Mention that "
                        f"{total - len(chunks)} more exist and were not shown.")
            return RetrievalOutcome(chunks, decision.route.value, timings, note)
        # Graph found nothing (symbol didn't resolve): fall back to hybrid search.
        chunks = hybrid_search(session, repository_id, question, timings)
        return RetrievalOutcome(chunks, "semantic_hybrid_fallback", timings, None)

    if decision.route == RetrievalRoute.SUMMARY:
        t0 = time.monotonic()
        chunks = summary_search(session, repository_id, question)
        timings["summary"] = _ms(t0)
        return RetrievalOutcome(chunks, decision.route.value, timings, None)

    # SEMANTIC_HYBRID / EXACT_IDENTIFIER: the identifier-name list inside
    # hybrid search is what serves exact-name lookups.
    chunks = hybrid_search(session, repository_id, question, timings)
    return RetrievalOutcome(chunks, decision.route.value, timings, None)


def answer_question(
    session: Session, repository_id: int, question: str,
    conversation_token_in: str | None = None,
) -> ChatResult:
    overall_start = time.monotonic()

    if conversation_token_in is None:
        conversation_id = create_conversation(session, repository_id)
    else:
        # Only the token holder can continue a conversation, and only for the
        # repository it belongs to; there's no way to address one by id.
        conversation_id = find_conversation(session, conversation_token_in, repository_id)
        if conversation_id is None:
            raise ConversationNotFound()
    history = get_conversation_history(session, conversation_id)

    with chat_trace(question=question, repository_id=repository_id,
                    conversation_id=conversation_id) as root:
        # Follow-ups ("what does it return?") can't be searched as-is: rewrite
        # them into a standalone question first. The answer step still sees
        # the user's own wording plus history.
        search_query = question
        rewrite_ms = None
        if history and looks_like_followup(question, bool(extract_candidate_symbols(question))):
            t0 = time.monotonic()
            search_query = rewrite_followup(question, history)
            rewrite_ms = _ms(t0)

        with observe("retrieval", as_type="retriever", input={"query": search_query}) as span:
            outcome = _retrieve(session, repository_id, search_query)
            span.update(output=chunks_for_trace(outcome.chunks),
                        metadata={"route": outcome.route, "timings_ms": outcome.timings,
                                  "note": outcome.note})
        latencies = dict(outcome.timings)
        if rewrite_ms is not None:
            latencies["rewrite"] = rewrite_ms
        items = build_context_items(outcome.chunks)

        gen_start = time.monotonic()
        result = generate_answer(question, items, history, note=outcome.note)
        latencies["generation"] = _ms(gen_start)
        latencies["total"] = _ms(overall_start)
        root.update(output={"answer": result["answer"], "citations": result["citations"],
                            "uncited": result["uncited"]},
                    metadata={"route": outcome.route, "search_query": search_query,
                              "latencies_ms": latencies})

    chunk_ids = [getattr(c, "chunk_id", None) for c in outcome.chunks if getattr(c, "chunk_id", None)]
    snapshot = [
        {"file_path": c.file_path, "start_line": c.start_line, "end_line": c.end_line,
         "symbol": getattr(c, "symbol", "") or ""}
        for c in outcome.chunks
    ]
    retrieval_log_id = log_retrieval(
        session, repository_id, question, outcome.route, chunk_ids, latencies,
        {"prompt": result["prompt_tokens"], "completion": result["completion_tokens"]},
        search_query=search_query, snapshot=snapshot,
    )

    add_message(session, conversation_id, "user", question)
    add_message(session, conversation_id, "assistant", result["answer"], result["citations"], retrieval_log_id)
    session.commit()

    return ChatResult(
        answer=result["answer"], citations=result["citations"], route=outcome.route,
        retrieved_chunks_debug=[
            {"file_path": c.file_path, "symbol": getattr(c, "symbol", "")}
            for c in outcome.chunks
        ],
        conversation_id=conversation_token(session, conversation_id), retrieval_log_id=retrieval_log_id,
        search_query=search_query, uncited=bool(items) and result["uncited"],
    )

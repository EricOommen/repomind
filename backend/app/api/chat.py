"""Chat endpoints: ask a question about an already-ingested repository, and
reload a conversation (e.g. after a page refresh)."""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, StringConstraints
from sqlalchemy import text

from app.config import settings
from app.database.repository import find_conversation, get_conversation_messages
from app.database.session import get_session
from app.generation.llm import LLMUnavailableError
from app.ingestion.github_loader import IngestionError, validate_github_url
from app.rate_limit import enforce_rate_limit
from app.retrieval.embeddings import EmbeddingModelMismatch, EmbeddingUnavailableError
from app.services.rag_service import ConversationNotFound, answer_question

router = APIRouter(tags=["chat"])

# Whitespace is stripped first, so "   " is rejected (422) before any search
# or LLM call runs.
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                            max_length=settings.max_question_length)]


class ChatRequest(BaseModel):
    repo_url: str
    question: Question
    # The random token returned by a previous answer. Omit to start a new
    # conversation. (Internal sequential ids are never accepted.)
    conversation_id: str | None = None


def _db():
    session = get_session()
    try:
        yield session
    finally:
        session.close()


def _repository(session, repo_url: str):
    try:
        owner, name = validate_github_url(repo_url)
    except IngestionError as e:
        raise HTTPException(status_code=400, detail=str(e))
    row = session.execute(text(
        "SELECT id, indexed_commit FROM repositories WHERE LOWER(owner) = LOWER(:o) AND LOWER(name) = LOWER(:n)"
    ), {"o": owner, "n": name}).fetchone()
    if row is None:
        raise HTTPException(
            status_code=404,
            detail="This repository hasn't been ingested yet. Call POST /repositories/ingest first.",
        )
    return row[0], row[1]


_CONVERSATION_GONE = "This conversation no longer exists (it may have expired). Start a new one."


@router.post("/chat")
def chat(req: ChatRequest, session=Depends(_db), _rl=Depends(enforce_rate_limit)):
    repository_id, indexed_commit = _repository(session, req.repo_url)

    try:
        result = answer_question(session, repository_id, req.question, req.conversation_id)
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail=_CONVERSATION_GONE)
    except (LLMUnavailableError, EmbeddingUnavailableError) as e:
        # 503 + Retry-After: a temporary condition, not a bug in the request.
        raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "60"})
    except EmbeddingModelMismatch as e:
        # 409: the repository needs re-indexing before semantic search works.
        raise HTTPException(status_code=409, detail=str(e))

    return {
        "answer": result.answer,
        "citations": result.citations,
        "route": result.route,
        "conversation_id": result.conversation_id,
        "retrieval_debug": result.retrieved_chunks_debug,
        # Lets the frontend build GitHub permalinks to exactly the code that
        # was indexed, so cited line numbers don't drift as the repo changes.
        "indexed_commit": indexed_commit or None,
        # What retrieval actually searched for: differs from the question when
        # a follow-up ("what does it return?") was rewritten to stand alone.
        "search_query": result.search_query,
        # True when code was provided but the answer cites none of it.
        "uncited": result.uncited,
    }


@router.get("/chat/conversations/{token}")
def get_conversation(token: str, repo_url: str = Query(...), session=Depends(_db)):
    """Messages of one conversation, for re-displaying it after a refresh.
    Requires the token *and* the repository it belongs to."""
    repository_id, indexed_commit = _repository(session, repo_url)
    conversation_id = find_conversation(session, token, repository_id)
    if conversation_id is None:
        raise HTTPException(status_code=404, detail=_CONVERSATION_GONE)
    return {
        "conversation_id": token,
        "indexed_commit": indexed_commit or None,
        "messages": get_conversation_messages(session, conversation_id),
    }

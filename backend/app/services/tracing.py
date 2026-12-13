"""
Langfuse tracing (current SDK, v5, built on OpenTelemetry). Optional.

One trace per question, with each step nested inside it:

    chat                          question -> answer       (root, grouped by conversation as a session)
    ├── rewrite-followup          only for follow-ups      (generation)
    ├── retrieval                 route, timings, and the retrieved code itself (retriever)
    └── answer                    full prompt incl. context, answer, token usage (generation)

Including the retrieved code and the full prompt matters: debugging a bad
answer starts with "did retrieval find the right code?" (see the retrieval
logs section of docs/architecture.md), and a trace that only records *how
many* excerpts the model saw can't answer that.

Tracing degrades gracefully: without LANGFUSE_PUBLIC_KEY/SECRET_KEY every
helper here is a no-op, and any tracing error is logged and swallowed, so
an observability outage can never break answering questions.

Privacy: with tracing on, questions, retrieved code and answers are sent
to Langfuse (a third party unless you self-host it).
"""
import logging
from contextlib import contextmanager

from app.config import settings

logger = logging.getLogger("repomind.tracing")

_client = None
_enabled = bool(settings.langfuse_public_key and settings.langfuse_secret_key)

# Cap what each observation carries, so one huge chunk can't bloat traces.
_MAX_TEXT = 4000


def configure(span_exporter=None) -> None:
    """Create the Langfuse client. Called at import; tests can call it again
    with an in-memory span exporter to inspect traces without a network."""
    global _client, _enabled
    if not _enabled and span_exporter is None:
        return
    try:
        from langfuse import Langfuse

        kwargs = {
            "public_key": settings.langfuse_public_key or "pk-test",
            "secret_key": settings.langfuse_secret_key or "sk-test",
        }
        if settings.langfuse_host:
            kwargs["host"] = settings.langfuse_host
        if span_exporter is not None:
            kwargs["span_exporter"] = span_exporter
        _client = Langfuse(**kwargs)
        _enabled = True
    except Exception as e:  # pragma: no cover - optional dependency
        logger.warning("Langfuse init failed, tracing disabled: %s", e)
        _client, _enabled = None, False


configure()


class _Observation:
    """Wraps a Langfuse observation so updates can never raise."""

    def __init__(self, inner=None):
        self._inner = inner

    def update(self, **kwargs) -> None:
        if self._inner is None:
            return
        try:
            self._inner.update(**kwargs)
        except Exception as e:
            logger.warning("Langfuse update failed: %s", e)


@contextmanager
def observe(name: str, as_type: str = "span", **kwargs):
    """Open a (nested) observation for the duration of the `with` block.
    No-op when tracing is off; never raises because of tracing itself, while
    exceptions from the traced code still propagate (and get recorded)."""
    if not _enabled or _client is None:
        yield _Observation()
        return
    try:
        cm = _client.start_as_current_observation(name=name, as_type=as_type, **kwargs)
        inner = cm.__enter__()
    except Exception as e:
        logger.warning("Langfuse observation %r failed to start: %s", name, e)
        yield _Observation()
        return
    try:
        yield _Observation(inner)
    except BaseException as exc:
        try:
            cm.__exit__(type(exc), exc, exc.__traceback__)
        except Exception as e:
            logger.warning("Langfuse observation %r failed to end: %s", name, e)
        raise
    else:
        try:
            cm.__exit__(None, None, None)
        except Exception as e:
            logger.warning("Langfuse observation %r failed to end: %s", name, e)


@contextmanager
def chat_trace(*, question: str, repository_id: int, conversation_id: int):
    """Root of one question's trace. Turns of one conversation share a
    Langfuse session, so a whole chat can be replayed in order."""
    session_cm = None
    if _enabled and _client is not None:
        try:
            from langfuse import propagate_attributes

            session_cm = propagate_attributes(
                session_id=f"conversation-{conversation_id}",
                metadata={"repository_id": str(repository_id)},
                trace_name="chat",
            )
            session_cm.__enter__()
        except Exception as e:
            logger.warning("Langfuse session propagation failed: %s", e)
            session_cm = None
    try:
        with observe("chat", as_type="chain", input={"question": question}) as root:
            yield root
    finally:
        if session_cm is not None:
            try:
                session_cm.__exit__(None, None, None)
            except Exception as e:
                logger.warning("Langfuse session propagation failed to end: %s", e)


def chunks_for_trace(chunks: list) -> list[dict]:
    """The retrieved code, as it should appear in a trace."""
    out = []
    for c in chunks:
        text = getattr(c, "content", None) or getattr(c, "text", "") or ""
        out.append({
            "file_path": c.file_path,
            "lines": f"{c.start_line}-{c.end_line}",
            "symbol": getattr(c, "symbol", "") or "",
            "code": text[:_MAX_TEXT],
        })
    return out


def flush() -> None:
    if _enabled and _client is not None:
        try:
            _client.flush()
        except Exception as e:
            logger.warning("Langfuse flush failed: %s", e)


def is_enabled() -> bool:
    return _enabled

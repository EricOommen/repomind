"""LLM call + citation parsing, with optional Langfuse tracing (see app/services/tracing.py).

Provider-agnostic: `_call_llm` hides the SDK differences between Gemini
(default) and Anthropic, so retrieval, prompting, citation parsing and
tracing are identical whichever model answers. Switch with LLM_PROVIDER.
"""
import logging
import re
import time

from tenacity import before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import settings
from app.generation.prompt import SYSTEM_PROMPT, ContextItem, build_user_message
from app.services.tracing import observe

DEFAULT_MODELS = {
    # Listed as stable and on the free tier when this was written; check
    # https://ai.google.dev/gemini-api/docs/models and override with LLM_MODEL
    # (e.g. a newer Flash model) if your key has access to it.
    "gemini": "gemini-3.1-flash-lite",
    "anthropic": "claude-sonnet-5",
}

_clients: dict = {}
_log = logging.getLogger(__name__)


class LLMConfigError(RuntimeError):
    pass


class LLMUnavailableError(RuntimeError):
    """The model couldn't produce an answer (rate limit, outage, missing key).
    The message is written for users; details go to the server log."""


def resolved_model() -> str:
    provider = settings.llm_provider.lower()
    if provider not in DEFAULT_MODELS:
        raise LLMConfigError(f"Unknown LLM_PROVIDER '{settings.llm_provider}' (use 'gemini' or 'anthropic')")
    return settings.llm_model or DEFAULT_MODELS[provider]


def _gemini_client():
    if "gemini" not in _clients:
        if not settings.gemini_api_key:
            raise LLMConfigError("GEMINI_API_KEY is not set")
        from google import genai
        _clients["gemini"] = genai.Client(api_key=settings.gemini_api_key)
    return _clients["gemini"]


def _anthropic_client():
    if "anthropic" not in _clients:
        if not settings.anthropic_api_key:
            raise LLMConfigError("ANTHROPIC_API_KEY is not set")
        from anthropic import Anthropic
        _clients["anthropic"] = Anthropic(api_key=settings.anthropic_api_key)
    return _clients["anthropic"]


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    """Retry rate limits (429, common on the free tier) and transient 5xx.

    Other 4xx errors (bad key, unknown model) fail immediately, since
    retrying can't fix them.
    """
    from google.genai import errors
    return isinstance(exc, errors.APIError) and (exc.code == 429 or exc.code >= 500)


@retry(
    retry=retry_if_exception(_is_retryable_gemini_error),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    stop=stop_after_attempt(5),
    before_sleep=before_sleep_log(_log, logging.WARNING),
    reraise=True,
)
def _call_gemini(messages: list[dict], system: str, temperature: float) -> tuple[str, int, int]:
    from google.genai import types

    # Gemini names the assistant role "model", and takes the system prompt
    # as config rather than as a message.
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in messages
    ]
    response = _gemini_client().models.generate_content(
        model=resolved_model(),
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            # Generous ceiling: on Gemini models that "think", thinking tokens
            # count against this limit, and a tight one can leave no room for
            # the visible answer.
            max_output_tokens=settings.llm_max_output_tokens,
            temperature=temperature,
        ),
    )
    # .text is None when the response was blocked or held no text part.
    text = response.text or ""
    usage = response.usage_metadata
    prompt_tokens = (usage.prompt_token_count or 0) if usage else 0
    completion_tokens = (usage.candidates_token_count or 0) if usage else 0
    return text, prompt_tokens, completion_tokens


def _call_anthropic(messages: list[dict], system: str, temperature: float) -> tuple[str, int, int]:
    response = _anthropic_client().messages.create(
        model=resolved_model(), max_tokens=settings.llm_max_output_tokens,
        system=system, messages=messages, temperature=temperature,
    )
    text = response.content[0].text if response.content else ""
    usage = response.usage
    return text, (usage.input_tokens if usage else 0), (usage.output_tokens if usage else 0)


def _call_llm(messages: list[dict], system: str = SYSTEM_PROMPT, temperature: float = 0.2) -> tuple[str, int, int]:
    provider = settings.llm_provider.lower()
    if provider == "gemini":
        return _call_gemini(messages, system, temperature)
    if provider == "anthropic":
        return _call_anthropic(messages, system, temperature)
    raise LLMConfigError(f"Unknown LLM_PROVIDER '{settings.llm_provider}' (use 'gemini' or 'anthropic')")


# A run of one or more adjacent bracket groups ([1], [2][3], [1, 2], [1-3]).
# The whole run is skipped when it directly follows a name, `)` or `]`, which
# is code indexing like `arr[1]` or `x[0][1]`, not a citation. (Checking each
# bracket separately would also skip the second half of `[2][3]`.)
_CITATION_RUN_RE = re.compile(r"(?<![\w\)\]])((?:\[\d+(?:\s*[-–,]\s*\d+)*\])+)")
_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")


def parse_citation_numbers(answer: str, max_index: int) -> list[int]:
    """All excerpt numbers cited in `answer`, expanded and de-duplicated.
    Numbers outside 1..max_index are dropped (the model cited an excerpt
    that doesn't exist)."""
    found: set[int] = set()
    groups = [g for run in _CITATION_RUN_RE.findall(answer) for g in _CITATION_GROUP_RE.findall(run)]
    for group in groups:
        for part in group.split(","):
            part = part.strip()
            bounds = re.split(r"\s*[-–]\s*", part)
            if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                lo, hi = int(bounds[0]), int(bounds[1])
                if lo <= hi and hi - lo <= max_index:
                    found.update(range(lo, hi + 1))
            elif part.isdigit():
                found.add(int(part))
    return sorted(n for n in found if 1 <= n <= max_index)


def generate_answer(
    question: str, items: list[ContextItem], history: list[dict] | None = None,
    note: str | None = None,
) -> dict:
    if not items:
        return {
            "answer": "I couldn't find any relevant code for that question in this repository. "
                      "Try rephrasing, or confirm the repo has been ingested.",
            "citations": [], "uncited": False, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0,
        }

    user_message = build_user_message(question, items, note)
    messages = list(history or [])
    messages.append({"role": "user", "content": user_message})

    start = time.monotonic()
    try:
        with observe("answer", as_type="generation", model=resolved_model(),
                     input=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
                     model_parameters={"temperature": 0.2}) as gen:
            answer_text, prompt_tokens, completion_tokens = _call_llm(messages)
            gen.update(output=answer_text,
                       usage_details={"input": prompt_tokens, "output": completion_tokens})
    except LLMConfigError as e:
        _log.error("LLM is not configured: %s", e)
        raise LLMUnavailableError("The AI model isn't configured on this server yet.") from e
    except Exception as e:
        # Rate limits (after the retries in _call_gemini), outages, network errors.
        _log.exception("LLM call failed")
        raise LLMUnavailableError(
            "The AI model is busy or unavailable right now (often a free-tier rate limit). "
            "Please try again in a minute."
        ) from e
    latency_ms = int((time.monotonic() - start) * 1000)

    if not answer_text.strip():
        answer_text = ("The model returned an empty response (it may have been blocked by the "
                       "provider's safety filters). Try rephrasing the question.")

    by_index = {it.index: it for it in items}
    citations = [
        {
            "index": n, "file_path": by_index[n].file_path,
            "start_line": by_index[n].start_line, "end_line": by_index[n].end_line,
            "symbol": by_index[n].symbol,
        }
        for n in parse_citation_numbers(answer_text, max_index=len(items))
    ]

    result = {
        "answer": answer_text, "citations": citations,
        # Context was provided but the answer cites none of it: every claim is
        # unverifiable, so the UI flags it rather than presenting it as grounded.
        "uncited": not citations,
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
    }
    return result


# --- Follow-up question rewriting -----------------------------------------

_REWRITE_SYSTEM = """You rewrite follow-up questions about a code repository so they can be \
searched on their own. Use the conversation to replace references like "it", "that function" or \
"the class above" with the actual names. Keep code identifiers exactly as written. If the \
question is already self-contained, return it unchanged. Output only the rewritten question, \
with no explanation."""

_FOLLOWUP_CUES = re.compile(
    r"\b(it|its|it's|that|this|these|those|they|them|their|above|previous|earlier|same|"
    r"former|latter|the (function|method|class|file|module|one))\b",
    re.IGNORECASE,
)


def looks_like_followup(question: str, has_symbols: bool) -> bool:
    """Cheap gate so the extra LLM call only happens when needed: the question
    refers back to something, or is too short to search on its own."""
    if _FOLLOWUP_CUES.search(question):
        return True
    return not has_symbols and len(question.split()) <= 4


def rewrite_followup(question: str, history: list[dict]) -> str:
    """Turn "what does it return?" into "what does Signer.derive_key return?"
    using recent turns. Falls back to the original question on any failure:
    a failed rewrite must never stop the user getting an answer."""
    recent = history[-4:]
    transcript = "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:600]}" for m in recent
    )
    prompt = f"Conversation so far:\n{transcript}\n\nLatest question: {question}\n\nRewritten question:"
    try:
        with observe("rewrite-followup", as_type="generation", model=resolved_model(),
                     input=prompt, model_parameters={"temperature": 0.0}) as gen:
            text, in_tok, out_tok = _call_llm([{"role": "user", "content": prompt}],
                                              system=_REWRITE_SYSTEM, temperature=0.0)
            gen.update(output=text, usage_details={"input": in_tok, "output": out_tok})
    except Exception:
        _log.warning("Follow-up rewrite failed; searching with the original question", exc_info=True)
        return question
    rewritten = (text or "").strip().strip('"').splitlines()[0].strip() if (text or "").strip() else ""
    # Guard against the model answering instead of rewriting.
    if not rewritten or len(rewritten) > max(300, 4 * len(question)):
        return question
    return rewritten

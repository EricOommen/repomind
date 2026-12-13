"""
Embeddings and reranking, with two interchangeable providers.

EMBEDDING_PROVIDER
  gemini (default)  Gemini's embedding API. No PyTorch on the server, so the
                    backend fits a 512 MB free instance (measured ~123 MB
                    without local models vs ~1 GB with them), and inputs up
                    to 8,192 tokens are embedded whole.
  local             all-MiniLM-L6-v2 via sentence-transformers, in-process.
                    No API calls or rate limits; good for offline evaluation.
                    Needs `pip install -r requirements-local.txt`.

RERANKER
  none (default)    Hybrid results keep their RRF order; capped graph results
                    are ordered by BM25 (see rag_service).
  local             Cross-encoder ms-marco-MiniLM-L-6-v2, in-process.

Vectors from different models live in different spaces and can't be
compared, so every repository records which model indexed it
(`active_embedding_model()`); searching a repo indexed with another model is
refused with a clear "re-index" error instead of returning nonsense.
"""
import logging
from functools import lru_cache

import numpy as np
from tenacity import before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import settings

_log = logging.getLogger(__name__)


class EmbeddingUnavailableError(RuntimeError):
    """The embedding API couldn't be used (rate limit, outage, missing key).
    The message is written for users."""


class EmbeddingModelMismatch(RuntimeError):
    """A repository was indexed with a different embedding model than the
    server now uses. The message is written for users."""


def _provider() -> str:
    provider = settings.embedding_provider.lower()
    if provider not in ("gemini", "local"):
        raise ValueError(f"Unknown EMBEDDING_PROVIDER '{settings.embedding_provider}' (use 'gemini' or 'local')")
    return provider


def active_embedding_model() -> str:
    """Identifies the vector space: provider, model and dimension. Stored per
    repository at indexing time and compared at search time."""
    if _provider() == "gemini":
        return f"gemini:{settings.gemini_embedding_model}@{settings.gemini_embedding_dim}"
    return f"local:{settings.local_embedding_model}@384"


def chunk_text_for_model(file_path: str, symbol: str | None, text: str) -> str:
    """Header (file path and symbol) + code: what the local models and the
    reranker read for a chunk. Without the header they'd only see raw code,
    and couldn't use the fact that a chunk lives in auth/middleware.py
    inside TokenValidator."""
    header = file_path + (f" · {symbol}" if symbol else "")
    return f"{header}\n{text}"


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


# --- Gemini -----------------------------------------------------------------

def _is_retryable(exc: BaseException) -> bool:
    from google.genai import errors
    return isinstance(exc, errors.APIError) and (exc.code == 429 or exc.code >= 500)


@retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    stop=stop_after_attempt(6),
    before_sleep=before_sleep_log(_log, logging.WARNING),
    reraise=True,
)
def _gemini_embed_batch(texts: list[str]) -> list[list[float]]:
    from google.genai import types
    from app.generation.llm import _gemini_client

    # One Content per text. Passing a plain list of strings makes the SDK put
    # them all into ONE content as separate parts, and gemini-embedding-2
    # then returns a single aggregated embedding for the whole batch
    # (verified by capturing the SDK's HTTP request).
    contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
    response = _gemini_client().models.embed_content(
        model=settings.gemini_embedding_model,
        contents=contents,
        config=types.EmbedContentConfig(output_dimensionality=settings.gemini_embedding_dim),
    )
    embeddings = response.embeddings or []
    if len(embeddings) != len(texts):
        raise RuntimeError(f"Embedding API returned {len(embeddings)} vectors for {len(texts)} texts")
    return [e.values for e in embeddings]


def _gemini_embed(texts: list[str]) -> np.ndarray:
    from app.generation.llm import LLMConfigError

    vectors: list[list[float]] = []
    try:
        for i in range(0, len(texts), settings.embedding_batch_size):
            vectors.extend(_gemini_embed_batch(texts[i:i + settings.embedding_batch_size]))
    except LLMConfigError as e:
        raise EmbeddingUnavailableError("The embedding API isn't configured on this server (GEMINI_API_KEY).") from e
    except Exception as e:
        _log.exception("Gemini embedding failed")
        raise EmbeddingUnavailableError(
            "The embedding API is busy or unavailable right now (often a free-tier rate limit). "
            "Please try again in a minute."
        ) from e
    # gemini-embedding-2 normalizes reduced dimensions itself; normalizing
    # again is cheap and keeps the guarantee if the model is changed.
    return _normalize(np.array(vectors, dtype=np.float32))


# --- Local (sentence-transformers) -------------------------------------------

@lru_cache(maxsize=1)
def get_embedder():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise RuntimeError("EMBEDDING_PROVIDER=local needs `pip install -r requirements-local.txt`") from e
    return SentenceTransformer(settings.local_embedding_model)


@lru_cache(maxsize=1)
def get_reranker():
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:
        raise RuntimeError("RERANKER=local needs `pip install -r requirements-local.txt`") from e
    return CrossEncoder(settings.local_reranker_model)


def _local_embed(texts: list[str]) -> np.ndarray:
    vectors = get_embedder().encode(
        texts, batch_size=32, show_progress_bar=False,
        normalize_embeddings=True, convert_to_numpy=True,
    )
    return vectors.astype(np.float32)


# --- Public API ---------------------------------------------------------------

def embed_documents(docs: list[tuple[str, str]]) -> np.ndarray:
    """Embed code chunks given as (title, text) pairs, where title is
    "path · symbol"."""
    if not docs:
        return np.zeros((0, 1), dtype=np.float32)
    if _provider() == "gemini":
        # gemini-embedding-2's documented document format
        return _gemini_embed([f"title: {title or 'none'} | text: {text}" for title, text in docs])
    return _local_embed([chunk_text_for_model(title, None, text) for title, text in docs])


def embed_query(query: str) -> np.ndarray:
    # Cached: the evaluator embeds each question once per configuration, and
    # a user retrying a question shouldn't cost another API call. Keyed on
    # the model too, so switching providers never reuses a stale vector.
    return _embed_query_cached(active_embedding_model(), query).copy()


@lru_cache(maxsize=512)
def _embed_query_cached(model_id: str, query: str) -> np.ndarray:
    if _provider() == "gemini":
        # gemini-embedding-2's documented query format for code retrieval
        return _gemini_embed([f"task: code retrieval | query: {query}"])[0]
    return _local_embed([query])[0]


def reranker_enabled() -> bool:
    reranker = settings.reranker.lower()
    if reranker not in ("none", "local"):
        raise ValueError(f"Unknown RERANKER '{settings.reranker}' (use 'none' or 'local')")
    return reranker == "local"


def rerank(query: str, candidates: list[str]) -> list[float]:
    """Cross-encoder relevance scores (local reranker only)."""
    if not candidates:
        return []
    scores = get_reranker().predict([(query, c) for c in candidates])
    return [float(s) for s in scores]

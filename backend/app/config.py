"""Central configuration, read from environment variables. Never hardcode secrets."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM provider ---
    # "gemini" (default, has a free tier) or "anthropic". Only the selected
    # provider's key is needed.
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    anthropic_api_key: str = ""
    # Empty = the provider's default (see DEFAULT_MODELS in app/generation/llm.py)
    llm_model: str = ""
    llm_max_output_tokens: int = 4096

    # --- GitHub API (optional — unauthenticated calls work but are rate-limited to 60/hr) ---
    github_token: str = ""

    # --- Database (Supabase Postgres + pgvector). Required in this version:
    # the job queue, conversation history and relationship graph all need it. ---
    database_url: str = ""

    # --- Embeddings / reranking models (run locally — no per-call API cost) ---
    # Embeddings: "gemini" (API; no PyTorch needed, fits free hosting) or
    # "local" (sentence-transformers; needs requirements-local.txt).
    # Changing provider/model/dimension requires re-indexing repositories.
    embedding_provider: str = "gemini"
    gemini_embedding_model: str = "gemini-embedding-2"
    gemini_embedding_dim: int = 768          # a size Google recommends (range 128-3072)
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 50           # texts per embedding API request
    # Reranker: "none" (RRF order; graph results ordered by BM25) or "local"
    # (cross-encoder; needs requirements-local.txt).
    reranker: str = "none"
    local_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Retrieval tuning ---
    bm25_top_k: int = 20          # also used for the identifier-name list
    bm25_cache_max_repos: int = 8  # in-memory BM25 indexes kept (least recently used evicted)
    identifier_similarity_threshold: float = 0.6  # pg_trgm word_similarity cutoff
    vector_top_k: int = 20
    rrf_k: int = 60               # RRF smoothing constant (standard default)
    hybrid_top_k: int = 15        # candidates passed into reranker
    final_top_k: int = 5          # chunks passed into the LLM prompt
    graph_max_chunks: int = 8     # cap on graph results (reranked when over the cap)
    summary_max_chunks: int = 8   # overview questions get broader coverage
    graph_hops: int = 1           # how many relationship hops to traverse for graph queries

    # --- Ingestion safety limits ---
    max_repo_size_mb: int = 150
    max_file_size_kb: int = 500
    max_files: int = 2000
    allowed_extensions: tuple[str, ...] = (
        ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rb",
        ".c", ".cpp", ".h", ".hpp", ".rs", ".md", ".json", ".yaml", ".yml",
    )
    clone_timeout_seconds: int = 60

    # --- API usage limits ---
    # Browser origins allowed to call the API (comma-separated). Set to your
    # Vercel URL in production; "*" allows any website (and lets any site
    # spend your Gemini quota through visitors' browsers).
    cors_allow_origins: str = "http://localhost:3000"
    max_requests_per_ip_per_hour: int = 30
    max_ingest_jobs_per_ip_per_hour: int = 5   # indexing is far more expensive than a question
    # Number of proxies in front of the app that append to X-Forwarded-For.
    # 0 = use the direct connection address (local runs). Set 1 on Render.
    trusted_proxy_hops: int = 0
    max_job_attempts: int = 3                   # orphaned jobs are retried at most this many times
    # Chat messages, retrieval logs and finished jobs older than this are
    # deleted. 0 keeps them forever.
    log_retention_days: int = 30
    max_question_length: int = 500

    # --- Ingestion worker loop ---
    worker_poll_interval_seconds: int = 3

    # --- Observability (optional — tracing degrades gracefully if unset) ---
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"


settings = Settings()

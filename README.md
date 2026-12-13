# RepoMind — AI Codebase Copilot (RAG + Code Graph)

RepoMind indexes a **public GitHub repository** and answers natural-language
questions about its codebase — with citations to the real file/line ranges
each answer came from. It implements the advanced architecture end-to-end:
structure-aware parsing, hybrid retrieval, a code relationship graph, query
routing, an async job queue, and a retrieval/generation evaluation harness.

Ask things like:
- "Explain the overall architecture."
- "Which functions call `create_user`?"
- "What does `UserService` inherit from?"
- "Where is request validation implemented?"

## Why this goes beyond a basic RAG demo

| Component | What it demonstrates |
|---|---|
| **Tree-sitter structure-aware parsing** | Real ASTs for Python/JS/TS/Java — functions, classes, methods with exact line ranges — not regex or fixed-size windows |
| **Code relationship graph** | CALLS / IMPORTS / CONTAINS / INHERITS_FROM edges extracted from the AST and stored in Postgres — answers questions no vector index can ("what calls this?") |
| **Hybrid retrieval with RRF** | Three rankings fused by Reciprocal Rank Fusion: pgvector cosine search (meaning), real BM25 with a code-aware tokenizer that splits `snake_case`, `camelCase` and `obj.method` (exact words, rare identifiers weighted up), and trigram matching on function/class names. RRF is rank-based, so it needs no normalization across their unrelated score scales |
| **Switchable embeddings and reranking** | Embeddings from the Gemini API by default (no PyTorch, so the server fits a 512 MB free instance), or a local model for offline work. Each repository records which model indexed it, and searching it with a different model is refused instead of returning nonsense. An optional cross-encoder reranker scores each query+chunk pair jointly |
| **Query routing** | A lightweight classifier sends graph-shaped questions ("who calls X", "what extends Y") straight to a graph traversal, and falls back to hybrid search whenever the graph query comes up empty |
| **Async, DB-backed job queue** | Ingestion runs as a background job (`SELECT ... FOR UPDATE SKIP LOCKED`), so a slow clone+parse+embed never blocks the API process — and survives a free-tier instance restart |
| **Full conversation + observability** | Multi-turn chat history persisted in Postgres; every retrieval logged with per-stage latency and token counts; optional Langfuse tracing (no-op when unconfigured) |
| **Real evaluation harness** | Recall@K, MRR and nDCG@K (all at the same K), per question type, plus citation and faithfulness checks with `--generate`, computed across 5 retrieval configurations so the hybrid/graph additions are shown to actually help, not just asserted to |

For the reasoning behind each design choice — why RRF over weighted-score
fusion, the real bugs the Tree-sitter/nDCG/job-queue code caught during
development, and schema details — see [`docs/architecture.md`](docs/architecture.md).

## Architecture

```mermaid
flowchart TD
    A[GitHub URL submitted] --> B[Ingestion job queued<br/>Postgres-backed]
    B --> C[Clone - shallow, depth 1]
    C --> D[Tree-sitter parse<br/>Python / JS / TS / Java]
    D --> E[Chunks: functions, classes, methods, modules]
    D --> F[Relationship edges<br/>CALLS / IMPORTS / CONTAINS / INHERITS_FROM]
    E --> G[Embeddings<br/>Gemini API, or local MiniLM]
    G --> H[(Postgres + pgvector<br/>chunks, vectors, edges)]
    F --> H

    Q[User question] --> R[Query router<br/>+ symbol extraction]
    R -->|graph-shaped| S[Graph traversal<br/>callers/callees/parents/subclasses/importers]
    R -->|default| T[Vector search] & U[BM25<br/>code-aware tokenizer] & N[Identifier-name match<br/>pg_trgm]
    T --> V[Reciprocal Rank Fusion]
    U --> V
    N --> V
    V --> W[Cross-encoder rerank<br/>optional]
    S -->|no rows found| T
    S --> X[Context chunks]
    W --> X
    X --> Y[Gemini API - grounded generation]
    Y --> Z[Answer + parsed citations<br/>file / line / symbol]
```

### Component layout

```
repomind/
├── database/
│   └── migrations/                 001: 9-table schema (repos, files, chunks,
│                                   relationships, jobs, conversations, messages,
│                                   logs, users); 002-006: run in order at startup
├── backend/
│   ├── app/
│   │   ├── main.py                 FastAPI app, lifespan (migrations + worker)
│   │   ├── config.py                All tunables from env vars
│   │   ├── rate_limit.py            Per-IP rate limiting
│   │   ├── database/                ORM models, session, raw-SQL repository layer
│   │   ├── ingestion/
│   │   │   ├── github_loader.py     Clone + file walk, safety limits
│   │   │   ├── treesitter_parser.py Tree-sitter queries per language
│   │   │   └── chunker.py           Unifies parser output into Chunks
│   │   ├── retrieval/
│   │   │   ├── embeddings.py        Gemini or local embeddings; optional cross-encoder
│   │   │   ├── vector_search.py     pgvector cosine search
│   │   │   ├── bm25_search.py       Real BM25 + code-aware tokenizer (cached per repo)
│   │   │   ├── keyword_search.py    Identifier-name match (pg_trgm word_similarity)
│   │   │   ├── hybrid_search.py     RRF fusion + rerank pipeline
│   │   │   ├── graph_retrieval.py    Graph traversal + symbol extraction
│   │   │   └── query_router.py      Routes a question to a retrieval strategy
│   │   ├── generation/               Prompt building + LLM call (Gemini / Anthropic) + citations
│   │   ├── services/
│   │   │   ├── rag_service.py        Orchestrates retrieve -> generate -> log
│   │   │   ├── ingestion_service.py  Full ingest pipeline (sync, runs in a thread)
│   │   │   ├── ingestion_worker.py   DB-backed job queue worker
│   │   │   └── tracing.py            Langfuse v5: one nested trace per question (no-op if unconfigured)
│   │   ├── evaluation/
│   │   │   ├── metrics.py            Recall@K, MRR@K, nDCG@K, citation checks, faithfulness
│   │   │   └── evaluator.py          5-config comparison harness + CLI
│   │   └── api/                      repositories.py, chat.py, evaluation.py
│   ├── requirements.txt              Server dependencies (no PyTorch)
│   ├── requirements-local.txt        + PyTorch and sentence-transformers, for local models
│   ├── Dockerfile                    Build context = repo root (see below); runs as non-root;
│   │                                 LOCAL_MODELS=1 build arg adds the local models
│   └── .env.example
├── evaluation/datasets/            itsdangerous.json (40 typed questions), example.json (self-eval)
├── docker-compose.yml                Local dev stack: Postgres + backend
└── frontend/                         Next.js 16 + TypeScript (App Router)
    ├── app/
    │   ├── page.tsx                  Repository dashboard (ingest + status)
    │   ├── chat/page.tsx             Chat interface with citations
    │   ├── explorer/page.tsx         Code explorer (files -> symbols)
    │   └── evaluation/page.tsx       5-config evaluation dashboard
    └── services/api.ts               Typed API client
```

## Local setup

**Prerequisites**: Docker, Node.js 18+, a [Gemini API key](https://aistudio.google.com/apikey) (free tier available).

```bash
cp backend/.env.example backend/.env
# edit backend/.env: set GEMINI_API_KEY at minimum

docker compose up --build
# backend + Postgres (with pgvector) now running on http://localhost:8000
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
# http://localhost:3000
```

Paste a small public repo URL into the dashboard (e.g.
`https://github.com/psf/requests`) and watch it index, then ask it questions
in the Chat tab.

### Running without Docker (backend only)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set GEMINI_API_KEY and a real DATABASE_URL (Postgres + pgvector)
uvicorn app.main:app --reload --port 8000
```

Migrations run automatically on startup (`run_migrations()` in
`app/database/session.py`), and the ingestion worker starts in the same
process — no separate worker dyno needed.

### Embeddings and reranking: hosted or local

| Setting | Default | Alternative |
|---|---|---|
| `EMBEDDING_PROVIDER` | `gemini`: `gemini-embedding-2` at 768 dimensions, through the same `GEMINI_API_KEY` | `local`: `all-MiniLM-L6-v2` in-process (384 dimensions) |
| `RERANKER` | `none`: results keep their RRF order; capped graph results are ordered by BM25 | `local`: cross-encoder `ms-marco-MiniLM-L-6-v2` |

The defaults are what make free hosting work. With local models the backend
needs about 1 GB of RAM (measured), and on a 0.1-CPU free instance embedding
a 2,000-chunk repository would take around 17 minutes. With the defaults it
needs about 120 MB, and embedding is a few API requests.

To use the local models, install them (`pip install -r requirements-local.txt`,
after CPU PyTorch as described in that file) or build the image with
`LOCAL_MODELS=1 docker compose up --build`, then set the variables in
`backend/.env`. That's useful for evaluation: no rate limits, and with
`RERANKER=local` the evaluation measures what reranking adds.

Changing the embedding provider means re-indexing. Vectors from different
models live in different spaces (here, even different sizes), so each
repository stores the model that indexed it. Asking a question about a repo
indexed with another model returns a 409 asking for a re-index, and the
evaluator refuses to run.

A detail worth knowing if you touch `embeddings.py`: the google-genai SDK,
given a plain list of strings, sends them as parts of *one* content, and the
API returns one combined embedding for the lot. Each chunk is therefore sent
as its own `Content`, and the code checks that the number of vectors returned
matches the number of texts.

### Choosing the LLM

Generation is provider-agnostic (`app/generation/llm.py`). The default is
Gemini (`LLM_PROVIDER=gemini`, model `gemini-3.1-flash-lite`). Set `LLM_MODEL`
in `backend/.env` to use a newer Gemini model your key can access, or set
`LLM_PROVIDER=anthropic` with `ANTHROPIC_API_KEY` to answer with Claude
instead. Retrieval, prompting, citation parsing and evaluation are identical
either way, so you can run the evaluation harness once per provider and
compare answer quality directly.

### Running the evaluation harness

```bash
cd backend
python -m app.evaluation.evaluator --dataset ../evaluation/datasets/itsdangerous.json
# --generate  also score answers (uses Gemini quota: 40 questions x 5 configs)
# For the reranking comparison to mean anything, run with RERANKER=local
# (see "Embeddings and reranking"); with RERANKER=none it equals hybrid_rrf.
# --publish   also save as evaluation/reports/published.json, the report the deployed site shows
```

Runs the question set through all 5 retrieval configurations
(`vector_only`, `bm25_only`, `hybrid_rrf`, `hybrid_rrf_rerank`, and
`hybrid_rerank_graph`, which is exactly the chat pipeline), scores each on
its top K results overall and per question type, prints a table, and writes
a timestamped JSON report to `evaluation/reports/` for the frontend's
Evaluation tab.

`itsdangerous.json` has 40 questions about pallets/itsdangerous (identifier,
conceptual, structural, overview), with expected files checked against the
source at a pinned commit; the dataset names its own repo, so it's indexed
automatically. `example.json` is a small self-evaluation set about RepoMind's
own code: push this project to GitHub and pass `--repo-url` with your fork.

## Deployment (free tier)

| Component | Where | Notes |
|---|---|---|
| Frontend | **Vercel** (Hobby) | Root directory `frontend`; Next.js is detected automatically. |
| Backend | **Render** (free Docker web service) | 512 MB RAM and 0.1 CPU. Spins down after 15 minutes without traffic; the next request waits about a minute while it starts. |
| Database | **Supabase** (free Postgres with pgvector) | 500 MB. Free projects are paused after a week without activity; restore them from the dashboard. |
| Models | **Gemini API** (free tier) | Answers and embeddings. Rate-limited; free-tier prompts may be used by Google to improve its products, which is fine for public repos. |

The backend runs in hosted-light mode here (`EMBEDDING_PROVIDER=gemini`,
`RERANKER=none`, image built without local models). The local models don't
fit in 512 MB.

### Checklist

**1. Build the image on your own machine first.** Render builds from your
repo, and a failing build is slower to debug there.

```bash
docker build -f backend/Dockerfile -t repomind-backend .     # from the repo root
docker run --rm -p 8000:8000 --env-file backend/.env repomind-backend
curl localhost:8000/health          # {"status":"ok"}
curl localhost:8000/health/ready    # also checks the database
```

**2. Supabase.** Create a project, then in **Connect** copy the **Session
pooler** connection string (port 5432, host `aws-0-<region>.pooler.supabase.com`,
user `postgres.<project-ref>`). Don't use the "Direct connection": on the free
plan it's IPv6-only, and Render can't reach it. The transaction pooler (port
6543) also works; the backend turns off prepared statements for it
automatically. Nothing to run by hand: the backend creates the `vector` and
`pg_trgm` extensions and every table at startup.

**3. Push this project to your own GitHub repository.** Check that
`backend/.env` isn't in it (`.gitignore` excludes it).

**4. Render: New → Web Service → your repo.**

| Setting | Value |
|---|---|
| Runtime | Docker |
| Dockerfile Path | `backend/Dockerfile` |
| Docker Build Context Directory | `.` (the repo root: the image needs `database/migrations/`, which is outside `backend/`) |
| Health Check Path | `/health` |
| Instance type | Free |

Use `/health`, not `/health/ready`, for the health check. `/health/ready`
also checks the database, so when the free database is paused Render would
restart a healthy server over and over.

**5. Render environment variables.**

| Variable | Value | Required |
|---|---|---|
| `DATABASE_URL` | The Supabase session-pooler string from step 2 | Yes |
| `GEMINI_API_KEY` | From [AI Studio](https://aistudio.google.com/apikey) | Yes |
| `CORS_ALLOW_ORIGINS` | Your Vercel URL, e.g. `https://repomind-you.vercel.app` (no trailing slash; comma-separate several) | Yes |
| `TRUSTED_PROXY_HOPS` | `1` (Render's proxy; without it every visitor shares one rate-limit bucket) | Yes |
| `EMBEDDING_PROVIDER` | `gemini` (the default) | No |
| `RERANKER` | `none` (the default) | No |
| `LLM_MODEL` | A newer Gemini model your key can use | No |
| `GITHUB_TOKEN` | A fine-grained token with no permissions: raises GitHub's metadata limit from 60 to 5,000 requests an hour | No |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | Tracing | No |
| `LOG_RETENTION_DAYS`, `MAX_REQUESTS_PER_IP_PER_HOUR`, `MAX_INGEST_JOBS_PER_IP_PER_HOUR` | Override the defaults (30, 30, 5) | No |

Keys go only in Render's environment settings, never in the repository.

**6. Vercel: New Project → your repo.** Root directory `frontend`; set
`NEXT_PUBLIC_API_BASE` to the Render URL (e.g. `https://repomind-api.onrender.com`).
It's read at build time, so redeploy after changing it. If Vercel gives the
site a different URL from the one you put in `CORS_ALLOW_ORIGINS`, update the
Render variable to match.

**7. Index the demo repository and check it end to end.** Open the site,
index `https://github.com/pallets/itsdangerous`, and ask a question in Chat.
If the browser console shows a CORS error, `CORS_ALLOW_ORIGINS` doesn't
exactly match the site's origin.

**8. Publish the evaluation results.** Run the evaluator on your machine
with `--publish` (ideally with `RERANKER=local`), commit
`evaluation/reports/published.json`, and push. It's the only report committed
and copied into the image.

### What visitors will notice

- **Cold starts.** After 15 minutes without traffic, the first request takes
  about a minute; the frontend says so while it waits. Render's documentation
  discourages pinging a free service to keep it awake, so this project doesn't.
  For an interview demo, open the site a minute beforehand.
- **Paused database.** If nobody has used the site for a week, Supabase pauses
  the project, and the API returns errors until you restore it from the
  Supabase dashboard.
- **Rate limits.** Gemini's free tier limits requests per minute and per day.
  When it's exceeded, chat answers 503 with a retry hint, and indexing fails
  with a message saying so. A repository's chunks are embedded about 50 per
  request, so most repositories take only a few requests.

## Security notes

- Only **public** repositories are supported — cloning uses no credentials, so private repos simply fail.
- Cloned code is **read only**, never executed.
- Ingestion enforces a repo size cap, per-file size cap, max file count, and an extension allowlist (`app/config.py`).
- Per-IP rate limits protect the LLM API key (chat) and the server's CPU (indexing has its own, stricter limit). Behind a proxy the limiter uses the proxy-appended address, which clients can't spoof (`app/rate_limit.py`).
- Repeated submissions of the same repo return the existing job; unchanged commits aren't re-indexed. Job IDs are random UUIDs, and unexpected errors reach users as a generic message.
- Indexed code is untrusted: the prompt treats excerpts as data, not instructions, and code fences can't be broken out of. This reduces prompt injection from repository content; it can't rule it out.
- **Conversations are private.** Each one is addressed only by a random token returned to its owner's browser, and only for the repository it belongs to; there's no way to open one by a guessable id. (Before this fix, sequential ids let anyone read anyone's chat.)
- Only the browser origins in `CORS_ALLOW_ORIGINS` may call the API, so other websites can't spend your Gemini quota through visitors' browsers.
- Errors reach users as clear JSON messages (503 when the model is busy, with Retry-After); internal details stay in the server log.
- Chats and retrieval logs are deleted after `LOG_RETENTION_DAYS` (30 by default), and the chat page says so. With Langfuse on, questions, retrieved code and answers are also sent to Langfuse.
- `GEMINI_API_KEY` and `DATABASE_URL` belong only in environment variables, never in git history. `.dockerignore` keeps `backend/.env` out of the Docker image.

## Known simplifications (documented honestly, not hidden)

- **BM25 index lives in memory**, built per repository from Postgres and cached (`app/retrieval/bm25_search.py`). It's rebuilt after a re-index or a restart, which is quick at one repo of a few thousand chunks but wouldn't suit millions of documents; there, a search engine or a BM25 Postgres extension fits better. Supabase doesn't currently offer a BM25 extension, which is why it isn't inside the database.
- **No stemming in BM25**: "registered" doesn't match `register`. Vector search covers that kind of match.
- **Faithfulness metric** (`app/evaluation/metrics.py`) is a lexical proxy: the share of the answer's words that appear in the retrieved code. A cheap, dependency-free stand-in, not a semantic/LLM-judge metric like RAGAS.
- **Single-instance job queue.** Jobs left `running` by a crash are re-queued at startup, which assumes one backend instance; several instances would need a heartbeat timestamp and a timeout. Rate limits are in memory for the same reason.
- **Embedding quota.** With Gemini embeddings, a very large repository could exhaust the free tier partway through indexing; the job fails with a clear message and nothing half-indexed is stored. Local embeddings have no such limit.
- **Query routing is regex-based**, not a trained classifier. Every graph route falls back to hybrid search when it returns no rows, but that only catches *empty* results: a graph query that returns the wrong rows isn't caught, which is why routing direction bugs matter and are tested phrase by phrase.

## What this demonstrates for the resume

> **RepoMind — AI Codebase Copilot (RAG + Knowledge Graph)**
> - Built a full-stack RAG application that indexes public GitHub repositories using Tree-sitter AST parsing and answers natural-language questions with file/line-level citations.
> - Implemented hybrid retrieval (BM25 with a code-aware tokenizer + pgvector cosine search + identifier matching, fused via Reciprocal Rank Fusion) with optional cross-encoder reranking and a code-relationship graph (CALLS/IMPORTS/INHERITS_FROM) for structural queries standard RAG can't answer.
> - Designed a query router that directs graph-shaped questions to graph traversal with a safe fallback to semantic search, and a Postgres-backed async job queue for non-blocking repository ingestion.
> - Built a 5-configuration retrieval ablation (Recall@K, MRR, nDCG@K per question type) on a 40-question labeled set, with ground truth independent of the system, to measure each component's contribution, and fixed metric bugs (nDCG normalization, unequal K) that would have overstated results.
> - Shipped a Next.js/TypeScript frontend (dashboard, chat, code explorer, evaluation dashboard) and deployed the full stack (Render + Supabase + Vercel) on free tiers, cutting backend memory from ~1 GB to ~120 MB by making embeddings and reranking switchable between an API and local models.

## Possible next steps

- Semantic routing (or graph results as another RRF list) instead of regex routing
- Heartbeat-based job recovery for multiple backend instances
- Private-repo support via GitHub OAuth (adds an auth/security surface worth discussing)
- Swap the lexical faithfulness proxy for an LLM-as-judge metric

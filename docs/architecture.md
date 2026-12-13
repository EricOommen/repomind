# Architecture notes

This is the deeper technical reference the top-level README points at. It's
meant to double as interview prep: the reasoning behind each component, and
the real bugs this build caught along the way (useful material for "tell me
about a bug you found" questions).

## Retrieval pipeline

A question first goes through the **query router**
(`app/retrieval/query_router.py`), which extracts candidate identifiers
(`extract_candidate_symbols`) and classifies the question into one of:

- `GRAPH_CALLERS` / `GRAPH_CALLEES` / `GRAPH_PARENTS` / `GRAPH_SUBCLASSES` / `GRAPH_IMPORTERS` / `GRAPH_IMPORTS_OF` / `GRAPH_MEMBERS` — questions shaped like "who calls X" or "where is X used", "what does X extend" (parents) vs "what extends X" (subclasses), "who imports X" vs "what does X import", answered by a graph traversal query (`app/retrieval/graph_retrieval.py`) against the `chunk_relationships` table.
- `SUMMARY` — "explain the architecture" style questions, routed to hybrid search over the whole repo rather than a narrow symbol lookup.
- `EXACT_IDENTIFIER` / `SEMANTIC_HYBRID` — the default path: hybrid search.

**Routing is deliberately permissive, not precise.** Symbol extraction uses a
stack of regexes (backtick-quoted names, `snake_case` identifiers, dotted
paths, `PascalCase` names, a stopword-filtered fallback for bare words like
"handler"), and a wrong guess is safe: `rag_service._retrieve` always falls
back to hybrid search if the graph query returns zero rows. This is the same
tradeoff a production system makes constantly — a cheap heuristic in front
of an expensive fallback beats a slow, "precise" classifier that still needs
a fallback path anyway.

### Hybrid search: three rankings, fused with RRF

`app/retrieval/hybrid_search.py` fuses three ranked lists with
**Reciprocal Rank Fusion**:

1. **Vector search**: pgvector cosine similarity (matches meaning)
2. **BM25** (`bm25_search.py`): matches words, weighting rare ones up
3. **Identifier names** (`keyword_search.py`): pg_trgm `word_similarity`
   between function/class names and the question

```
RRF(d) = Σ 1 / (k + rank_r(d))   for each ranking r that contains d, k = 60
```

RRF was chosen over normalizing and summing raw scores because cosine
similarity, BM25 and trigram similarity live on completely different,
non-comparable scales. Score normalization (min-max or z-score) is sensitive
to outliers and the shape of the score distribution in a given query; RRF
only cares about rank position, so it composes cleanly across arbitrarily
different scoring methods with one tunable constant.

### Why real BM25 instead of Postgres full-text search

The first version used Postgres full-text search (`tsvector` + `ts_rank`).
Testing it on real queries showed three problems:

- **Natural questions matched nothing.** `plainto_tsquery` requires *every*
  question word to appear. "Where is create_record implemented?" matched 0
  chunks, because the code never says "implemented"; the identifier alone
  matched 2. In practice, "hybrid" search had been running as mostly
  vector search.
- **No notion of rare words.** `ts_rank` scores each chunk on its own, so it
  can't tell that `self` is in every chunk and `session` in one. In a
  side-by-side test (identical tokenization, only the scoring differing), a
  chunk repeating `self` outranked the actual session code under `ts_rank`;
  BM25 ranked the session code first, about 6x higher.
- **Code-hostile tokenizing.** `createUser` stayed one token and
  `self.validate(name)` became the single token `self.validate`, so "create
  user" and "validate" missed them.

BM25 now runs in Python (`rank-bm25`) over an in-memory index per repository,
built from the chunks in Postgres and cached until the repo is re-indexed.
The tokenizer is code-aware: `create_user`, `createUser` and `CreateUser`
all become `create`, `user`, plus a joined `createuser` token that gives an
extra, rare match when the question names the identifier itself.

Why not inside Postgres? BM25 extensions exist (ParadeDB's `pg_search`,
`pg_textsearch`), but Supabase doesn't offer them, and the in-memory index is
fast at one repo of a few thousand chunks.

**A second BM25 bug.** rank-bm25's default IDF, `log((N - n + 0.5) / (n + 0.5))`,
is exactly zero for a word in half the chunks and negative above that. On a
2-chunk repo every word scored 0, so BM25 found nothing. RepoMind uses the
Lucene/Elasticsearch form, `log(1 + (N - n + 0.5) / (n + 0.5))`, which keeps
the rare-words-first ordering but is always positive.

With `RERANKER=local`, the fused top-K then goes through a cross-encoder
reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`), which sees the full
query+chunk pair jointly — a more expensive but more accurate second pass
than two independently-computed embeddings. The hosted default is
`RERANKER=none`, which keeps the RRF order: the cross-encoder needs PyTorch,
and PyTorch doesn't fit a 512 MB free instance (see below).

## Embeddings: API by default, local optional

Measured on this project: with PyTorch and both local models loaded the
backend peaks around 1 GB; without them, ~120 MB through a full re-index and
chat. Render's free instance has 512 MB and 0.1 CPU, where local embedding
of a 2,000-chunk repo would also take ~17 minutes. So the hosted default is
`EMBEDDING_PROVIDER=gemini` (`gemini-embedding-2`, 768 dimensions), and the
local models are an install-time option (`requirements-local.txt`, Docker
build arg `LOCAL_MODELS=1`) for offline evaluation.

- **Prompt formats.** `gemini-embedding-2` has no task-type parameter;
  instead documents are sent as `title: <path · symbol> | text: <code>` and
  questions as `task: code retrieval | query: <question>`, the formats
  Google documents for it.
- **One Content per text.** The SDK turns a list of plain strings into one
  content with several parts, and the API returns one embedding for all of
  them. Found by capturing the SDK's HTTP request before writing the code;
  each text is now its own `Content`, and a count check guards it.
- **Vector spaces don't mix.** The column is `vector` with no fixed size
  (migration 006), and each repository stores the model that indexed it, as
  `provider:model@dimension`. Searching with a different model raises
  `EmbeddingModelMismatch` before any API call: chat returns 409 and asks for
  a re-index, the evaluator refuses to run, and the "skip unchanged commit"
  check re-indexes anyway.
- **Failure handling.** 429 and 5xx responses are retried with backoff; if
  the quota is still exhausted, chat answers 503 and an indexing job fails
  with a readable message. Embedding happens before anything is written, so
  a failed job leaves the previous index intact.
- **Without a reranker**, capped graph results (below) are ordered by their
  BM25 score for the question instead.

## Code relationship graph

Tree-sitter parses each file into an AST (`app/ingestion/treesitter_parser.py`),
from which `CodeEdge`s are extracted: `CALLS`, `IMPORTS`, `CONTAINS`,
`INHERITS_FROM`. These are resolved against a per-repository symbol index
(`build_symbol_index` in `app/database/repository.py`) and stored in
`chunk_relationships`, giving a queryable graph of "what calls what" that no
vector or keyword index can answer directly.

### Bugs this surfaced during development (and why they happened)

- **Byte-span name collisions.** The original Tree-sitter queries captured
  function and class names into one shared, positionally-indexed group
  across alternation branches. Because a class's name span can numerically
  overlap with a nested method's name span, the wrong node sometimes won.
  Fixed by keeping function-name and class-name candidates in separate
  lists and picking the smallest `start_byte` within the *correct* list —
  a definition's own name node always precedes anything nested inside it.
- **Attribute calls were invisible to CALLS edges.** The first version of
  the query only matched bare `foo()` calls, missing `self.foo()` /
  `obj.foo()`. Fixed by adding attribute/member-expression call patterns
  per language.
- **IMPORTS edges were silently dropped.** `insert_edges` only resolved a
  `source_symbol` against function/class names — but an IMPORTS edge's
  source is a *file path*, which wasn't in the symbol index at all. Fixed
  by extending the symbol index to also map file paths to a representative
  chunk.

- **Inheritance questions went the wrong way.** "What does X extend?" (wants
  the parent) and "what extends X?" (wants the children) shared one route
  that always returned children. Split into `GRAPH_PARENTS` /
  `GRAPH_SUBCLASSES`; `find_parents` also returns the class's own
  definition, whose first line names external parents (e.g. pydantic's
  `BaseModel`) that have no chunk.
- **Generic and dotted base classes were invisible.** Only `class A(B)` was
  matched, so `class TimedSerializer(Serializer[str])`, `class C(mod.Base)`,
  Java `extends Base<T>` and every TypeScript `extends`/`implements` produced
  no edge. Indexing pallets/itsdangerous went from 19 to 28 inheritance
  edges after the fix, and both inheritance questions that had returned
  nothing now answer correctly.
- **Decorators were split from their functions.** `@app.post("/login")`
  landed in a module chunk while `def login` started its own, so "which
  function handles /login?" lost its answer. Chunks now include Python
  decorators, TS/JS decorators (which sit *beside* the method, not inside
  it), `export` and `const`.

Each of these was only caught because the pipeline was tested against real
parsed code (snippets, and a real cloned repository) with manually verified
expected output, not assumed correct from the query syntax alone.

## Routing, graph results and overview questions

**Which symbol is the target?** Questions often name two symbols ("which
functions in UserService call create_record?"). Each router pattern records
which side of its trigger verb the target sits on: callers -> after "call",
callees -> before it, "where is X used" -> before "used". Relationship words
("import", "used", "invokes"...) are never extracted as symbols, so "which
files import hashlib" targets `hashlib`, not `import`. This fixed questions
that silently fell back to plain search, including every import question
about a plainly written module name.

**Graph results are reranked and capped.** A popular function can have
dozens of callers (21 for `want_bytes` in itsdangerous). Sending all of them
bloats the prompt and buries the useful ones, so results over
`graph_max_chunks` are reranked (or, with no reranker, ordered by BM25) and cut, and the prompt tells the model how
many more exist.

**Overview questions use the graph for breadth.** "Explain the architecture"
gets the README plus the most depended-on files (how many *other* files
call into or inherit from each), one chunk each, skipping tests, docs and
examples, instead of the five chunks that happen to mention "architecture".

## Generation and chat

- **Follow-ups are rewritten before searching.** "What does it return?" is
  rewritten with recent history into "What does want_bytes return?" (one
  extra LLM call, only when the question looks like a follow-up). The answer
  step still sees the user's own words.
- **History is the most recent turns, in order.** It used to load the
  *oldest* 20 messages, and question/answer pairs shared a timestamp, so
  their order was arbitrary; it now orders by message id.
- **Untrusted repository text.** The system prompt says excerpts are data,
  never instructions, and each excerpt's code fence is longer than any
  backtick run inside it, so a README can't break out of its fence.
- **Citations** accept `[1]`, `[1][2]`, `[1, 2]` and `[1-3]`, ignore code
  indexing like `arr[1]`, and an answer that cites nothing is flagged in the
  UI as unverifiable.

## Observability

Each question is one Langfuse trace (SDK v5, OpenTelemetry-based) with the
rewrite, retrieval (including the retrieved code) and answer generation
(full prompt, model, token usage) nested inside it, and a conversation's
turns grouped as a session. Retrieval logs in Postgres store per-stage
timings (empty when a stage didn't run), the rewritten search query, and a
snapshot of what was retrieved (file, lines, symbol, indexed commit), since
chunk ids change on re-index. Chats, logs and finished jobs are deleted after
`log_retention_days` (30 by default).

**Rate limiting behind a proxy.** On Render, every request arrives from the
platform's proxy, so `request.client.host` would put all visitors in one
rate-limit bucket. `TRUSTED_PROXY_HOPS=1` makes the limiter use the address
the proxy appended to `X-Forwarded-For` (the rightmost entry); entries
further left are client-written and spoofable, which is why trusting the
whole header would let anyone bypass the limit.

## API layer (FastAPI)

Endpoints are plain `def`, so FastAPI runs them in a thread pool: blocking
database, model and Gemini calls can't freeze the event loop. Pydantic
models validate requests before any of our code runs (blank questions are
rejected with 422), dependencies provide a per-request DB session and rate
limiting, and a lifespan hook runs migrations and starts the job worker.

- **Private conversations.** Conversations were addressed by sequential ids
  with no ownership check, so anyone could count through them and read other
  people's chats (including pasted secrets). Now the API only accepts a
  random token, scoped to the conversation's repository
  (`find_conversation`), and returns 404 for anything else.
- **Errors are always JSON.** Model failures (rate limits after retries,
  outages, a missing key) become a 503 with a user-facing message and
  `Retry-After`. Unexpected errors are caught by a middleware registered
  *inside* the CORS middleware: a Starlette exception handler for
  `Exception` runs outside CORS, so the browser would only report a CORS
  failure instead of showing the message.
- **Liveness vs readiness.** `/health` only says the process is up and is
  what the platform should probe; `/health/ready` also checks the database.
  Probing readiness for restarts would restart a healthy server in a loop
  whenever the free-tier database is paused.
- **CORS** comes from `CORS_ALLOW_ORIGINS` (localhost by default), not `*`.

## Frontend (Next.js)

Four client-rendered screens over one typed API client (`services/api.ts`),
served as static files. Answers render as Markdown with react-markdown,
which ignores raw HTML and strips `javascript:` links, so model output or
repository text can't inject markup. The chat sends one question at a time
(a ref guards against double Enter, since state updates aren't visible
until the next render), keeps the conversation token per repository in
localStorage so a refresh restores the chat, and explains slow first
requests from a sleeping free-tier backend. Job polling reports lost
connections, retries, and gives up after a timeout instead of failing
silently. Layouts were checked in a real browser at 320px, 390px and
desktop widths.

## Async ingestion: why a DB-backed job queue, not a background task

A naive `BackgroundTasks` call (or worse, awaiting ingestion inline in the
request handler) has two problems on a free-tier single-instance deploy:
it blocks the event loop for the whole clone+parse+embed duration if it's
not offloaded (`ingest_repository` is synchronous and CPU/IO-heavy, so it's
wrapped in `asyncio.to_thread`), and any in-memory job state is lost the
moment Render recycles the instance (common on free tiers after idle).

Jobs are rows in `ingestion_jobs`, claimed with
`SELECT ... FOR UPDATE SKIP LOCKED` (`claim_next_pending_job`), so the
worker loop surviving a restart just means picking up `pending` rows again
— no separate queue service needed.

**Orphaned jobs.** If the process dies mid-job, that job would sit in
`running` forever. At startup the worker puts every `running` job back to
`pending` (`requeue_orphaned_jobs`); each pickup counts as an attempt, and a
job interrupted `max_job_attempts` times fails instead of looping (e.g. a
repo that makes the process run out of memory). This assumes one backend
instance; with several, you'd need a heartbeat timestamp and a timeout.

**Abuse and duplicates.** Indexing is the most expensive operation, so
`POST /repositories/ingest` has its own, stricter per-IP rate limit, returns
the existing job when the same repository (case-insensitive, with or without
`.git`) is already queued, and skips re-indexing when the repo's latest
commit (`git ls-remote`) is already indexed, unless `force` is set.
Job IDs are random UUIDs, so status can't be enumerated, and unexpected
errors reach users as a generic message while details stay in the logs.

## Evaluation harness

`app/evaluation/evaluator.py` runs a hand-labeled question set through 5
retrieval configurations, each adding one component (an ablation):
`vector_only`, `bm25_only`, `hybrid_rrf`, `hybrid_rrf_rerank`, and
`hybrid_rerank_graph`, which runs exactly the chat pipeline
(`rag_service._retrieve`: routing, graph, summary coverage, hybrid). Every
configuration is scored on its top K results, overall and per question type.

`evaluation/datasets/itsdangerous.json` holds 40 typed questions
(identifier, conceptual, structural, overview) about pallets/itsdangerous at
a pinned commit. Expected files were checked by reading the source, and the
structural answers come from grep over the source rather than from
RepoMind's own graph, so the graph is graded against independent ground
truth.

Metrics: Recall@K, MRR@K, nDCG@K, and with `--generate`: how often answers
cite anything, how often they cite an expected file, and a lexical
faithfulness proxy.

### Bugs in the evaluation itself (worth telling as one story)

Measuring the measurement turned out to matter as much as measuring the
system:

- **nDCG took three tries.** The first version normalized by the number of
  distinct expected *files*, so several relevant chunks from one file pushed
  nDCG above 1.0 (values like 1.36). The first fix normalized by the relevant
  chunks that were *retrieved*: always ≤ 1, but it stopped penalizing misses,
  so finding 1 of 3 relevant chunks scored a perfect 1.0. (An earlier version
  of this document called that the textbook formula; it isn't.) The correct
  version normalizes by everything relevant that exists in the repo (all
  chunks of the expected files), capped at K: 1 of 3 found at rank 1 now
  scores 0.47.
- **Configurations weren't compared at the same K.** Only nDCG was cut at K;
  recall and MRR used the whole list, and graph lookups could return 21
  chunks where the other configurations returned 5, flattering the full
  system. Every metric now uses the top K for every configuration.
- **Citation precision was always 1.0.** It checked that cited excerpts were
  among the provided ones, but citations are built by mapping `[N]` onto the
  provided excerpts, so that's true by construction. It was replaced with
  "answers with a citation" and "cites an expected file".
- **The bundled question set could only score 0.** Its expected paths
  lacked the `backend/` prefix, so nothing ever matched. Reports now list
  any question whose expected files aren't in the index.

### Faithfulness is a proxy, not a judge

`faithfulness()` in `app/evaluation/metrics.py` is the share of the answer's
content words that appear as whole words in the retrieved code: cheap and
dependency-free, good enough to flag an answer whose vocabulary didn't come
from the code, but **not** a semantic check like an LLM-as-judge metric
(e.g. RAGAS). (It used substring matching until "use" was found counting as
present inside "user".)

## Schema

See `database/migrations/` for the full DDL. The 9 tables:

| Table | Purpose |
|---|---|
| `users` | Placeholder multi-user support (not wired to real auth in this build) |
| `repositories` | One row per indexed repo: URL, default branch, languages, indexed commit |
| `files` | One row per ingested source file |
| `code_chunks` | Functions/classes/methods/modules, with `embedding vector` (size depends on the model; `repositories.embedding_model` records which) (BM25 is computed in Python, not stored) |
| `chunk_relationships` | The code graph: `CALLS` / `IMPORTS` / `CONTAINS` / `INHERITS_FROM` edges |
| `ingestion_jobs` | The async job queue |
| `conversations`, `messages` | Multi-turn chat history (two tables) |
| `retrieval_logs` | Per-query latency and token tracking, for the evaluation dashboard and debugging |

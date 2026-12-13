// Thin fetch wrapper around the RepoMind FastAPI backend. Set
// NEXT_PUBLIC_API_BASE in your environment (e.g. Vercel project settings) to
// point at your deployed backend; defaults to localhost for local dev.
const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

export interface JobStatus {
  job_id: string; // random UUID, not a guessable sequence number
  repository_url: string;
  status: "pending" | "running" | "completed" | "failed";
  progress_stage: string | null;
  error_message: string | null;
  files_indexed: number | null;
  chunks_indexed: number | null;
}

export interface IngestResponse extends JobStatus {
  // true when this repo was already queued/indexing and that job was returned
  deduplicated: boolean;
}

export interface Citation {
  index: number;
  file_path: string;
  start_line: number;
  end_line: number;
  symbol: string;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  route: string;
  conversation_id: string; // random token; send it back to continue the conversation
  retrieval_debug: { file_path: string; symbol: string }[];
  indexed_commit: string | null;
  search_query: string; // differs from the question when a follow-up was rewritten
  uncited: boolean; // code was provided but the answer cites none of it
}

export interface RepositoryInfo {
  id: number;
  owner: string;
  name: string;
  url: string;
  default_branch: string;
  stars: number;
  languages: Record<string, number>;
  indexed_commit: string;
  indexed_at: string;
  chunk_count: number;
}

export interface EvaluationSummary {
  n: number;
  mean_recall: number;
  mrr: number;
  mean_ndcg: number;
  mean_latency_ms: number;
  // only present when the harness ran with --generate
  citation_rate?: number;
  cites_expected_rate?: number;
  mean_faithfulness?: number;
}

export interface EvaluationConfigReport extends EvaluationSummary {
  by_type: Record<string, EvaluationSummary>;
}

export interface EvaluationReport {
  generated_at: string;
  // Recorded since hosted-light mode; older reports don't have them.
  embedding_model?: string;
  reranker?: string;
  llm_model?: string | null;
  k: number;
  n_questions: number;
  question_types: string[];
  questions_with_unindexed_expected_files: string[];
  configs: Record<string, EvaluationConfigReport>;
}

export interface Meta {
  log_retention_days: number;
  tracing_enabled: boolean;
}

/** An HTTP error from the backend. `status` lets callers react to specific
 * cases (e.g. 404 conversation expired, 429 rate limit, 503 model busy).
 * status 0 means the server couldn't be reached at all. */
export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: { "Content-Type": "application/json", ...(options?.headers || {}) },
    });
  } catch {
    throw new ApiError(0, "Can't reach the server. It may be starting up or offline; please try again shortly.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    const detail = typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`;
    throw new ApiError(res.status, detail);
  }
  return res.json();
}

export function ingestRepository(repoUrl: string, force = false): Promise<IngestResponse> {
  return apiFetch("/repositories/ingest", {
    method: "POST",
    body: JSON.stringify({ repo_url: repoUrl, force }),
  });
}

export function getJobStatus(jobId: string): Promise<JobStatus> {
  return apiFetch(`/repositories/jobs/${encodeURIComponent(jobId)}`);
}

export function getRepository(owner: string, name: string): Promise<RepositoryInfo> {
  return apiFetch(`/repositories/${owner}/${name}`);
}

export function askQuestion(
  repoUrl: string,
  question: string,
  conversationId?: string,
): Promise<ChatResponse> {
  return apiFetch("/chat", {
    method: "POST",
    body: JSON.stringify({ repo_url: repoUrl, question, conversation_id: conversationId }),
  });
}

export function getLatestEvaluation(): Promise<EvaluationReport> {
  return apiFetch("/evaluation/latest");
}

export interface FileEntry {
  path: string;
  language: string;
  function_count: number;
  class_count: number;
}

export interface SymbolEntry {
  id: number;
  chunk_type: string;
  class_name: string | null;
  function_name: string | null;
  start_line: number;
  end_line: number;
}

export function listFiles(owner: string, name: string): Promise<{ files: FileEntry[] }> {
  return apiFetch(`/repositories/${owner}/${name}/files`);
}

export function listSymbols(owner: string, name: string, file: string): Promise<{ symbols: SymbolEntry[] }> {
  return apiFetch(`/repositories/${owner}/${name}/symbols?file=${encodeURIComponent(file)}`);
}

export function parseGithubUrl(url: string): { owner: string; name: string } | null {
  const match = url.trim().match(/^https?:\/\/github\.com\/([\w.-]+)\/([\w.-]+?)(\.git)?\/?$/);
  if (!match) return null;
  return { owner: match[1], name: match[2] };
}

export function getMeta(): Promise<Meta> {
  return apiFetch("/meta");
}

export interface StoredMessage {
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  created_at: string;
}

export interface ConversationResponse {
  conversation_id: string;
  indexed_commit: string | null;
  messages: StoredMessage[];
}

/** Reload a conversation (e.g. after a refresh). 404 if it expired or the
 * token doesn't belong to this repository. */
export function getConversation(token: string, repoUrl: string): Promise<ConversationResponse> {
  return apiFetch(`/chat/conversations/${encodeURIComponent(token)}?repo_url=${encodeURIComponent(repoUrl)}`);
}

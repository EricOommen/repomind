"use client";

import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { useCurrentRepo } from "@/hooks/useCurrentRepo";
import { WAKING_UP_HINT, useSlowHint } from "@/hooks/useSlowHint";
import {
  getJobStatus, getRepository, ingestRepository, parseGithubUrl,
  type JobStatus, type RepositoryInfo,
} from "@/services/api";

const POLL_MS = 2000;
// Indexing a medium repo takes minutes; past this, something is wrong.
const POLL_TIMEOUT_MS = 20 * 60 * 1000;
// Consecutive failed polls before giving up (about one minute).
const MAX_POLL_FAILURES = 30;

export default function DashboardPage() {
  const router = useRouter();
  const { repoUrl, setRepoUrl } = useCurrentRepo();
  const [inputUrl, setInputUrl] = useState("");
  const [job, setJob] = useState<JobStatus | null>(null);
  const [repoInfo, setRepoInfo] = useState<RepositoryInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [force, setForce] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [connectionLost, setConnectionLost] = useState(false);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const slowSubmit = useSlowHint(submitting);

  const stopPolling = () => {
    if (pollRef.current) clearInterval(pollRef.current);
    pollRef.current = null;
  };

  useEffect(() => {
    if (repoUrl) {
      setInputUrl(repoUrl);
      const parsed = parseGithubUrl(repoUrl);
      if (parsed) {
        getRepository(parsed.owner, parsed.name).then(setRepoInfo).catch(() => setRepoInfo(null));
      }
    }
  }, [repoUrl]);

  useEffect(() => stopPolling, []);

  const handleIngest = async () => {
    setError(null);
    setRepoInfo(null);
    const parsed = parseGithubUrl(inputUrl);
    if (!parsed) {
      setError("Enter a valid public GitHub URL, e.g. https://github.com/owner/repo");
      return;
    }

    setNotice(null);
    setConnectionLost(false);
    stopPolling();
    setSubmitting(true);
    try {
      const started = await ingestRepository(inputUrl, force);
      setRepoUrl(inputUrl);
      setJob(started);
      if (started.deduplicated) {
        setNotice("This repository is already being indexed; showing that job's progress.");
      }

      const startedAt = Date.now();
      let failures = 0;
      pollRef.current = setInterval(async () => {
        if (Date.now() - startedAt > POLL_TIMEOUT_MS) {
          stopPolling();
          setError("Indexing is taking unusually long. Check back later or try again.");
          return;
        }
        let status: JobStatus;
        try {
          status = await getJobStatus(started.job_id);
          failures = 0;
          setConnectionLost(false);
        } catch (e) {
          // Network blips and a sleeping free-tier server are normal: keep
          // trying for a while and say so, instead of failing silently.
          failures += 1;
          setConnectionLost(true);
          if (failures >= MAX_POLL_FAILURES) {
            stopPolling();
            setConnectionLost(false);
            setError("Lost contact with the server while indexing. Refresh the page to check on it.");
          }
          return;
        }
        setJob(status);
        if (status.status === "completed" || status.status === "failed") {
          stopPolling();
          if (status.status === "completed") {
            if (status.progress_stage === "already_up_to_date") {
              setNotice("Already up to date: the latest commit is already indexed. Tick \"Re-index anyway\" to rebuild it.");
            }
            const info = await getRepository(parsed.owner, parsed.name);
            setRepoInfo(info);
          }
        }
      }, POLL_MS);
    } catch (e: any) {
      setError(e.message || "Failed to start ingestion");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <h1>Repository Dashboard</h1>
      <h2>Connect a public GitHub repository to index its codebase</h2>

      <div className="card">
        <div className="row">
          <input
            type="text"
            placeholder="https://github.com/owner/repo"
            value={inputUrl}
            onChange={(e) => setInputUrl(e.target.value)}
          />
          <button onClick={handleIngest} disabled={submitting || job?.status === "pending" || job?.status === "running"}>
            Index Repository
          </button>
        </div>
        <label className="status-text" style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 10 }}>
          <input type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} style={{ width: "auto" }} />
          Re-index anyway (even if the latest commit is already indexed)
        </label>
        {error && <p className="status-text error" style={{ marginTop: 10 }}>{error}</p>}
        {notice && <p className="status-text" style={{ marginTop: 10 }}>{notice}</p>}
        {submitting && slowSubmit && <p className="status-text" style={{ marginTop: 10 }}>{WAKING_UP_HINT}</p>}
        {connectionLost && (
          <p className="status-text error" style={{ marginTop: 10 }}>Lost connection to the server, retrying...</p>
        )}

        {job && (job.status === "pending" || job.status === "running") && (
          <p className="status-text" style={{ marginTop: 10 }}>
            <span className="badge">{job.status}</span>{" "}
            {job.progress_stage ? `— ${job.progress_stage.replace(/_/g, " ")}...` : "queued..."}
          </p>
        )}
        {job?.status === "failed" && (
          <p className="status-text error" style={{ marginTop: 10 }}>Failed: {job.error_message}</p>
        )}
      </div>

      {repoInfo && (
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 14 }}>
            <strong>{repoInfo.owner}/{repoInfo.name}</strong>
            <span className="badge">★ {repoInfo.stars}</span>
          </div>

          <div className="metric-grid" style={{ marginBottom: 16 }}>
            <div className="metric-tile">
              <div className="metric-value">{repoInfo.chunk_count}</div>
              <div className="metric-label">chunks indexed</div>
            </div>
            <div className="metric-tile">
              <div className="metric-value mono" style={{ fontSize: 13 }}>
                {repoInfo.indexed_commit ? repoInfo.indexed_commit.slice(0, 7) : "—"}
              </div>
              <div className="metric-label">commit</div>
            </div>
            <div className="metric-tile">
              <div className="metric-value" style={{ fontSize: 13 }}>{repoInfo.default_branch}</div>
              <div className="metric-label">branch</div>
            </div>
          </div>

          {Object.keys(repoInfo.languages || {}).length > 0 && (
            <p className="status-text" style={{ marginBottom: 16 }}>
              Languages:{" "}
              {Object.entries(repoInfo.languages)
                .sort((a, b) => b[1] - a[1])
                .map(([lang, pct]) => `${lang} (${pct}%)`)
                .join(", ")}
            </p>
          )}

          <div className="row">
            <button onClick={() => router.push("/chat")}>Ask questions →</button>
            <button onClick={() => router.push("/explorer")} style={{ background: "transparent", border: "1px solid var(--panel-border)" }}>
              Explore code
            </button>
          </div>
        </div>
      )}

      <div className="card" style={{ opacity: 0.8 }}>
        <p className="status-text">
          Try it on RepoMind&apos;s own repository first — push this project to GitHub, then paste its
          URL above. The example question set in <span className="mono">evaluation/datasets/example.json</span>{" "}
          is written against this exact codebase.
        </p>
      </div>
    </>
  );
}

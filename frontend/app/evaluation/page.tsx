"use client";

import { useEffect, useState } from "react";
import { getLatestEvaluation, type EvaluationReport } from "@/services/api";

const CONFIG_LABELS: Record<string, string> = {
  vector_only: "Vector search only",
  bm25_only: "BM25 only",
  hybrid_rrf: "Hybrid (RRF)",
  hybrid_rrf_rerank: "Hybrid + Reranking",
  hybrid_rerank_graph: "Full system (+ graph, routing)",
};

const CONFIG_ORDER = ["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_rerank", "hybrid_rerank_graph"];

const fmt = (n: number | undefined) => (n === undefined ? "—" : n.toFixed(3));

export default function EvaluationPage() {
  const [report, setReport] = useState<EvaluationReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getLatestEvaluation()
      .then(setReport)
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <>
        <h1>Evaluation Dashboard</h1>
        <div className="card">
          <p className="status-text error">{error}</p>
          <p className="status-text" style={{ marginTop: 8 }}>
            Run <span className="mono">python -m app.evaluation.evaluator --dataset ../evaluation/datasets/itsdangerous.json</span>{" "}
            from the backend folder to produce a report.
          </p>
        </div>
      </>
    );
  }

  if (!report) {
    return (
      <>
        <h1>Evaluation Dashboard</h1>
        <p className="status-text">Loading...</p>
      </>
    );
  }

  const configs = CONFIG_ORDER.filter((c) => report.configs[c]);
  const best = configs.reduce((a, b) => (report.configs[b].mrr > report.configs[a].mrr ? b : a), configs[0]);
  const generated = report.configs[configs[0]]?.citation_rate !== undefined;
  const types = report.question_types || [];
  const missing = report.questions_with_unindexed_expected_files || [];

  return (
    <>
      <h1>Evaluation Dashboard</h1>
      <h2>
        {report.n_questions} questions · top {report.k} results scored for every configuration · generated{" "}
        {new Date(report.generated_at).toLocaleString()}
      </h2>
      {report.embedding_model && (
        <p className="status-text" style={{ marginBottom: 12 }}>
          Embeddings: <code>{report.embedding_model}</code> · reranker: <code>{report.reranker}</code>
          {report.llm_model && <> · answers: <code>{report.llm_model}</code></>}
          {report.reranker === "none" && (
            <> · with no reranker, <code>hybrid_rrf_rerank</code> is the same as <code>hybrid_rrf</code></>
          )}
        </p>
      )}

      {missing.length > 0 && (
        <div className="card">
          <p className="status-text error">
            {missing.length} question(s) expect files that aren&apos;t in the index, so they can&apos;t score:
          </p>
          <ul className="status-text">
            {missing.map((q) => <li key={q}>{q}</li>)}
          </ul>
        </div>
      )}

      <div className="card" style={{ overflowX: "auto" }}>
        <table>
          <thead>
            <tr>
              <th>Configuration</th>
              <th>Recall@{report.k}</th>
              <th>MRR</th>
              <th>nDCG@{report.k}</th>
              <th>Latency</th>
              {generated && <th>Answers with citations</th>}
              {generated && <th>Cites an expected file</th>}
              {generated && <th>Faithfulness (lexical)</th>}
            </tr>
          </thead>
          <tbody>
            {configs.map((c) => {
              const r = report.configs[c];
              return (
                <tr key={c} style={{ background: c === best ? "#13241a" : undefined }}>
                  <td>
                    {CONFIG_LABELS[c] || c}
                    {c === best && <span className="badge" style={{ marginLeft: 8 }}>best MRR</span>}
                  </td>
                  <td>{fmt(r.mean_recall)}</td>
                  <td>{fmt(r.mrr)}</td>
                  <td>{fmt(r.mean_ndcg)}</td>
                  <td>{r.mean_latency_ms.toFixed(0)}ms</td>
                  {generated && <td>{fmt(r.citation_rate)}</td>}
                  {generated && <td>{fmt(r.cites_expected_rate)}</td>}
                  {generated && <td>{fmt(r.mean_faithfulness)}</td>}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {types.length > 1 && (
        <div className="card" style={{ overflowX: "auto" }}>
          <p className="status-text" style={{ marginBottom: 10 }}>
            MRR by question type: averages hide where each component helps.
          </p>
          <table>
            <thead>
              <tr>
                <th>Configuration</th>
                {types.map((t) => (
                  <th key={t}>
                    {t} <span className="status-text">(n={report.configs[configs[0]].by_type[t]?.n ?? 0})</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {configs.map((c) => (
                <tr key={c}>
                  <td>{CONFIG_LABELS[c] || c}</td>
                  {types.map((t) => <td key={t}>{fmt(report.configs[c].by_type[t]?.mrr)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="card">
        <p className="status-text">
          Each configuration adds one component, so a change in the numbers can be attributed to it. Recall: was
          the right file in the top results at all. MRR: how high the first right result ranked. nDCG: whether all
          the relevant code ranked near the top, measured against everything relevant that exists in the repo.
          With --generate: how often answers cite anything, how often they cite a file the answer should come
          from, and a lexical faithfulness proxy (word overlap with the retrieved code, not a semantic check).
        </p>
      </div>
    </>
  );
}

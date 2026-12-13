"""
Comparison experiment (an ablation): runs a hand-labeled question set
against five retrieval configurations, each adding one component, and
reports Recall@K, MRR@K and nDCG@K for each, overall and per question type.
With --generate it also calls the LLM and reports how often answers cite
anything, how often they cite an expected file, and a lexical faithfulness
proxy.

Every configuration is scored on its top K (settings.final_top_k) results,
and the full-system configuration runs exactly the chat pipeline
(rag_service._retrieve), so the numbers describe what users get.

Usage:
    python -m app.evaluation.evaluator --dataset ../evaluation/datasets/itsdangerous.json
    python -m app.evaluation.evaluator --dataset ../evaluation/datasets/example.json \\
        --repo-url https://github.com/<you>/repomind --generate

Saves a timestamped JSON report to evaluation/reports/, which
app/api/evaluation.py serves to the frontend's evaluation dashboard.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database.session import normalize_database_url
from app.evaluation.metrics import (
    cites_expected_file, faithfulness, has_citation, ndcg_at_k, recall_at_k, reciprocal_rank,
)
from app.generation.llm import generate_answer
from app.generation.prompt import build_context_items
from app.retrieval.bm25_search import bm25_search
from app.generation.llm import resolved_model
from app.retrieval.embeddings import (
    EmbeddingModelMismatch, active_embedding_model, embed_query, reranker_enabled,
)
from app.retrieval.hybrid_search import fused_candidates, rerank_candidates
from app.retrieval.vector_search import ensure_embedding_model, vector_search
from app.services.ingestion_service import ingest_repository
from app.services.rag_service import _retrieve

REPORTS_DIR = Path(__file__).resolve().parents[3] / "evaluation" / "reports"

CONFIGS = ["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_rerank", "hybrid_rerank_graph"]


def _retrieve_for_config(session, repository_id: int, question: str, config: str):
    t0 = time.monotonic()
    k = settings.final_top_k

    if config == "vector_only":
        chunks = vector_search(session, repository_id, embed_query(question), k)
    elif config == "bm25_only":
        chunks = bm25_search(session, repository_id, question, k)
    elif config == "hybrid_rrf":
        # vector + BM25 + identifier names, fused by RRF, no reranking
        chunks = fused_candidates(session, repository_id, question)
    elif config == "hybrid_rrf_rerank":
        fused = fused_candidates(session, repository_id, question)
        chunks = rerank_candidates(question, fused[: settings.hybrid_top_k])
    elif config == "hybrid_rerank_graph":
        # The full system: routing, graph lookups, summary coverage, hybrid
        # fallback. Identical to what /chat does.
        chunks = _retrieve(session, repository_id, question).chunks
    else:
        raise ValueError(f"Unknown config: {config}")

    # Same K for every configuration, so they're compared on equal terms.
    return chunks[:k], int((time.monotonic() - t0) * 1000)


def _total_relevant_chunks(session, repository_id: int, expected_files: list[str]) -> int:
    """How many chunks in the repo belong to the expected files: the
    denominator a perfect ranking is measured against (nDCG's IDCG)."""
    return session.execute(text("""
        SELECT count(*) FROM code_chunks cc JOIN files f ON f.id = cc.file_id
        WHERE cc.repository_id = :r AND f.path = ANY(:paths)
    """), {"r": repository_id, "paths": expected_files}).scalar() or 0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _summarize(rows: list[dict], do_generate: bool) -> dict:
    out = {
        "n": len(rows),
        "mean_recall": _mean([r["recall"] for r in rows]),
        "mrr": _mean([r["reciprocal_rank"] for r in rows]),
        "mean_ndcg": _mean([r["ndcg"] for r in rows]),
        "mean_latency_ms": _mean([r["latency_ms"] for r in rows]),
    }
    if do_generate:
        out["citation_rate"] = _mean([r["has_citation"] for r in rows])
        out["cites_expected_rate"] = _mean([r["cites_expected"] for r in rows])
        out["mean_faithfulness"] = _mean([r["faithfulness"] for r in rows])
    return out


def run_comparison(session, repository_id: int, dataset: list[dict], do_generate: bool) -> dict:
    k = settings.final_top_k
    missing = []
    for item in dataset:
        if _total_relevant_chunks(session, repository_id, item["expected_files"]) == 0:
            missing.append(item["question"])
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        # Results depend on these, so every report records them.
        "embedding_model": active_embedding_model(),
        "reranker": settings.reranker if not reranker_enabled() else f"local:{settings.local_reranker_model}",
        "llm_model": resolved_model() if do_generate else None,
        "k": k,
        "n_questions": len(dataset),
        "question_types": sorted({item.get("type", "untyped") for item in dataset}),
        # Expected files that aren't in the index can never be found, which
        # silently zeroes those questions (as happened with a path prefix bug).
        "questions_with_unindexed_expected_files": missing,
        "configs": {},
    }

    for config in CONFIGS:
        rows = []
        for item in dataset:
            question, expected = item["question"], item["expected_files"]
            chunks, latency_ms = _retrieve_for_config(session, repository_id, question, config)
            files = [c.file_path for c in chunks]
            row = {
                "question": question, "type": item.get("type", "untyped"),
                "retrieved_files": files, "latency_ms": latency_ms,
                "recall": recall_at_k(files, expected, k),
                "reciprocal_rank": reciprocal_rank(files, expected, k),
                "ndcg": ndcg_at_k(files, expected, k,
                                  _total_relevant_chunks(session, repository_id, expected)),
            }
            if do_generate:
                gen = generate_answer(question, build_context_items(chunks))
                cited = {c["file_path"] for c in gen["citations"]}
                row["has_citation"] = has_citation(cited)
                row["cites_expected"] = cites_expected_file(cited, expected)
                row["faithfulness"] = faithfulness(
                    gen["answer"], [getattr(c, "content", None) or getattr(c, "text", "") for c in chunks])
            rows.append(row)

        summary = _summarize(rows, do_generate)
        summary["by_type"] = {
            t: _summarize([r for r in rows if r["type"] == t], do_generate)
            for t in report["question_types"]
        }
        summary["per_question"] = rows
        report["configs"][config] = summary

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repo-url", help="Defaults to the dataset's repo_url, if it has one")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--publish", action="store_true",
                        help="Also save as evaluation/reports/published.json, the report that is "
                             "committed and shipped with the deployment (others stay local)")
    parser.add_argument("--generate", action="store_true",
                        help="Also call the LLM to score citations and faithfulness (uses API quota)")
    args = parser.parse_args()

    with open(args.dataset) as f:
        data = json.load(f)
    # Either a plain list of questions, or {"repo_url", "commit", "questions": [...]}
    dataset = data["questions"] if isinstance(data, dict) else data
    args.repo_url = args.repo_url or (data.get("repo_url") if isinstance(data, dict) else None)
    if not args.repo_url:
        raise SystemExit("Pass --repo-url (the dataset doesn't name its repository).")

    engine = create_engine(normalize_database_url(settings.database_url))
    Session = sessionmaker(bind=engine)
    session = Session()

    if not args.skip_ingest:
        print(f"Ingesting {args.repo_url} ...")
        result = ingest_repository(session, args.repo_url)
        if result.get("skipped"):
            print(f"  already up to date ({result['chunks_indexed']} chunks indexed)")
        else:
            print(f"  indexed {result['chunks_indexed']} chunks, {result['edges_indexed']} edges")
        repository_id = result["repository_id"]
    else:
        from app.ingestion.github_loader import validate_github_url
        owner, name = validate_github_url(args.repo_url)
        repository_id = session.execute(
            text("SELECT id FROM repositories WHERE LOWER(owner) = LOWER(:o) AND LOWER(name) = LOWER(:n)"),
            {"o": owner, "n": name},
        ).scalar()
        if repository_id is None:
            raise SystemExit("Repository not found — remove --skip-ingest to ingest it first.")

    try:
        ensure_embedding_model(session, repository_id)
    except EmbeddingModelMismatch as e:
        raise SystemExit(f"{e}\nRun without --skip-ingest and with a fresh index (or delete the repo) first.")
    if not reranker_enabled():
        print("Note: RERANKER=none, so hybrid_rrf_rerank will equal hybrid_rrf. To measure reranking, "
              "pip install -r requirements-local.txt and set RERANKER=local.")

    report = run_comparison(session, repository_id, dataset, args.generate)

    if report["questions_with_unindexed_expected_files"]:
        print("\nWARNING: these questions expect files that aren't in the index, so they can't score:")
        for q in report["questions_with_unindexed_expected_files"]:
            print(f"  - {q}")

    print(f"\n{len(dataset)} questions, top K = {settings.final_top_k}\n")
    header = f"{'config':22} {'Recall':>7} {'MRR':>7} {'nDCG':>7} {'ms':>6}"
    if args.generate:
        header += f" {'cited':>7} {'cites✓':>7} {'faith':>7}"
    print(header)
    for config, result in report["configs"].items():
        line = (f"{config:22} {result['mean_recall']:7.3f} {result['mrr']:7.3f} "
                f"{result['mean_ndcg']:7.3f} {result['mean_latency_ms']:6.0f}")
        if args.generate:
            line += (f" {result['citation_rate']:7.3f} {result['cites_expected_rate']:7.3f} "
                     f"{result['mean_faithfulness']:7.3f}")
        print(line)

    print("\nMRR by question type:")
    types = report["question_types"]
    print(f"{'config':22} " + " ".join(f"{t[:12]:>12}" for t in types))
    for config, result in report["configs"].items():
        print(f"{config:22} " + " ".join(f"{result['by_type'][t]['mrr']:12.3f}" for t in types))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"report_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report to {out_path}")
    if args.publish:
        published = REPORTS_DIR / "published.json"
        with open(published, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Published to {published}: commit it so the deployed Evaluation tab shows it.")


if __name__ == "__main__":
    main()

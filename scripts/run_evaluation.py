"""
Run retrieval, refusal-gate, optional LLM RAG, and latency evaluation.

Usage:
    python scripts/run_evaluation.py              # Real retrieval + threshold-refusal eval
    python scripts/run_evaluation.py --with-llm   # Also calls Gemini API for answer eval
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.services.embeddings import generate_embedding, generate_embeddings
from app.services.evaluation import (
    compute_citation_accuracy,
    compute_lexical_faithfulness,
    compute_recall_at_k,
    compute_reciprocal_rank,
    compute_refusal_accuracy,
    evaluate_retrieval,
    summarize_performance,
)
from app.services.rag import generate_rag_response
from app.services.retriever import (
    has_sufficient_evidence,
    retrieve_from_in_memory_docs,
    retrieve_similar_documents,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_JSON_PATH = REPORTS_DIR / "evaluation_report.json"
REPORT_CSV_PATH = REPORTS_DIR / "evaluation_report.csv"


def _try_db_session():
    """Return a live DB session if PostgreSQL + knowledge_base is ready, else None."""
    try:
        from sqlalchemy import func, select
        from app.database.connection import SessionLocal
        from app.database.models import KnowledgeDocument

        db = SessionLocal()
        count = db.scalar(select(func.count()).select_from(KnowledgeDocument))
        if count and count > 0:
            return db
        db.close()
        return None
    except Exception:
        return None


def _save_metrics_to_db(db: Any, report: dict[str, Any]) -> None:
    """Persist summary metrics into PostgreSQL evaluation_results table."""
    from app.database.models import EvaluationResult

    entries = []
    ret = report["retrieval"]
    if ret.get("recall_at_5") is not None:
        entries.append(("recall_at_5", float(ret["recall_at_5"]), "retrieval"))
    if ret.get("mrr") is not None:
        entries.append(("mrr", float(ret["mrr"]), "retrieval"))
    resp = report["response"]
    if resp.get("refusal_accuracy") is not None:
        entries.append(("refusal_accuracy", float(resp["refusal_accuracy"]), "response"))
    if resp.get("faithfulness_score") is not None:
        entries.append(("faithfulness_score", float(resp["faithfulness_score"]), "response"))
    if resp.get("citation_accuracy") is not None:
        entries.append(("citation_accuracy", float(resp["citation_accuracy"]), "response"))
    perf = report["performance"]
    if perf.get("avg_retrieval_latency_ms") is not None:
        entries.append(("avg_retrieval_latency_ms", float(perf["avg_retrieval_latency_ms"]), "performance"))

    for name, val, cat in entries:
        db.add(
            EvaluationResult(
                metric_name=name,
                metric_value=val,
                metric_category=cat,
                notes=f"mode={report['evaluation_mode']}",
            )
        )
    db.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and optional RAG generation.")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Call the configured Gemini API to evaluate full RAG answer generation.",
    )
    args = parser.parse_args()

    questions = json.loads(settings.evaluation_questions_path.read_text(encoding="utf-8"))
    policies = json.loads(settings.knowledge_base_path.read_text(encoding="utf-8"))

    db = _try_db_session()
    if db is not None:
        eval_mode = "live_pgvector"
        in_memory_docs = []
        print("Using live PostgreSQL + pgvector for semantic retrieval evaluation.")
    else:
        eval_mode = "offline_embeddings_cosine"
        print("PostgreSQL unavailable or empty; running exact same Sentence Transformer cosine retrieval in memory.")
        texts = [f"{d['title']}\nCategory: {d['category']}\n{d['content']}" for d in policies]
        doc_vectors = generate_embeddings(texts)
        in_memory_docs = [{**doc, "embedding": vec} for doc, vec in zip(policies, doc_vectors)]

    retrieval_records = []
    per_question_rows = []
    retrieval_latencies = []
    llm_latencies = []
    total_latencies = []
    costs = []

    predicted_refused = []
    expected_refused = []
    faithfulness_scores = []
    citation_scores = []

    policy_by_id = {doc["document_id"]: doc for doc in policies}

    for q in questions:
        qid = q["question_id"]
        query = q["question"]
        relevant_ids = q.get("relevant_document_ids", [])

        # Support both the starter schema (expected_behavior) and extended schema (should_refuse).
        expected_behavior = q.get("expected_behavior")
        if expected_behavior is not None:
            should_refuse = expected_behavior in {"refuse", "refuse_or_qualify"}
        else:
            expected_behavior = "refuse" if q.get("should_refuse", False) else "answer"
            should_refuse = bool(q.get("should_refuse", False))

        # Infer category and expected source citations from policies.json if omitted.
        category = q.get("category")
        if not category:
            first_doc = policy_by_id.get(relevant_ids[0]) if relevant_ids else None
            category = first_doc["category"] if first_doc else "General Inquiry"

        expected_refs = q.get("expected_citations")
        if expected_refs is None:
            expected_refs = [
                policy_by_id[did]["source_reference"]
                for did in relevant_ids
                if did in policy_by_id
            ] if not should_refuse else []

        t0 = time.perf_counter()
        if db is not None:
            retrieved, r_lat_ms = retrieve_similar_documents(db, query, top_k=5)
        else:
            q_vec = generate_embedding(query)
            retrieved = retrieve_from_in_memory_docs(
                query, in_memory_docs, top_k=5, query_embedding=q_vec
            )
            r_lat_ms = round((time.perf_counter() - t0) * 1000, 2)

        retrieval_latencies.append(r_lat_ms)
        retrieved_ids = [d["document_id"] for d in retrieved]
        top_sim = retrieved[0]["similarity_score"] if retrieved else 0.0

        recall_5 = compute_recall_at_k(retrieved_ids, relevant_ids, k=5) if relevant_ids else None
        rr = compute_reciprocal_rank(retrieved_ids, relevant_ids) if relevant_ids else None
        retrieval_records.append({"retrieved_ids": retrieved_ids, "relevant_ids": relevant_ids})

        # Determine refusal (threshold gate only, or full RAG when --with-llm is passed)
        llm_lat_ms = None
        cost = None
        if args.with_llm:
            rag_res = generate_rag_response(
                question=query,
                predicted_category=category,
                retrieved_docs=retrieved,
            )
            llm_lat_ms = rag_res["llm_latency_ms"]
            cost = rag_res["estimated_cost_usd"]
            if llm_lat_ms:
                llm_latencies.append(llm_lat_ms)
            costs.append(cost)
            refused = rag_res["support_status"] != "supported"
            if not should_refuse and rag_res["support_status"] == "supported":
                faithfulness_scores.append(
                    compute_lexical_faithfulness(
                        rag_res["answer"], [d["content"] for d in retrieved]
                    )
                )
                citation_scores.append(
                    compute_citation_accuracy(rag_res["citations"], expected_refs)
                )
        else:
            refused = not has_sufficient_evidence(retrieved)

        t_lat_ms = round((time.perf_counter() - t0) * 1000, 2)
        total_latencies.append(t_lat_ms)
        predicted_refused.append(refused)
        expected_refused.append(should_refuse)

        per_question_rows.append(
            {
                "question_id": qid,
                "category": category,
                "expected_behavior": expected_behavior,
                "should_refuse": should_refuse,
                "predicted_refused": refused,
                "top_doc": retrieved_ids[0] if retrieved_ids else "",
                "top_similarity": top_sim,
                "expected_docs": ", ".join(relevant_ids),
                "recall_at_5": recall_5,
                "reciprocal_rank": round(rr, 4) if rr is not None else None,
                "retrieval_ms": r_lat_ms,
            }
        )

    ret_summary = evaluate_retrieval(retrieval_records, k=5)
    refusal_acc = compute_refusal_accuracy(predicted_refused, expected_refused)
    perf_summary = summarize_performance(
        retrieval_latencies, llm_latencies, total_latencies, costs
    )

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": f"{eval_mode}{'_with_llm' if args.with_llm else '_retrieval_gate_only'}",
        "embedding_model": settings.embedding_model,
        "retrieval_similarity_threshold": settings.retrieval_similarity_threshold,
        "total_questions": len(questions),
        "retrieval": ret_summary,
        "response": {
            "mode": (
                "Full Gemini RAG"
                if args.with_llm
                else "Retrieval threshold gate only (run with --with-llm for live Gemini metrics)"
            ),
            "refusal_accuracy": refusal_acc,
            "faithfulness_score": (
                round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
                if faithfulness_scores
                else None
            ),
            "citation_accuracy": (
                round(sum(citation_scores) / len(citation_scores), 4)
                if citation_scores
                else None
            ),
        },
        "performance": perf_summary,
        "limitations": (
            f"Small {len(questions)}-question starter benchmark from data/raw/evaluation_questions.json. "
            "Similarity thresholds alone cannot catch policy-explicit refusals (e.g. exact support "
            "opening hours or unconfirmed bank reversals) that are topically similar to policy text — "
            "the grounded LLM prompt handles those when running with --with-llm. "
            "Lexical faithfulness is only a rough proxy."
        ),
        "per_question_results": per_question_rows,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with REPORT_CSV_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(per_question_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_question_rows)

    if db is not None:
        try:
            _save_metrics_to_db(db, report)
            print("Saved summary metrics to PostgreSQL (evaluation_results).")
        except Exception as exc:
            db.rollback()
            print(f"Warning: could not persist evaluation metrics to DB: {exc}")
        finally:
            db.close()

    print("\n--- Evaluation Summary ---")
    print(f"Mode:             {report['evaluation_mode']}")
    print(f"Recall@5:         {ret_summary['recall_at_5']}")
    print(f"MRR:              {ret_summary['mrr']}")
    print(f"Refusal Accuracy: {refusal_acc}")
    print(f"Faithfulness:     {report['response']['faithfulness_score'] or 'Unavailable (run --with-llm)'}")
    print(f"Citation Acc:     {report['response']['citation_accuracy'] or 'Unavailable (run --with-llm)'}")
    print(f"Avg Retrieval ms: {perf_summary['avg_retrieval_latency_ms']}")
    print(f"Est. Cost/Query:  {perf_summary['estimated_cost_per_query']}")
    print(f"Saved JSON:       {REPORT_JSON_PATH}")
    print(f"Saved CSV:        {REPORT_CSV_PATH}")


if __name__ == "__main__":
    main()

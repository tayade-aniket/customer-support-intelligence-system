"""
Semantic retrieval service using Sentence Transformers and pgvector.

What this module does:
    Embeds a customer's query and searches PostgreSQL (pgvector) for the top K
    most semantically similar knowledge-base policy documents.

Why it is needed:
    RAG depends on supplying relevant, grounded company policy excerpts to the
    LLM. Retrieving documents by cosine similarity finds matching policies even
    when the customer uses different wording than the policy document.

How it works:
    1. Calls `generate_embedding(query)` to produce a normalized 384-dim vector.
    2. Runs a pgvector cosine-distance query (`embedding.cosine_distance(...)`)
       ordered ascending (smallest distance = highest similarity).
    3. Converts distance to similarity (`1.0 - distance`) and flags each result
       against `settings.retrieval_similarity_threshold`.

    Important limitation:
        A high cosine similarity score only measures topic closeness — it does
        NOT guarantee that a document actually answers the customer's question.

Input:
    SQLAlchemy session, customer query string, optional top_k and threshold.

Output:
    Tuple of (list of retrieved doc dicts, retrieval_latency_ms).
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import KnowledgeDocument
from app.services.embeddings import cosine_similarity, generate_embedding


def has_sufficient_evidence(
    retrieved_docs: list[dict[str, Any]],
    threshold: float | None = None,
) -> bool:
    """Return True if at least one retrieved document meets the similarity threshold."""
    if not retrieved_docs:
        return False
    min_score = (
        settings.retrieval_similarity_threshold if threshold is None else threshold
    )
    return float(retrieved_docs[0]["similarity_score"]) >= min_score


def retrieve_similar_documents(
    db: Session,
    query: str,
    top_k: int | None = None,
    threshold: float | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """
    Search PostgreSQL + pgvector for the top-K most relevant knowledge-base docs.

    Returns:
        (results, latency_ms)
    """
    start = time.perf_counter()
    k = settings.retrieval_top_k if top_k is None else top_k
    min_score = (
        settings.retrieval_similarity_threshold if threshold is None else threshold
    )

    if not query or not query.strip():
        return [], round((time.perf_counter() - start) * 1000, 2)

    query_vector = generate_embedding(query)
    distance_expr = KnowledgeDocument.embedding.cosine_distance(query_vector)

    stmt = (
        select(KnowledgeDocument, distance_expr.label("distance"))
        .order_by(distance_expr)
        .limit(k)
    )
    rows = db.execute(stmt).all()

    results: list[dict[str, Any]] = []
    for doc, distance in rows:
        similarity = round(max(0.0, min(1.0, 1.0 - float(distance))), 4)
        results.append(
            {
                "document_id": doc.document_id,
                "title": doc.title,
                "category": doc.category,
                "source_reference": doc.source_reference,
                "content": doc.content,
                "is_fictional_demo": doc.is_fictional_demo,
                "similarity_score": similarity,
                "meets_threshold": similarity >= min_score,
            }
        )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return results, latency_ms


def retrieve_from_in_memory_docs(
    query: str,
    docs_with_embeddings: list[dict[str, Any]],
    top_k: int | None = None,
    threshold: float | None = None,
    query_embedding: list[float] | None = None,
) -> list[dict[str, Any]]:
    """
    Rank in-memory documents by cosine similarity (used by offline tests/eval).

    Production API routes always query PostgreSQL via `retrieve_similar_documents()`.
    """
    if not query or not docs_with_embeddings:
        return []

    k = settings.retrieval_top_k if top_k is None else top_k
    min_score = (
        settings.retrieval_similarity_threshold if threshold is None else threshold
    )
    q_vec = query_embedding if query_embedding is not None else generate_embedding(query)

    scored = []
    for doc in docs_with_embeddings:
        sim = round(max(0.0, min(1.0, cosine_similarity(q_vec, doc["embedding"]))), 4)
        scored.append(
            {
                "document_id": doc["document_id"],
                "title": doc["title"],
                "category": doc["category"],
                "source_reference": doc["source_reference"],
                "content": doc["content"],
                "is_fictional_demo": bool(doc.get("is_fictional_demo", True)),
                "similarity_score": sim,
                "meets_threshold": sim >= min_score,
            }
        )

    scored.sort(key=lambda item: item["similarity_score"], reverse=True)
    return scored[:k]

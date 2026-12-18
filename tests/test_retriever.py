"""Unit tests for cosine similarity, ranking, and retrieval threshold gating."""

from __future__ import annotations

from app.services.embeddings import cosine_similarity
from app.services.retriever import has_sufficient_evidence, retrieve_from_in_memory_docs


def test_cosine_similarity_basic_vectors() -> None:
    assert round(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 4) == 1.0
    assert round(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 4) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_retrieve_from_in_memory_docs_ranks_highest_first() -> None:
    docs = [
        {
            "document_id": "POL-REF-001",
            "title": "Refund Policy",
            "category": "Refunds and Returns",
            "source_reference": "Refund Policy - Demonstration Knowledge Base",
            "content": "Customers may request a refund within 30 calendar days of delivery.",
            "embedding": [0.9, 0.1, 0.0],
        },
        {
            "document_id": "POL-SHP-001",
            "title": "Shipping and Delivery Policy",
            "category": "Shipping and Delivery",
            "source_reference": "Shipping Policy - Demonstration Knowledge Base",
            "content": "Standard delivery usually takes 3 to 7 business days after dispatch.",
            "embedding": [0.0, 0.0, 1.0],
        },
    ]
    results = retrieve_from_in_memory_docs(
        query="refund window",
        docs_with_embeddings=docs,
        top_k=2,
        threshold=0.5,
        query_embedding=[1.0, 0.0, 0.0],
    )
    assert len(results) == 2
    assert results[0]["document_id"] == "POL-REF-001"
    assert results[0]["meets_threshold"] is True
    assert results[1]["meets_threshold"] is False


def test_has_sufficient_evidence_threshold_gate() -> None:
    assert has_sufficient_evidence([], threshold=0.4) is False
    assert has_sufficient_evidence([{"similarity_score": 0.25}], threshold=0.4) is False
    assert has_sufficient_evidence([{"similarity_score": 0.65}], threshold=0.4) is True

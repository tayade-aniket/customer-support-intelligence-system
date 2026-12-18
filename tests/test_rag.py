"""Unit tests for RAG grounding, refusal behavior, citation sanitization, and cost."""

from __future__ import annotations

import json

from app.services.rag import (
    STANDARD_REFUSAL_MESSAGE,
    estimate_query_cost,
    generate_rag_response,
)

SAMPLE_DOCS = [
    {
        "document_id": "POL-REF-001",
        "title": "Refund Policy",
        "category": "Refunds and Returns",
        "source_reference": "Refund Policy - Demonstration Knowledge Base",
        "content": "Customers may request a refund within 30 calendar days of delivery for eligible purchases.",
        "similarity_score": 0.78,
        "meets_threshold": True,
    }
]


def test_rag_refuses_without_calling_llm_when_evidence_is_weak() -> None:
    called = {"count": 0}

    def fake_llm(system_prompt: str, user_prompt: str):
        called["count"] += 1
        return "{}", 10, 10

    weak_docs = [{**SAMPLE_DOCS[0], "similarity_score": 0.15, "meets_threshold": False}]
    result = generate_rag_response(
        question="What is the company's policy for international satellite phone repairs?",
        predicted_category="General Inquiry",
        retrieved_docs=weak_docs,
        threshold=0.40,
        llm_callable=fake_llm,
    )
    assert called["count"] == 0
    assert result["answer"] == STANDARD_REFUSAL_MESSAGE
    assert result["support_status"] == "insufficient_evidence"
    assert result["requires_human_review"] is True
    assert result["citations"] == []


def test_rag_returns_validated_response_and_strips_fake_citations() -> None:
    def fake_llm(system_prompt: str, user_prompt: str):
        payload = {
            "answer": "Customers may request a refund within 30 calendar days of delivery.",
            "category": "Refunds and Returns",
            "support_status": "supported",
            "citations": ["Refund Policy - Demonstration Knowledge Base", "INVENTED-POLICY-999"],
            "requires_human_review": False,
            "refusal_reason": None,
        }
        return json.dumps(payload), 120, 45

    result = generate_rag_response(
        question="How long do I have to request a refund after delivery?",
        predicted_category="Refunds and Returns",
        retrieved_docs=SAMPLE_DOCS,
        threshold=0.40,
        llm_callable=fake_llm,
    )
    assert result["support_status"] == "supported"
    assert result["citations"] == ["Refund Policy - Demonstration Knowledge Base"]
    assert result["requires_human_review"] is False


def test_rag_handles_invalid_json_gracefully() -> None:
    def bad_json_llm(system_prompt: str, user_prompt: str):
        return "Sure! Here is your answer (not JSON).", 50, 20

    result = generate_rag_response(
        question="How many days for a refund?",
        predicted_category="Refunds and Returns",
        retrieved_docs=SAMPLE_DOCS,
        threshold=0.40,
        llm_callable=bad_json_llm,
    )
    assert result["support_status"] == "error"
    assert result["requires_human_review"] is True
    assert result["answer"] == STANDARD_REFUSAL_MESSAGE


def test_rag_handles_llm_exception_gracefully() -> None:
    def failing_llm(system_prompt: str, user_prompt: str):
        raise RuntimeError("Simulated API outage")

    result = generate_rag_response(
        question="How many days for a refund?",
        predicted_category="Refunds and Returns",
        retrieved_docs=SAMPLE_DOCS,
        threshold=0.40,
        llm_callable=failing_llm,
    )
    assert result["support_status"] == "error"
    assert result["requires_human_review"] is True
    assert "Simulated API outage" in result["refusal_reason"]


def test_estimate_query_cost_never_invents_missing_pricing() -> None:
    assert estimate_query_cost(100, 50, input_cost_per_1m=None, output_cost_per_1m=None) is None
    assert estimate_query_cost(None, 50, input_cost_per_1m=1.0, output_cost_per_1m=2.0) is None
    cost = estimate_query_cost(1000, 500, input_cost_per_1m=1.0, output_cost_per_1m=2.0)
    assert cost == 0.002

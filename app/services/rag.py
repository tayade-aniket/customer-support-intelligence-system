"""
Retrieval-Augmented Generation (RAG) response service.

What this module does:
    Combines retrieved knowledge-base documents with a strict grounding prompt
    and calls the Google Gemini API (`google-genai` SDK) to produce a validated
    JSON support response with citations and human-review indicators.

Why it is needed:
    Sending customer questions directly to an LLM invites hallucinations about
    company policies, prices, and deadlines. Gating generation on retrieved
    evidence and validating JSON output + citations makes answers safer and
    easier to audit.

How it works:
    1. Checks `has_sufficient_evidence()` against the configured similarity
       threshold. If evidence is insufficient, refuses immediately WITHOUT
       calling the LLM.
    2. Formats retrieved policy excerpts into a numbered context block.
    3. Calls Gemini via `client.interactions.create(...)` with JSON schema output.
    4. Validates the JSON with Pydantic (`RAGStructuredOutput`).
    5. Filters citations so only `source_reference` values that were actually
       retrieved can appear in the final output.
    6. Computes estimated cost ONLY when both token counts and configurable
       pricing are available; otherwise leaves cost as `None` ("Unavailable").

Input:
    Customer question text, predicted category, retrieved document list, and an
    optional `llm_callable` for zero-cost unit testing.

Output:
    Dictionary containing answer, category, support_status, citations,
    requires_human_review, refusal_reason, llm_latency_ms, token counts, and
    estimated_cost_usd.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from app.config import settings
from app.services.retriever import has_sufficient_evidence

STANDARD_REFUSAL_MESSAGE = (
    "I couldn't find enough reliable information in the available knowledge base "
    "to answer this question confidently. Please contact a human support representative."
)

SYSTEM_PROMPT = """You are a professional, polite customer support assistant using a fictional demonstration knowledge base.

Strict rules:
1. Answer ONLY using facts explicitly stated in the supplied knowledge-base context.
2. Never invent company policies, prices, business hours, response times, deadlines, discounts, warranties, or guarantees.
3. Be concise, clear, and helpful.
4. Include ONLY source_reference IDs from the supplied context inside `citations`.
5. If the supplied context does not contain enough information to answer the question (or explicitly states that the detail is not specified, such as exact opening hours or guaranteed refund arrival dates), set:
   - support_status: "insufficient_evidence"
   - requires_human_review: true
   - citations: []
   - answer: "I couldn't find enough reliable information in the available knowledge base to answer this question confidently. Please contact a human support representative."
   - refusal_reason: brief explanation of what information is missing.
6. NEVER claim or pretend that you have executed an action or confirmed a transaction (such as issuing a refund, reversing a charge, confirming a bank reversal, cancelling an order, modifying billing details, or deleting an account). If the customer asks you to perform or confirm such an action directly, explain that you cannot verify or execute it, share any relevant policy steps from the context, and set:
   - support_status: "action_requires_human"
   - requires_human_review: true
   - refusal_reason: "Customer requested a direct account, refund, or transaction action that requires a human support agent."
"""


class RAGStructuredOutput(BaseModel):
    """Predictable JSON schema expected from the LLM."""

    answer: str = Field(..., description="Helpful, grounded customer support response.")
    category: str = Field(..., description="Predicted support ticket category.")
    support_status: Literal[
        "supported",
        "insufficient_evidence",
        "action_requires_human",
        "error",
    ] = Field(..., description="Whether the answer is supported by retrieved context.")
    citations: list[str] = Field(
        default_factory=list,
        description="List of source_reference IDs copied directly from the context.",
    )
    requires_human_review: bool = Field(
        ..., description="True if a human support agent should review this ticket."
    )
    refusal_reason: str | None = Field(
        default=None,
        description="Short reason when refusing or flagging for human review.",
    )


def format_context(retrieved_docs: list[dict[str, Any]]) -> str:
    """Build a clearly labeled context block from retrieved policy documents."""
    blocks = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        blocks.append(
            f"[Document {idx}]\n"
            f"Document ID: {doc['document_id']}\n"
            f"Source Reference: {doc['source_reference']}\n"
            f"Title: {doc['title']}\n"
            f"Category: {doc['category']}\n"
            f"Similarity Score: {doc['similarity_score']:.4f}\n"
            f"Content: {doc['content']}"
        )
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(
    question: str,
    predicted_category: str,
    retrieved_docs: list[dict[str, Any]],
) -> str:
    """Construct the user prompt combining the ticket question and KB context."""
    context_text = format_context(retrieved_docs)
    return (
        f"Predicted Ticket Category: {predicted_category}\n\n"
        f"Customer Question:\n{question.strip()}\n\n"
        f"Knowledge Base Context:\n{context_text}\n\n"
        "Respond strictly following the required JSON schema."
    )


def estimate_query_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> float | None:
    """
    Estimate USD cost from actual token counts and configurable pricing.

    Returns None when either token usage or pricing is missing so the app never
    fabricates API cost numbers.
    """
    in_price = (
        settings.llm_input_cost_per_1m_tokens
        if input_cost_per_1m is None
        else input_cost_per_1m
    )
    out_price = (
        settings.llm_output_cost_per_1m_tokens
        if output_cost_per_1m is None
        else output_cost_per_1m
    )
    if (
        input_tokens is None
        or output_tokens is None
        or in_price is None
        or out_price is None
    ):
        return None

    cost = (input_tokens / 1_000_000) * in_price + (output_tokens / 1_000_000) * out_price
    return round(cost, 6)


def _call_gemini_api(
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, int | None, int | None]:
    """Call Google Gemini via the current `google-genai` Interactions API."""
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add it to your .env file to enable live LLM generation."
        )

    from google import genai

    client = genai.Client(api_key=settings.gemini_api_key)
    interaction = client.interactions.create(
        model=settings.llm_model,
        system_instruction=system_prompt,
        input=user_prompt,
        generation_config={
            "temperature": settings.llm_temperature,
            "max_output_tokens": settings.llm_max_output_tokens,
        },
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": RAGStructuredOutput.model_json_schema(),
        },
    )

    usage = getattr(interaction, "usage", None)
    input_tokens = getattr(usage, "total_input_tokens", None) if usage else None
    output_tokens = getattr(usage, "total_output_tokens", None) if usage else None
    return interaction.output_text or "", input_tokens, output_tokens


def _build_refusal_response(
    category: str,
    reason: str,
    status: Literal["insufficient_evidence", "error"] = "insufficient_evidence",
    llm_latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Create a standardized safe refusal dictionary flagged for human review."""
    return {
        "answer": STANDARD_REFUSAL_MESSAGE,
        "category": category,
        "support_status": status,
        "citations": [],
        "requires_human_review": True,
        "refusal_reason": reason,
        "llm_latency_ms": llm_latency_ms,
        "input_tokens": None,
        "output_tokens": None,
        "estimated_cost_usd": None,
    }


def _sanitize_citations(
    cited_refs: list[str],
    retrieved_docs: list[dict[str, Any]],
) -> list[str]:
    """Keep only unique citations that actually exist in the retrieved context."""
    allowed_refs = {doc["source_reference"] for doc in retrieved_docs}
    cleaned: list[str] = []
    for ref in cited_refs:
        if ref in allowed_refs and ref not in cleaned:
            cleaned.append(ref)
    return cleaned


def generate_rag_response(
    question: str,
    predicted_category: str,
    retrieved_docs: list[dict[str, Any]],
    threshold: float | None = None,
    llm_callable: Callable[[str, str], tuple[str, int | None, int | None]] | None = None,
) -> dict[str, Any]:
    """
    Generate a grounded, cited RAG response or safely refuse when evidence is weak.

    Args:
        question: Customer question (typically subject + description).
        predicted_category: Category predicted by the ML classifier.
        retrieved_docs: Documents returned by `retrieve_similar_documents()`.
        threshold: Optional similarity cutoff override.
        llm_callable: Optional `(system_prompt, user_prompt) -> (json_text, in_tok, out_tok)`
            function for mocking the LLM cleanly in unit tests.
    """
    min_score = (
        settings.retrieval_similarity_threshold if threshold is None else threshold
    )

    # Gate 1: Refuse early if no retrieved document meets the similarity threshold.
    if not has_sufficient_evidence(retrieved_docs, threshold=min_score):
        top_score = retrieved_docs[0]["similarity_score"] if retrieved_docs else 0.0
        return _build_refusal_response(
            category=predicted_category,
            reason=(
                f"Top retrieved similarity score ({top_score:.2f}) is below the "
                f"configured threshold ({min_score:.2f})."
            ),
            status="insufficient_evidence",
        )

    user_prompt = build_user_prompt(question, predicted_category, retrieved_docs)
    caller = llm_callable if llm_callable is not None else _call_gemini_api

    start = time.perf_counter()
    try:
        raw_text, input_tokens, output_tokens = caller(SYSTEM_PROMPT, user_prompt)
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return _build_refusal_response(
            category=predicted_category,
            reason=f"LLM request failed: {exc}",
            status="error",
            llm_latency_ms=latency_ms,
        )

    llm_latency_ms = round((time.perf_counter() - start) * 1000, 2)

    # Validate structured JSON response using Pydantic.
    try:
        parsed = RAGStructuredOutput.model_validate_json(raw_text)
    except (ValidationError, json.JSONDecodeError, ValueError) as exc:
        return {
            "answer": STANDARD_REFUSAL_MESSAGE,
            "category": predicted_category,
            "support_status": "error",
            "citations": [],
            "requires_human_review": True,
            "refusal_reason": f"LLM returned invalid structured JSON: {exc}",
            "llm_latency_ms": llm_latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": estimate_query_cost(input_tokens, output_tokens),
        }

    # Prevent fabricated citations by keeping only retrieved source references.
    valid_citations = _sanitize_citations(parsed.citations, retrieved_docs)
    support_status = parsed.support_status
    requires_human_review = parsed.requires_human_review
    refusal_reason = parsed.refusal_reason

    # If the model claimed "supported" but supplied no valid citation, flag for review.
    if support_status == "supported" and not valid_citations:
        requires_human_review = True
        refusal_reason = (
            refusal_reason
            or "Response did not include any verifiable citation from retrieved documents."
        )

    return {
        "answer": parsed.answer,
        "category": parsed.category or predicted_category,
        "support_status": support_status,
        "citations": valid_citations,
        "requires_human_review": requires_human_review,
        "refusal_reason": refusal_reason,
        "llm_latency_ms": llm_latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": estimate_query_cost(input_tokens, output_tokens),
    }

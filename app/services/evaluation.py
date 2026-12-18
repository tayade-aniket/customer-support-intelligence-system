"""
Transparent Python evaluation helpers for retrieval, RAG responses, and latency.

What this module does:
    Provides simple, easy-to-explain metric functions for Recall@5, MRR,
    lexical faithfulness (proxy), citation accuracy, refusal accuracy, and
    latency/cost summaries.

Important limitations:
    - Lexical overlap does NOT prove factual correctness (paraphrases score low
      and subtle negations like "not refundable" can share identical words).
    - A small manually reviewed evaluation set (24 questions) is a learning
      baseline, not a substitute for ongoing human evaluation.
"""

from __future__ import annotations

import re
from typing import Any

# Simple English stopword set so lexical overlap focuses on meaningful terms.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "will", "with", "you", "your", "can", "may", "please", "our", "if",
}


def compute_recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5,
) -> float:
    """Return 1.0 if at least one relevant doc appears in the top K results, else 0.0."""
    if not relevant_ids:
        return 0.0
    top_k_set = set(retrieved_ids[:k])
    return 1.0 if any(doc_id in top_k_set for doc_id in relevant_ids) else 0.0


def compute_reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> float:
    """Return 1/rank of the first relevant document (1-indexed), or 0.0 if absent."""
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    records: list[dict[str, Any]],
    k: int = 5,
) -> dict[str, Any]:
    """
    Compute average Recall@K and Mean Reciprocal Rank (MRR) over answerable items.

    Each record expects:
        - `retrieved_ids`: list[str]
        - `relevant_ids`: list[str] (items with empty relevant_ids are skipped)
    """
    answerable = [r for r in records if r.get("relevant_ids")]
    if not answerable:
        return {"recall_at_5": None, "mrr": None, "evaluated_count": 0}

    recalls = [
        compute_recall_at_k(r["retrieved_ids"], r["relevant_ids"], k=k)
        for r in answerable
    ]
    rrs = [
        compute_reciprocal_rank(r["retrieved_ids"], r["relevant_ids"])
        for r in answerable
    ]
    return {
        f"recall_at_{k}": round(sum(recalls) / len(recalls), 4),
        "mrr": round(sum(rrs) / len(rrs), 4),
        "evaluated_count": len(answerable),
    }


def _tokenize_content_words(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def compute_lexical_faithfulness(answer: str, context_texts: list[str]) -> float:
    """
    Estimate fraction of meaningful answer words present in retrieved context.

    WARNING: This is a simple transparent proxy, NOT proof of truthfulness.
    """
    answer_tokens = _tokenize_content_words(answer)
    if not answer_tokens:
        return 0.0
    context_tokens: set[str] = set()
    for text in context_texts:
        context_tokens.update(_tokenize_content_words(text))
    overlap = answer_tokens.intersection(context_tokens)
    return round(len(overlap) / len(answer_tokens), 4)


def compute_citation_accuracy(cited_refs: list[str], expected_refs: list[str]) -> float:
    """Return 1.0 if all expected source references are cited (and none unexpected)."""
    if not expected_refs:
        return 1.0 if not cited_refs else 0.0
    cited_set = set(cited_refs)
    expected_set = set(expected_refs)
    hits = len(expected_set.intersection(cited_set))
    return round(hits / len(expected_set), 4)


def compute_refusal_accuracy(
    predicted_refused: list[bool],
    expected_refused: list[bool],
) -> float | None:
    """Fraction of questions where refusal behavior matched ground truth."""
    if not expected_refused or len(predicted_refused) != len(expected_refused):
        return None
    correct = sum(1 for p, e in zip(predicted_refused, expected_refused) if bool(p) == bool(e))
    return round(correct / len(expected_refused), 4)


def summarize_performance(
    retrieval_latencies_ms: list[float],
    llm_latencies_ms: list[float],
    total_latencies_ms: list[float],
    costs_usd: list[float | None],
) -> dict[str, Any]:
    """Summarize average latencies and cost (showing 'Unavailable' when missing)."""
    def _avg(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 2) if vals else None

    valid_costs = [c for c in costs_usd if c is not None]
    avg_cost = f"${sum(valid_costs) / len(valid_costs):.6f}" if valid_costs else "Unavailable"
    return {
        "avg_retrieval_latency_ms": _avg(retrieval_latencies_ms),
        "avg_llm_latency_ms": _avg(llm_latencies_ms),
        "avg_total_latency_ms": _avg(total_latencies_ms),
        "estimated_cost_per_query": avg_cost,
    }

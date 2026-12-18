"""
REST API endpoints for tickets, RAG generation, knowledge base, and evaluation.

Endpoints:
    - POST /tickets                  Submit and classify a new ticket
    - GET  /tickets                  List ticket history
    - GET  /tickets/{ticket_id}      Fetch one ticket
    - POST /tickets/{ticket_id}/generate  Retrieve KB docs & generate RAG answer
    - GET  /knowledge-base           List/filter knowledge-base policies
    - GET  /evaluation               Retrieve evaluation report & DB metrics
    - GET  /dashboard-stats          Aggregated real stats for Streamlit dashboard
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import desc, or_, select
from sqlalchemy.orm import Session

from app.config import settings
from app.database.connection import get_db
from app.database.models import EvaluationResult, KnowledgeDocument, Ticket
from app.schemas.ticket import KnowledgeDocumentResponse, TicketCreate, TicketResponse
from app.services.classifier import predict_ticket_category
from app.services.rag import generate_rag_response
from app.services.retriever import retrieve_similar_documents

router = APIRouter()

EVAL_REPORT_PATH = settings.project_root / "reports" / "evaluation_report.json"
CLASSIFIER_METRICS_PATH = settings.project_root / "models" / "classifier_metrics.json"


def _generate_ticket_id() -> str:
    """Create a short, readable unique ticket ID like TKT-A1B2C3."""
    return f"TKT-{uuid.uuid4().hex[:6].upper()}"


@router.post("/tickets", response_model=TicketResponse, status_code=status.HTTP_201_CREATED)
def create_ticket(payload: TicketCreate, db: Session = Depends(get_db)) -> Ticket:
    """Validate, classify, and persist a newly submitted customer support ticket."""
    # Classify using the saved TF-IDF + Logistic Regression model.
    try:
        clf_result = predict_ticket_category(payload.subject, payload.description)
        predicted_category = clf_result["predicted_category"]
        confidence = clf_result["confidence"]
        is_uncertain = clf_result["is_uncertain"]
    except FileNotFoundError:
        predicted_category = "General Inquiry"
        confidence = None
        is_uncertain = True

    ticket = Ticket(
        ticket_id=_generate_ticket_id(),
        customer_name=payload.customer_name,
        customer_email=payload.customer_email,
        subject=payload.subject,
        description=payload.description,
        predicted_category=predicted_category,
        classification_confidence=confidence,
        is_category_uncertain=is_uncertain,
        requires_human_review=is_uncertain,
        status="Open",
    )

    try:
        db.add(ticket)
        db.commit()
        db.refresh(ticket)
        return ticket
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not save ticket to database: {exc}",
        ) from exc


@router.get("/tickets", response_model=list[TicketResponse])
def list_tickets(
    category: str | None = Query(default=None),
    requires_human_review: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[Ticket]:
    """Return previously submitted tickets ordered from newest to oldest."""
    stmt = select(Ticket).order_by(desc(Ticket.created_at)).limit(limit)
    if category:
        stmt = stmt.where(Ticket.predicted_category == category)
    if requires_human_review is not None:
        stmt = stmt.where(Ticket.requires_human_review == requires_human_review)
    return list(db.scalars(stmt).all())


@router.get("/tickets/{ticket_id}", response_model=TicketResponse)
def get_ticket(ticket_id: str, db: Session = Depends(get_db)) -> Ticket:
    """Retrieve a single ticket by its public ticket_id."""
    ticket = db.scalar(select(Ticket).where(Ticket.ticket_id == ticket_id))
    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket '{ticket_id}' not found.",
        )
    return ticket


@router.post("/tickets/{ticket_id}/generate", response_model=TicketResponse)
def generate_ticket_response(ticket_id: str, db: Session = Depends(get_db)) -> Ticket:
    """Run semantic retrieval and RAG generation for an existing ticket."""
    ticket = db.scalar(select(Ticket).where(Ticket.ticket_id == ticket_id))
    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket '{ticket_id}' not found.",
        )

    total_start = time.perf_counter()
    query_text = f"{ticket.subject}\n{ticket.description}"

    # 1. Semantic retrieval from PostgreSQL + pgvector
    try:
        retrieved_docs, retrieval_latency_ms = retrieve_similar_documents(db, query_text)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Knowledge-base retrieval failed: {exc}",
        ) from exc

    # 2. Evidence-gated RAG response generation
    rag_result = generate_rag_response(
        question=query_text,
        predicted_category=ticket.predicted_category or "General Inquiry",
        retrieved_docs=retrieved_docs,
    )
    total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)

    # 3. Persist AI response and telemetry back onto the ticket row
    ticket.generated_answer = rag_result["answer"]
    ticket.citations = rag_result["citations"]
    ticket.retrieved_docs = retrieved_docs
    ticket.support_status = rag_result["support_status"]
    ticket.refusal_reason = rag_result["refusal_reason"]
    # Keep human review flagged if either classifier uncertainty or RAG requires it.
    ticket.requires_human_review = bool(
        rag_result["requires_human_review"] or ticket.is_category_uncertain
    )
    if rag_result["support_status"] == "supported" and not ticket.requires_human_review:
        ticket.status = "Answered"
    else:
        ticket.status = "Needs Human Review"

    ticket.retrieval_latency_ms = retrieval_latency_ms
    ticket.llm_latency_ms = rag_result["llm_latency_ms"]
    ticket.total_latency_ms = total_latency_ms
    ticket.estimated_cost_usd = rag_result["estimated_cost_usd"]

    try:
        db.commit()
        db.refresh(ticket)
        return ticket
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not update ticket with generated response: {exc}",
        ) from exc


@router.get("/knowledge-base", response_model=list[KnowledgeDocumentResponse])
def list_knowledge_base(
    category: str | None = Query(default=None),
    search: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[KnowledgeDocument]:
    """Return knowledge-base documents from PostgreSQL with optional search/filter."""
    stmt = select(KnowledgeDocument).order_by(KnowledgeDocument.document_id)
    if category:
        stmt = stmt.where(KnowledgeDocument.category == category)
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                KnowledgeDocument.title.ilike(pattern),
                KnowledgeDocument.content.ilike(pattern),
                KnowledgeDocument.source_reference.ilike(pattern),
            )
        )
    return list(db.scalars(stmt).all())


@router.get("/evaluation")
def get_evaluation_results(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return stored evaluation results from JSON reports and PostgreSQL."""
    eval_report = None
    if EVAL_REPORT_PATH.exists():
        eval_report = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))

    classifier_metrics = None
    if CLASSIFIER_METRICS_PATH.exists():
        classifier_metrics = json.loads(CLASSIFIER_METRICS_PATH.read_text(encoding="utf-8"))

    db_metrics = []
    try:
        rows = db.scalars(
            select(EvaluationResult).order_by(desc(EvaluationResult.evaluated_at)).limit(50)
        ).all()
        db_metrics = [
            {
                "metric_name": row.metric_name,
                "metric_value": row.metric_value,
                "metric_category": row.metric_category,
                "notes": row.notes,
                "evaluated_at": row.evaluated_at.isoformat(),
            }
            for row in rows
        ]
    except Exception:
        # Return file-based results gracefully if the evaluation table is empty/unreachable.
        db_metrics = []

    return {
        "evaluation_report": eval_report,
        "classifier_metrics": classifier_metrics,
        "database_metrics": db_metrics,
    }


@router.get("/dashboard-stats")
def get_dashboard_stats(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Compute real-time summary metrics straight from the tickets table."""
    tickets = list(db.scalars(select(Ticket).order_by(desc(Ticket.created_at))).all())
    total_tickets = len(tickets)
    human_review_count = sum(1 for t in tickets if t.requires_human_review)

    latencies = [t.total_latency_ms for t in tickets if t.total_latency_ms is not None]
    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else None

    category_counts = dict(Counter(t.predicted_category or "Unclassified" for t in tickets))
    daily_counts = dict(
        sorted(Counter(t.created_at.strftime("%Y-%m-%d") for t in tickets).items())
    )

    recent_tickets = [
        {
            "ticket_id": t.ticket_id,
            "subject": t.subject,
            "predicted_category": t.predicted_category or "Unclassified",
            "status": t.status,
            "requires_human_review": t.requires_human_review,
            "created_at": t.created_at.isoformat(),
        }
        for t in tickets[:10]
    ]

    return {
        "total_tickets": total_tickets,
        "human_review_count": human_review_count,
        "average_latency_ms": avg_latency_ms,
        "tickets_by_category": category_counts,
        "tickets_by_date": daily_counts,
        "recent_tickets": recent_tickets,
    }

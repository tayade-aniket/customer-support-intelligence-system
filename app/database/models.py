"""
SQLAlchemy database models for tickets, knowledge-base vectors, and evaluations.

Tables:
    - tickets: submitted customer support tickets, classification, RAG answer,
      citations, human-review status, latency, and optional cost estimate.
    - knowledge_base: fictional policy documents and their pgvector embeddings.
    - evaluation_results: stored metric snapshots from evaluation runs.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, JSON, String, Text

from app.config import settings
from app.database.connection import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Ticket(Base):
    """Stores a customer support ticket and its AI-generated analysis."""

    __tablename__ = "tickets"

    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(String(32), unique=True, index=True, nullable=False)
    customer_name = Column(String(120), nullable=False)
    customer_email = Column(String(255), nullable=False)
    subject = Column(String(255), nullable=False)
    description = Column(Text, nullable=False)

    # Classification outputs
    predicted_category = Column(String(80), nullable=True, index=True)
    classification_confidence = Column(Float, nullable=True)
    is_category_uncertain = Column(Boolean, default=False, nullable=False)

    # RAG generation outputs
    generated_answer = Column(Text, nullable=True)
    citations = Column(JSON, default=list, nullable=False)
    retrieved_docs = Column(JSON, default=list, nullable=False)
    support_status = Column(String(40), nullable=True)
    refusal_reason = Column(Text, nullable=True)

    # Status & human review
    requires_human_review = Column(Boolean, default=False, nullable=False, index=True)
    status = Column(String(40), default="Open", nullable=False)

    # Basic performance telemetry
    retrieval_latency_ms = Column(Float, nullable=True)
    llm_latency_ms = Column(Float, nullable=True)
    total_latency_ms = Column(Float, nullable=True)
    estimated_cost_usd = Column(Float, nullable=True)

    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)


class KnowledgeDocument(Base):
    """Stores a knowledge-base policy document and its semantic embedding."""

    __tablename__ = "knowledge_base"

    document_id = Column(String(32), primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    category = Column(String(80), nullable=False, index=True)
    content = Column(Text, nullable=False)
    source_reference = Column(String(100), unique=True, nullable=False)
    is_fictional_demo = Column(Boolean, default=True, nullable=False)
    embedding = Column(Vector(settings.embedding_dimension), nullable=False)


class EvaluationResult(Base):
    """Stores individual metric measurements from an evaluation run."""

    __tablename__ = "evaluation_results"

    id = Column(Integer, primary_key=True, index=True)
    metric_name = Column(String(100), nullable=False, index=True)
    metric_value = Column(Float, nullable=False)
    metric_category = Column(String(50), nullable=False)
    notes = Column(Text, nullable=True)
    evaluated_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)

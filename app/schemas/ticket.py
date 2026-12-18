"""
Pydantic request and response schemas for the Customer Support API.

What this module does:
    Defines strict input validation and predictable JSON output shapes for
    tickets, retrieved knowledge-base documents, RAG responses, and health checks.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class TicketCreate(BaseModel):
    """Input payload for submitting a new support ticket."""

    customer_name: str = Field(..., min_length=2, max_length=120)
    customer_email: str = Field(..., min_length=5, max_length=255)
    subject: str = Field(..., min_length=3, max_length=255)
    description: str = Field(..., min_length=10, max_length=5000)

    @field_validator("customer_name", "subject", "description")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @field_validator("customer_email")
    @classmethod
    def validate_email_format(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not EMAIL_REGEX.match(cleaned):
            raise ValueError("Please enter a valid email address.")
        return cleaned


class RetrievedDocumentResponse(BaseModel):
    """A single knowledge-base document returned by semantic retrieval."""

    document_id: str
    title: str
    category: str
    source_reference: str
    content: str
    similarity_score: float
    meets_threshold: bool


class TicketResponse(BaseModel):
    """Serialized support ticket returned by FastAPI endpoints."""

    model_config = ConfigDict(from_attributes=True)

    ticket_id: str
    customer_name: str
    customer_email: str
    subject: str
    description: str
    predicted_category: str | None = None
    classification_confidence: float | None = None
    is_category_uncertain: bool = False
    generated_answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    retrieved_docs: list[dict[str, Any]] = Field(default_factory=list)
    support_status: str | None = None
    refusal_reason: str | None = None
    requires_human_review: bool = False
    status: str = "Open"
    retrieval_latency_ms: float | None = None
    llm_latency_ms: float | None = None
    total_latency_ms: float | None = None
    estimated_cost_usd: float | None = None
    created_at: datetime


class KnowledgeDocumentResponse(BaseModel):
    """Serialized knowledge-base document (excluding raw vector floats)."""

    model_config = ConfigDict(from_attributes=True)

    document_id: str
    title: str
    category: str
    content: str
    source_reference: str
    is_fictional_demo: bool = True


class HealthResponse(BaseModel):
    """Health check response describing service readiness."""

    status: str
    app_name: str
    database_connected: bool
    classifier_model_loaded: bool
    gemini_api_key_configured: bool
    details: dict[str, Any] = Field(default_factory=dict)

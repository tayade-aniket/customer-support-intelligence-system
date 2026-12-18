"""FastAPI endpoint tests using an isolated in-memory SQLite stub & mocked RAG."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import Column, DateTime, Float, Integer, JSON, String, Text, Boolean, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import tickets as tickets_api
from app.database.connection import get_db
from app.database.models import Ticket
from app.main import app

# Minimal SQLite-compatible table mirroring Ticket/Evaluation/Knowledge without pgvector column.
_SQLiteBase = declarative_base()


class SQLiteTicket(_SQLiteBase):
    __tablename__ = "tickets"
    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(String(32), unique=True, index=True, nullable=False)
    customer_name = Column(String(120), nullable=False)
    customer_email = Column(String(255), nullable=False)
    subject = Column(String(255), nullable=False)
    description = Column(Text, nullable=False)
    predicted_category = Column(String(80), nullable=True)
    classification_confidence = Column(Float, nullable=True)
    is_category_uncertain = Column(Boolean, default=False, nullable=False)
    generated_answer = Column(Text, nullable=True)
    citations = Column(JSON, default=list, nullable=False)
    retrieved_docs = Column(JSON, default=list, nullable=False)
    support_status = Column(String(40), nullable=True)
    refusal_reason = Column(Text, nullable=True)
    requires_human_review = Column(Boolean, default=False, nullable=False)
    status = Column(String(40), default="Open", nullable=False)
    retrieval_latency_ms = Column(Float, nullable=True)
    llm_latency_ms = Column(Float, nullable=True)
    total_latency_ms = Column(Float, nullable=True)
    estimated_cost_usd = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
_SQLiteBase.metadata.create_all(bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


def _make_client() -> TestClient:
    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app)


def test_health_endpoint_responds() -> None:
    client = _make_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "status" in body
    assert "classifier_model_loaded" in body


def test_submit_retrieve_and_generate_ticket_flow() -> None:
    client = _make_client()

    # 1. Invalid email rejected (422)
    bad = client.post(
        "/tickets",
        json={
            "customer_name": "Alex",
            "customer_email": "not-an-email",
            "subject": "Refund issue",
            "description": "Testing email validation on submit.",
        },
    )
    assert bad.status_code == 422

    # 2. Valid submission (matches Billing domain phrasing cleanly)
    created = client.post(
        "/tickets",
        json={
            "customer_name": "Alex Rivera",
            "customer_email": "alex@example.com",
            "subject": "Payment receipt request",
            "description": "I completed a payment for order ORD-3156, but I have not received a receipt. Could you send me the invoice?",
        },
    )
    assert created.status_code == 201
    ticket = created.json()
    ticket_id = ticket["ticket_id"]
    assert ticket["predicted_category"] == "Billing"
    assert ticket["is_category_uncertain"] is False

    # 3. List tickets
    listed = client.get("/tickets")
    assert listed.status_code == 200
    assert any(t["ticket_id"] == ticket_id for t in listed.json())

    # 4. Get single ticket + 404 for unknown
    fetched = client.get(f"/tickets/{ticket_id}")
    assert fetched.status_code == 200
    assert client.get("/tickets/TKT-NOPE").status_code == 404

    # 5. Generate response with mocked retriever + mocked RAG
    mock_docs = [
        {
            "document_id": "POL-PAY-001",
            "title": "Payments and Billing Policy",
            "category": "Billing",
            "source_reference": "Payments and Billing - Demonstration Knowledge Base",
            "content": "Support should review transaction references before confirming the cause of a duplicate charge.",
            "similarity_score": 0.81,
            "meets_threshold": True,
        }
    ]
    mock_rag = {
        "answer": "Support will review the transaction references before confirming the cause.",
        "category": "Billing",
        "support_status": "supported",
        "citations": ["Payments and Billing - Demonstration Knowledge Base"],
        "requires_human_review": False,
        "refusal_reason": None,
        "llm_latency_ms": 120.5,
        "input_tokens": 100,
        "output_tokens": 25,
        "estimated_cost_usd": None,
    }
    with (
        patch.object(tickets_api, "retrieve_similar_documents", return_value=(mock_docs, 18.2)),
        patch.object(tickets_api, "generate_rag_response", return_value=mock_rag),
    ):
        generated = client.post(f"/tickets/{ticket_id}/generate")

    assert generated.status_code == 200
    gen_body = generated.json()
    assert gen_body["support_status"] == "supported"
    assert gen_body["citations"] == ["Payments and Billing - Demonstration Knowledge Base"]
    assert gen_body["status"] == "Answered"

"""
FastAPI application entry point for the Customer Support Intelligence System.

Run locally with:
    uvicorn app.main:app --reload --port 8000

Interactive Swagger documentation is available at:
    http://localhost:8000/docs
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.api.tickets import router as tickets_router
from app.config import settings
from app.database.connection import engine
from app.schemas.ticket import HealthResponse

app = FastAPI(
    title=settings.app_name,
    description=(
        "Junior-friendly end-to-end GenAI backend combining TF-IDF ticket "
        "classification, Sentence Transformer embeddings, PostgreSQL/pgvector "
        "semantic search, and evidence-gated Gemini RAG responses."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tickets_router)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Check database connectivity, classifier model availability, and API key presence."""
    db_ok = False
    db_error = None
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception as exc:
        db_error = str(exc)

    model_ok = settings.classifier_model_path.exists()
    gemini_configured = bool(
        settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here"
    )

    overall_status = "healthy" if db_ok and model_ok else "degraded"
    return HealthResponse(
        status=overall_status,
        app_name=settings.app_name,
        database_connected=db_ok,
        classifier_model_loaded=model_ok,
        gemini_api_key_configured=gemini_configured,
        details={
            "app_env": settings.app_env,
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model,
            "retrieval_threshold": settings.retrieval_similarity_threshold,
            "database_error": db_error,
        },
    )

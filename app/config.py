"""
Centralized application configuration.

What this module does:
    Loads all configurable settings (database URL, model paths, retrieval
    thresholds, LLM settings, and optional pricing) from environment variables.

Why it is needed:
    Keeping configuration in one file avoids scattering os.getenv() calls across
    the codebase and ensures secrets like GEMINI_API_KEY are never hardcoded.

How it works:
    Uses python-dotenv to read a local `.env` file (if present), then exposes
    values as typed attributes on a simple `Settings` dataclass instance named
    `settings`.

Input:
    Environment variables or a `.env` file in the project root.

Output:
    The module-level `settings` object imported by backend services and scripts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Resolve the project root relative to this file (app/config.py -> project root).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load variables from .env without overriding already-set system env vars.
load_dotenv(PROJECT_ROOT / ".env")


def _get_optional_float(env_name: str) -> float | None:
    """Return a float from an environment variable, or None if unset/blank."""
    raw_value = os.getenv(env_name, "").strip()
    if not raw_value:
        return None
    try:
        return float(raw_value)
    except ValueError:
        return None


def _get_cors_origins() -> list[str]:
    """Parse comma-separated CORS origins from the environment."""
    raw_value = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    )
    return [origin.strip() for origin in raw_value.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    """Simple, immutable container for application settings."""

    # General app metadata
    app_name: str = os.getenv("APP_NAME", "Customer Support Intelligence System")
    app_env: str = os.getenv("APP_ENV", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # Paths
    project_root: Path = PROJECT_ROOT
    tickets_csv_path: Path = PROJECT_ROOT / "data" / "raw" / "support_tickets.csv"
    knowledge_base_path: Path = PROJECT_ROOT / "data" / "knowledge_base" / "policies.json"
    evaluation_questions_path: Path = (
        PROJECT_ROOT / "data" / "evaluation" / "evaluation_questions.json"
    )
    classifier_model_path: Path = PROJECT_ROOT / os.getenv(
        "CLASSIFIER_MODEL_PATH", "models/ticket_classifier.joblib"
    )

    # PostgreSQL + pgvector
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/support_intelligence",
    )

    # Ticket classification
    classifier_confidence_threshold: float = float(
        os.getenv("CLASSIFIER_CONFIDENCE_THRESHOLD", "0.45")
    )

    # Embeddings & semantic retrieval
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    embedding_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "384"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))
    retrieval_similarity_threshold: float = float(
        os.getenv("RETRIEVAL_SIMILARITY_THRESHOLD", "0.40")
    )

    # LLM settings (Google Gemini via google-genai SDK)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-4-hydrogen")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    llm_max_output_tokens: int = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "600"))

    # Optional token pricing (USD per 1M tokens) — None means cost is "Unavailable"
    llm_input_cost_per_1m_tokens: float | None = _get_optional_float(
        "LLM_INPUT_COST_PER_1M_TOKENS"
    )
    llm_output_cost_per_1m_tokens: float | None = _get_optional_float(
        "LLM_OUTPUT_COST_PER_1M_TOKENS"
    )

    # API & frontend connectivity
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    cors_origins: list[str] = field(default_factory=_get_cors_origins)
    backend_url: str = os.getenv("BACKEND_URL", "http://localhost:8000")


# Single shared settings instance imported across the project.
settings = Settings()

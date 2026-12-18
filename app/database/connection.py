"""
Database connection setup using SQLAlchemy for PostgreSQL + pgvector.

What this module does:
    Creates the SQLAlchemy engine, session factory, declarative Base, FastAPI
    session dependency (`get_db`), and pgvector extension helper.

Why it is needed:
    Centralizes database connectivity so API routes, ingestion scripts, and
    evaluation scripts share the same connection logic.

How it works:
    Reads DATABASE_URL from `app.config.settings`. If the URL uses plain
    `postgresql://` and `psycopg2` is not installed while `psycopg` (v3) is,
    it automatically switches the SQLAlchemy driver prefix to
    `postgresql+psycopg://` so both driver versions work out of the box.

Input:
    DATABASE_URL from environment configuration.

Output:
    `engine`, `SessionLocal`, `Base`, `get_db()`, `enable_pgvector()`.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app.config import settings


def _normalize_database_url(url: str) -> str:
    """Use psycopg v3 driver automatically when psycopg2 is not installed."""
    if url.startswith("postgresql://"):
        has_psycopg2 = importlib.util.find_spec("psycopg2") is not None
        has_psycopg3 = importlib.util.find_spec("psycopg") is not None
        if not has_psycopg2 and has_psycopg3:
            return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


DATABASE_URL = _normalize_database_url(settings.database_url)

engine = create_engine(DATABASE_URL, pool_pre_ping=True, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """Yield a database session per FastAPI request and always close it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def enable_pgvector() -> None:
    """Enable the pgvector extension before creating tables with Vector columns."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

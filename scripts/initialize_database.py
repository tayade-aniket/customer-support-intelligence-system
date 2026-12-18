"""
Initialize the PostgreSQL database and enable the pgvector extension.

How to run:
    python scripts/initialize_database.py

Important:
    `enable_pgvector()` MUST run before `Base.metadata.create_all()` so the
    PostgreSQL `vector` column type exists when creating `knowledge_base`.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database.connection import Base, enable_pgvector, engine
from app.database import models  # noqa: F401 — ensures all ORM tables register on Base


def main() -> None:
    try:
        print("Enabling pgvector extension...")
        enable_pgvector()
        print("Creating database tables (tickets, knowledge_base, evaluation_results)...")
        Base.metadata.create_all(bind=engine)
        print("Database initialization completed successfully.")
    except Exception as exc:
        print(f"ERROR: Could not initialize database: {exc}")
        print(
            "\nTroubleshooting tips:\n"
            "  1. Ensure PostgreSQL is running and DATABASE_URL in .env is correct.\n"
            "  2. Ensure the pgvector extension is installed on your PostgreSQL server\n"
            "     (the docker-compose.yml image 'pgvector/pgvector:pg16' includes it)."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()

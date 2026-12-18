"""
Load fictional knowledge-base policies, compute embeddings, and upsert into pgvector.

How to run:
    python scripts/ingest_knowledge_base.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.database.connection import SessionLocal
from app.database.models import KnowledgeDocument
from app.services.embeddings import generate_embeddings


def load_policy_documents(json_path: Path | None = None) -> list[dict]:
    """Read policy records from policies.json."""
    target = Path(json_path or settings.knowledge_base_path)
    if not target.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {target}")
    return json.loads(target.read_text(encoding="utf-8"))


def build_document_text(doc: dict) -> str:
    """Combine title, category, and content so embeddings capture full topic context."""
    return f"{doc['title']}\nCategory: {doc['category']}\n{doc['content']}"


def main() -> None:
    documents = load_policy_documents()
    print(f"Loaded {len(documents)} knowledge-base documents from {settings.knowledge_base_path}")

    texts_to_embed = [build_document_text(doc) for doc in documents]
    print(f"Generating embeddings with '{settings.embedding_model}'...")
    vectors = generate_embeddings(texts_to_embed)

    db = SessionLocal()
    try:
        for doc, vector in zip(documents, vectors):
            existing = db.get(KnowledgeDocument, doc["document_id"])
            if existing is None:
                db.add(
                    KnowledgeDocument(
                        document_id=doc["document_id"],
                        title=doc["title"],
                        category=doc["category"],
                        content=doc["content"],
                        source_reference=doc["source_reference"],
                        is_fictional_demo=bool(doc.get("is_fictional_demo", True)),
                        embedding=vector,
                    )
                )
            else:
                existing.title = doc["title"]
                existing.category = doc["category"]
                existing.content = doc["content"]
                existing.source_reference = doc["source_reference"]
                existing.is_fictional_demo = bool(doc.get("is_fictional_demo", True))
                existing.embedding = vector

        db.commit()
        print(f"Successfully ingested {len(documents)} documents into PostgreSQL (knowledge_base).")
    except Exception as exc:
        db.rollback()
        print(f"ERROR: Failed to ingest knowledge base: {exc}")
        sys.exit(1)
    finally:
        db.close()


if __name__ == "__main__":
    main()

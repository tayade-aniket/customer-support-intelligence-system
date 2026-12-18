"""
Embedding generation service using local Sentence Transformers.

What this module does:
    Converts text strings (customer tickets and knowledge-base documents) into
    normalized numerical vectors suitable for cosine similarity search.

Why it is needed:
    Keyword search misses paraphrases (e.g. "card charged twice" vs "duplicate
    pending authorization"). Dense embeddings capture semantic meaning locally
    on CPU with zero per-token API cost.

How it works:
    Lazily loads `sentence-transformers` model configured by
    `settings.embedding_model` (default: `all-MiniLM-L6-v2`, 384 dimensions)
    and returns L2-normalized Python float lists ready for pgvector storage.

Input:
    One string or a list of strings.

Output:
    List of floats (single embedding) or list of float lists (batch).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.config import settings

# Lazy singleton cache so the model loads only once per running process.
_embedding_model: Any = None


def get_embedding_model(model_name: str | None = None) -> Any:
    """Load and cache the SentenceTransformer model on first use."""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer

        _embedding_model = SentenceTransformer(model_name or settings.embedding_model)
    return _embedding_model


def generate_embedding(text: str) -> list[float]:
    """Generate a normalized embedding vector for a single piece of text."""
    model = get_embedding_model()
    vector = model.encode(text or "", normalize_embeddings=True)
    return [float(x) for x in vector]


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate normalized embedding vectors for a batch of texts."""
    if not texts:
        return []
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True)
    return [[float(x) for x in vec] for vec in vectors]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)

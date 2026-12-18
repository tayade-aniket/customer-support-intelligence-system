"""
Ticket classification service using TF-IDF + Logistic Regression.

What this module does:
    Cleans raw customer ticket text, builds/loads a Scikit-learn classification
    pipeline, and predicts the ticket category along with a model confidence
    score and an uncertainty flag.

Why it is needed:
    Gives support teams instant automatic routing before or alongside semantic
    retrieval, using a fast, explainable traditional ML baseline.

How it works:
    1. `clean_text()` lowercases text, strips emails/URLs, removes extra
       punctuation (keeping alphanumeric characters and numbers like "30" or
       "2FA" that carry domain meaning), and normalizes whitespace.
    2. `build_pipeline()` chains TfidfVectorizer (unigrams + bigrams) with
       LogisticRegression (class_weight="balanced" to handle class imbalance).
    3. `predict_ticket_category()` returns predicted category, top score from
       predict_proba(), top-3 class scores, and `is_uncertain`.

    Important limitation:
        LogisticRegression.predict_proba() outputs are uncalibrated model scores,
        NOT guaranteed real-world probabilities. Treat `confidence` as a rough
        ranking signal, not a calibrated certainty percentage.

Input:
    Ticket subject and description strings.

Output:
    Dictionary with predicted_category, confidence, is_uncertain, and top_scores.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.config import settings

# Cached pipeline loaded lazily so FastAPI starts cleanly even before training.
_loaded_pipeline: Pipeline | None = None
_loaded_path: Path | None = None


def clean_text(text: str) -> str:
    """Clean ticket text while keeping useful numbers and short product terms."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    # Replace punctuation with spaces while keeping letters, digits, and dollar/percent cues.
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def combine_ticket_text(subject: str, description: str) -> str:
    """Combine subject and description into one cleaned text field for classification."""
    return clean_text(f"{subject or ''} {description or ''}")


def build_pipeline() -> Pipeline:
    """Create the baseline TF-IDF + Logistic Regression Scikit-learn pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def save_model(pipeline: Pipeline, model_path: Path | None = None) -> Path:
    """Save a trained pipeline to disk using Joblib."""
    target_path = Path(model_path or settings.classifier_model_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, target_path)
    return target_path


def load_model(model_path: Path | None = None, force_reload: bool = False) -> Pipeline:
    """Load the saved classification pipeline (cached in memory after first load)."""
    global _loaded_pipeline, _loaded_path
    target_path = Path(model_path or settings.classifier_model_path)

    if not force_reload and _loaded_pipeline is not None and _loaded_path == target_path:
        return _loaded_pipeline

    if not target_path.exists():
        raise FileNotFoundError(
            f"Trained classifier model not found at '{target_path}'. "
            "Run 'python scripts/train_classifier.py' first."
        )

    _loaded_pipeline = joblib.load(target_path)
    _loaded_path = target_path
    return _loaded_pipeline


def predict_ticket_category(
    subject: str,
    description: str,
    pipeline: Pipeline | None = None,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """
    Predict a ticket's category and return its top model score and uncertainty flag.

    Returns a dictionary containing:
        - predicted_category (str)
        - confidence (float): uncalibrated top score from predict_proba()
        - is_uncertain (bool): True when confidence < threshold
        - uncertainty_note (str | None)
        - top_scores (list[dict]): top 3 candidate categories and scores
    """
    model = pipeline if pipeline is not None else load_model()
    threshold = (
        settings.classifier_confidence_threshold
        if confidence_threshold is None
        else confidence_threshold
    )

    combined = combine_ticket_text(subject, description)
    if not combined:
        return {
            "predicted_category": "General Inquiry",
            "confidence": 0.0,
            "is_uncertain": True,
            "uncertainty_note": "Ticket text was empty after cleaning.",
            "top_scores": [],
        }

    probabilities = model.predict_proba([combined])[0]
    classes = list(model.classes_)

    scored_classes = sorted(
        zip(classes, probabilities),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    best_category, best_score = scored_classes[0]
    best_score_float = round(float(best_score), 4)
    is_uncertain = best_score_float < threshold

    return {
        "predicted_category": str(best_category),
        "confidence": best_score_float,
        "is_uncertain": is_uncertain,
        "uncertainty_note": (
            f"Model score ({best_score_float:.2f}) is below threshold ({threshold:.2f}); "
            "treat this prediction as uncertain."
            if is_uncertain
            else None
        ),
        "top_scores": [
            {"category": str(cat), "score": round(float(score), 4)}
            for cat, score in scored_classes[:3]
        ],
    }

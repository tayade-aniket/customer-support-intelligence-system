"""Unit tests for text preprocessing and TF-IDF + Logistic Regression classifier."""

from __future__ import annotations

from app.services.classifier import (
    build_pipeline,
    clean_text,
    combine_ticket_text,
    load_model,
    predict_ticket_category,
)


def test_clean_text_removes_urls_emails_and_extra_punctuation() -> None:
    raw = "Hi! Contact me at user@example.com or https://example.com/order #123!!"
    cleaned = clean_text(raw)
    assert "user@example.com" not in cleaned
    assert "https://" not in cleaned
    assert "123" in cleaned
    assert cleaned == cleaned.lower()


def test_combine_ticket_text_handles_empty_values() -> None:
    assert combine_ticket_text("", "") == ""
    assert combine_ticket_text("Billing", "Charged twice") == "billing charged twice"


def test_saved_classifier_predicts_expected_category() -> None:
    model = load_model()
    result = predict_ticket_category(
        subject="Charged twice on my credit card",
        description="My statement shows two identical pending charges for my order.",
        pipeline=model,
    )
    assert result["predicted_category"] == "Billing"
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["top_scores"]) == 3


def test_uncertainty_flag_triggers_when_threshold_is_high() -> None:
    model = load_model()
    result = predict_ticket_category(
        subject="Question",
        description="Just checking something briefly.",
        pipeline=model,
        confidence_threshold=0.99,
    )
    assert result["is_uncertain"] is True
    assert result["uncertainty_note"] is not None


def test_empty_ticket_returns_uncertain_general_inquiry() -> None:
    pipeline = build_pipeline()
    result = predict_ticket_category("!!!", "   ", pipeline=pipeline)
    assert result["predicted_category"] == "General Inquiry"
    assert result["is_uncertain"] is True

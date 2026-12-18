"""
Train and evaluate the baseline ticket classification model.

What this script does:
    1. Loads data/raw/support_tickets.csv using Pandas.
    2. Checks for missing values and prints basic dataset statistics.
    3. Cleans subject + description text and writes a processed copy to
       data/processed/support_tickets_cleaned.csv.
    4. Splits the data into stratified train (80%) and test (20%) sets BEFORE
       fitting TF-IDF (preventing data leakage).
    5. Trains the TF-IDF + Logistic Regression pipeline.
    6. Evaluates Accuracy, weighted/macro Precision, Recall, F1-score, and
       Confusion Matrix on the held-out test set.
    7. Saves the trained pipeline (models/ticket_classifier.joblib), metrics
       JSON (models/classifier_metrics.json), and EDA/evaluation charts in
       screenshots/.

How to run:
    python scripts/train_classifier.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Ensure project root is importable when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.services.classifier import build_pipeline, combine_ticket_text, save_model

RANDOM_STATE = 42
TEST_SIZE = 0.20

PROCESSED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "support_tickets_cleaned.csv"
METRICS_JSON_PATH = PROJECT_ROOT / "models" / "classifier_metrics.json"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"


def _save_eda_and_eval_charts(
    df: pd.DataFrame,
    cm: list[list[int]],
    labels: list[str],
) -> None:
    """Save clean dark-themed EDA and confusion matrix plots for documentation."""
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B1020",
            "axes.facecolor": "#172033",
            "axes.edgecolor": "#334155",
            "text.color": "#F8FAFC",
            "axes.labelcolor": "#F8FAFC",
            "xtick.color": "#94A3B8",
            "ytick.color": "#94A3B8",
        }
    )

    # 1. Category distribution chart
    fig, ax = plt.subplots(figsize=(10, 5))
    counts = df["category"].value_counts().sort_values(ascending=True)
    ax.barh(counts.index, counts.values, color="#8B5CF6", edgecolor="none")
    ax.set_title("Synthetic Ticket Dataset — Category Distribution (n=700)", fontsize=13, pad=12)
    ax.set_xlabel("Number of Tickets")
    for i, val in enumerate(counts.values):
        ax.text(val + 2, i, str(val), va="center", color="#F8FAFC", fontsize=9)
    fig.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "eda_category_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Priority distribution chart
    fig, ax = plt.subplots(figsize=(7, 4.5))
    priority_order = ["Low", "Medium", "High"]
    p_counts = df["priority"].value_counts().reindex(priority_order, fill_value=0)
    colors = ["#06B6D4", "#8B5CF6", "#EF4444"]
    ax.bar(p_counts.index, p_counts.values, color=colors, width=0.55)
    ax.set_title("Synthetic Ticket Dataset — Priority Distribution", fontsize=13, pad=12)
    ax.set_ylabel("Number of Tickets")
    for i, val in enumerate(p_counts.values):
        ax.text(i, val + 5, str(val), ha="center", color="#F8FAFC", fontsize=10)
    fig.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "eda_priority_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Confusion matrix heatmap
    short_labels = [lbl.replace(" and ", " &\n").replace(" ", "\n", 1) for lbl in labels]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=short_labels,
        yticklabels=short_labels,
        cbar=True,
        ax=ax,
    )
    ax.set_title("Ticket Classifier — Confusion Matrix (Test Set, n=140)", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")
    fig.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "classifier_confusion_matrix.png", dpi=150)
    plt.close(fig)


def main() -> None:
    print(f"Loading dataset from: {settings.tickets_csv_path}")
    df = pd.read_csv(settings.tickets_csv_path)

    print(f"Dataset shape: {df.shape}")
    print(f"Missing values per column:\n{df.isna().sum().to_dict()}")

    # Fill any hypothetical missing text safely and combine subject + description.
    df["subject"] = df["subject"].fillna("")
    df["description"] = df["description"].fillna("")
    df["clean_text"] = [
        combine_ticket_text(subj, desc)
        for subj, desc in zip(df["subject"], df["description"])
    ]

    # Save processed dataset for inspection and EDA.
    PROCESSED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_CSV_PATH, index=False, encoding="utf-8")

    # Split BEFORE fitting TF-IDF to prevent data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["category"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["category"],
    )

    # Check template repetition / exact cleaned-text overlap between train and test.
    duplicate_rows = int(df.duplicated().sum())
    unique_subjects = int(df["subject"].nunique())
    unique_descriptions = int(df["description"].nunique())
    exact_overlap_count = int(sum(text in set(X_train) for text in X_test))
    print(
        f"Duplicate rows: {duplicate_rows} | Unique subjects: {unique_subjects} | "
        f"Unique descriptions: {unique_descriptions} | "
        f"Exact clean_text overlap (test in train): {exact_overlap_count}/{len(X_test)}"
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    labels = sorted(df["category"].unique())

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()
    per_class = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)

    # Identify misclassified test examples for honest failure-case analysis.
    misclassified = []
    test_indices = X_test.index.tolist()
    for idx, actual, predicted in zip(test_indices, y_test, y_pred):
        if actual != predicted:
            misclassified.append(
                {
                    "ticket_id": str(df.loc[idx, "ticket_id"]),
                    "subject": str(df.loc[idx, "subject"]),
                    "actual": str(actual),
                    "predicted": str(predicted),
                }
            )

    model_path = save_model(pipeline)
    metrics_payload = {
        "model_type": "TfidfVectorizer(ngram_range=(1,2)) + LogisticRegression(class_weight='balanced')",
        "dataset_path": str(settings.tickets_csv_path.relative_to(PROJECT_ROOT)),
        "is_synthetic_data": True,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "duplicate_rows": duplicate_rows,
        "unique_subjects": unique_subjects,
        "unique_descriptions": unique_descriptions,
        "exact_clean_text_overlap_test_in_train": exact_overlap_count,
        "random_state": RANDOM_STATE,
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision_weighted, 4),
        "recall_weighted": round(recall_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "f1_macro": round(f1_macro, 4),
        "labels": labels,
        "confusion_matrix": cm,
        "per_class_report": per_class,
        "misclassified_examples": misclassified[:10],
        "confidence_limitation": (
            "LogisticRegression.predict_proba() scores are uncalibrated and should "
            "not be interpreted as guaranteed real-world probabilities."
        ),
    }

    METRICS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    _save_eda_and_eval_charts(df, cm, labels)

    print("\n--- Classification Results (Held-out Test Set) ---")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Precision (wt):     {precision_weighted:.4f}")
    print(f"Recall (wt):        {recall_weighted:.4f}")
    print(f"F1-score (wt):      {f1_weighted:.4f}")
    print(f"F1-score (macro):   {f1_macro:.4f}")
    print(f"Misclassified:      {len(misclassified)} / {len(X_test)}")
    print(f"Saved model:        {model_path}")
    print(f"Saved metrics JSON: {METRICS_JSON_PATH}")
    print(f"Saved charts to:    {SCREENSHOTS_DIR}")


if __name__ == "__main__":
    main()

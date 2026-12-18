# Customer Support Intelligence System — Starter Dataset

All data in this package is synthetic and created for learning and portfolio demonstration. It is not real customer data and the policy text is fictional.

## Files

- `support_tickets.csv`: 700 synthetic tickets across 7 categories (100 per category).
- `policies.json`: 8 fictional knowledge-base documents.
- `evaluation_questions.json`: 10 starter retrieval/answer behavior test cases.

## CSV columns

| Column | Meaning |
|---|---|
| ticket_id | Unique synthetic ticket identifier |
| subject | Short ticket title |
| description | Customer's issue text |
| category | Target label for classification |
| priority | Synthetic priority label |
| expected_status | Synthetic example status |

## Suggested first steps

1. Load `support_tickets.csv` with Pandas.
2. Inspect missing values and duplicate records.
3. Plot category and priority distributions.
4. Use `subject` + `description` as the input text and `category` as the target.
5. Create a stratified train/test split with a fixed random state.
6. Train a TF-IDF + Logistic Regression baseline.
7. Evaluate using precision, recall, F1-score, and a confusion matrix.
8. Load `policies.json` into PostgreSQL/pgvector for retrieval.
9. Use `evaluation_questions.json` to begin testing retrieval and refusal behavior.

## Important limitations

- The ticket data is synthetic and template-based. It is suitable for building the pipeline, not for claiming real-world model performance.
- The category counts are balanced by design.
- The evaluation file is a small starter set. Expand it with manually reviewed questions before reporting robust RAG metrics.
- Similarity scores are not proof that a retrieved document supports an answer.
- All policies are fictional examples. Replace them with authorized policy content before any real-world use.

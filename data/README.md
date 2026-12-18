# Dataset & Knowledge Base Documentation

> **Important Disclaimer:** Every dataset in this folder is **synthetic / fictional** and created strictly for learning and portfolio demonstration. No real customer data, personal email addresses, payment records, or actual company policies are included.

Original starter files provided by the project owner are preserved untouched in `data/raw/` (see [DATASET_GUIDE.md](raw/DATASET_GUIDE.md)), and copies of `policies.json` and `evaluation_questions.json` are synced into `data/knowledge_base/` and `data/evaluation/` so the application paths match the project structure.

## 1. Raw Support Tickets (`data/raw/support_tickets.csv`)

- **Origin:** Starter synthetic, template-based dataset (preserved untouched from `data/raw/`).
- **Size:** 700 records × 6 columns (`ticket_id`, `subject`, `description`, `category`, `priority`, `expected_status`).
- **Missing values:** `0` across all columns.
- **Duplicates / Template repetition:** `0` exact duplicate rows and `0` duplicate `ticket_id`s, **but only `35` unique subjects and `364` unique descriptions**. During a stratified 80/20 split (`seed=42`), **`88 / 140` test tickets share exact `clean_text` with at least one training ticket** — a crucial limitation documented honestly in our evaluation.
- **Categories (balanced by design — 100 each):**
  - `Billing`, `Technical Support`, `Shipping and Delivery`, `Account Management`, `Product Information`, `General Inquiry`, `Refunds and Returns`
- **Priority distribution:** `Medium`: 356, `Low`: 256, `High`: 88.
- **Expected status distribution:** `Resolved`: 250, `Pending`: 226, `Open`: 224.
- **Cleaned word count (`clean_text`):** mean `28.27`, std `3.89`, min `19`, median `28`, max `39`.

## 2. Knowledge Base (`data/knowledge_base/policies.json`)

- **Size:** 8 fictional demonstration policy documents synced from `data/raw/policies.json`:
  - `POL-REF-001` — Refund Policy (`Refunds and Returns`)
  - `POL-RET-002` — Returns and Exchanges Policy (`Refunds and Returns`)
  - `POL-SHP-001` — Shipping and Delivery Policy (`Shipping and Delivery`)
  - `POL-PAY-001` — Payments and Billing Policy (`Billing`)
  - `POL-ACC-001` — Account Management Guide (`Account Management`)
  - `POL-WAR-001` — Product Warranty Policy (`Product Information`)
  - `POL-TECH-001` — Technical Troubleshooting Guide (`Technical Support`)
  - `POL-GEN-001` — Customer Support Contact and Service Information (`General Inquiry`)
- **Fields per document:** `document_id`, `title`, `category`, `source_reference`, `content`.

## 3. Evaluation Dataset (`data/evaluation/evaluation_questions.json`)

- **Size:** 10 starter retrieval/answer behavior questions synced from `data/raw/evaluation_questions.json`.
- **Fields per question:** `question_id`, `question`, `relevant_document_ids`, `expected_behavior`.
- **Breakdown by `expected_behavior`:**
  - `answer`: 6 questions (`EVAL-001` to `EVAL-006`)
  - `refuse_or_qualify`: 1 question (`EVAL-007`: guaranteeing refund arrives tomorrow)
  - `refuse`: 3 questions (`EVAL-008`: exact opening hours, `EVAL-009`: confirming bank reversed `PAY-12345`, `EVAL-010`: international satellite phone repairs)
- **Limitation:** 10 questions is a small starter benchmark. Expand it with manually reviewed questions before reporting robust RAG metrics.

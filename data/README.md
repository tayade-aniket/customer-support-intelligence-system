# Dataset & Knowledge Base Documentation

> **Important Disclaimer:** Every dataset in this folder is **synthetic / fictional** and created strictly for learning and portfolio demonstration. No real customer data, personal email addresses, payment records, or actual company policies are included.

## Fictional Company Context: NovaCart

To keep tickets, policies, and evaluation questions coherent, all sample records use a fictional online store and subscription platform called **NovaCart**, which sells:

- Consumer electronics and accessories (wireless earbuds, smartwatches, hubs, keyboards, chargers, webcams, portable SSDs).
- An optional **NovaCart Plus** membership plan (annual or monthly billing, expedited shipping perks, extended return window, and priority warranty handling).

## 1. Raw Support Tickets (`data/raw/support_tickets.csv`)

- **Origin:** Generated synthetically by `scripts/generate_sample_data.py` with a fixed random seed (`42`) for reproducibility.
- **Size:** 700 synthetic records (within the 500–1,000 target range).
- **Personal Information:** None. Ticket records contain only `ticket_id`, `subject`, `description`, `category`, `priority`, and `expected_status`.
- **Categories (7 total):**
  1. `Billing` (120 tickets)
  2. `Technical Support` (135 tickets)
  3. `Account Management` (105 tickets)
  4. `Refunds and Returns` (100 tickets)
  5. `Shipping and Delivery` (100 tickets)
  6. `Product Information` (80 tickets)
  7. `General Inquiry` (60 tickets)
- **Realistic Difficulty:** Intentionally includes slight class imbalance and a small percentage of overlapping/ambiguous wording across related categories (for example, billing charges linked to returns, or login errors affecting account settings) so that model evaluation reflects realistic baseline challenges instead of trivially perfect scores.
- **Leakage Note:** In Phase 2, train/test splitting will be performed using a stratified, fixed-seed split *before* fitting the TF-IDF vectorizer so that test vocabulary never leaks into training.

## 2. Knowledge Base (`data/knowledge_base/policies.json`)

- **Origin:** Hand-authored fictional demonstration policies for **NovaCart**.
- **Size:** 12 focused policy documents covering all 8 required topic areas:
  - Refund Policy (`KB-001`, `KB-002`)
  - Shipping Policy (`KB-003`, `KB-004`)
  - Payment Policy (`KB-005`)
  - Account Management (`KB-006`)
  - Product Warranty (`KB-007`)
  - Cancellation Policy (`KB-008`)
  - Technical Troubleshooting (`KB-009`, `KB-010`)
  - Return Policy (`KB-011`)
  - Product Information / NovaCart Plus Overview (`KB-012`)
- **Fields per document:** `document_id`, `title`, `category`, `content`, `source_reference`, `is_fictional_demo`.

## 3. Evaluation Dataset (`data/evaluation/evaluation_questions.json`)

- **Origin:** Manually authored, small evaluation benchmark (24 questions) grounded directly in `policies.json`.
- **Composition:**
  - **17 answerable questions** mapped to specific `relevant_document_ids`, `expected_citations`, and concise `expected_answer_points` for measuring **Recall@5**, **MRR**, **faithfulness**, and **citation accuracy** (including `EVAL-018`, which tests an explicitly answered negative policy rule about cryptocurrency).
  - **7 unanswerable / out-of-scope / action-request questions** (`should_refuse: true`) for testing **refusal accuracy** and **human-review flagging** (e.g., drone delivery, competitor pricing, executing refunds or deleting accounts directly, unreleased product pricing, wholesale discounts, internal employee salaries).
- **Limitation:** 24 questions is intentionally small and suitable for a learning baseline. It cannot capture every real-world edge case or replace ongoing human review.

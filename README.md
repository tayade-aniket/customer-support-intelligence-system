# Customer Support Intelligence System

An end-to-end applied GenAI portfolio project built with clean, beginner-friendly Python: **Scikit-learn** ticket classification, **Sentence Transformers** embeddings, **PostgreSQL + pgvector** semantic search, **Google Gemini** Retrieval-Augmented Generation (RAG), **FastAPI** backend, **Streamlit** SaaS dashboard, and transparent **evaluation & testing**.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--learn-TF--IDF%20%2B%20LogReg-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-15%20passed-10B981?logo=pytest&logoColor=white)

> **Repository:** Replace `<your-username>` with your GitHub handle.  
> **Live Demo:** *Not deployed yet — see [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step cloud setup.*

---

## 2. Project Overview

Customer support teams handle hundreds of repetitive questions every day across billing, shipping, returns, technical issues, and accounts. Simply forwarding a ticket to a generic LLM API risks hallucinated policies, wrong deadlines, and zero auditability.

This application implements a complete, understandable support workflow:

1. Accepts a customer ticket and stores it in PostgreSQL.
2. Cleans the text and predicts its category using a traditional ML classifier (`TF-IDF + Logistic Regression`).
3. Embeds the question with `all-MiniLM-L6-v2` and retrieves the top 5 matching policy documents from `pgvector`.
4. Refuses to answer **without calling the LLM** when retrieved similarity is below a configurable threshold.
5. Sends grounded policy context to Google Gemini (`google-genai` SDK) to produce structured JSON validated by Pydantic.
6. Verifies citations against retrieved `source_reference` IDs and flags weak, erroneous, or action-request tickets for human review.
7. Tracks latency, optional token-based cost estimates, and evaluation metrics (`Recall@5`, `MRR`, refusal accuracy).

---

## 3. Problem Statement

Support agents spend significant time reading tickets, categorizing issues, searching internal policies, and drafting consistent replies. This project explores how combining **traditional ML classification**, **semantic retrieval**, and **evidence-gated LLM generation** can assist support teams while being honest about when the AI lacks enough evidence to answer safely.

---

## 4. Key Features (Implemented)

- **Ticket Submission & Storage:** FastAPI endpoint (`POST /tickets`) with Pydantic validation and PostgreSQL persistence.
- **ML Ticket Classification:** Scikit-learn `TF-IDF + Logistic Regression` pipeline saved with Joblib, reporting predicted category, uncalibrated score, and uncertainty flag.
- **Fictional Knowledge Base:** 8 demonstration policy documents (`POL-REF-001` through `POL-GEN-001`) covering Refund, Returns & Exchanges, Shipping & Delivery, Payments & Billing, Account Management, Product Warranty, Technical Troubleshooting, and General Support Contact.
- **Semantic Search (`pgvector`):** Local `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim) embeddings stored in PostgreSQL with cosine-distance top-5 retrieval.
- **Evidence-Gated RAG:** Strict grounding prompt, Pydantic-validated JSON output via `google-genai` Interactions API, citation sanitization, and standardized refusal message.
- **Human-Review Indicator:** Flags tickets automatically on classifier uncertainty, low retrieval similarity, LLM errors, missing citations, or direct-action requests.
- **5-Page Streamlit UI:** Dark SaaS-themed Dashboard, Submit Ticket, Ticket History, Knowledge Base, and Evaluation pages with Plotly charts.
- **Evaluation & Testing:** Reproducible scripts measuring real classification metrics, Recall@5, MRR, retrieval-gate refusal accuracy, latency, and a 15-test Pytest suite with zero API-key requirement.

---

## 5. Application Screenshots & Generated Charts

### EDA & Classification Charts (Generated from Actual Runs)

- **Category Distribution:** ![Category Distribution](screenshots/eda_category_distribution.png)
- **Priority Distribution:** ![Priority Distribution](screenshots/eda_priority_distribution.png)
- **Classifier Confusion Matrix:** ![Confusion Matrix](screenshots/classifier_confusion_matrix.png)

### Live UI Screenshots (Placeholders — Capture After Starting PostgreSQL + Backend + Streamlit)

- `screenshots/ui_dashboard.png` — *Dashboard page (pending local DB capture)*
- `screenshots/ui_submit_ticket.png` — *Ticket submission & generated response with citations (pending local DB capture)*
- `screenshots/ui_ticket_history.png` — *Ticket history page (pending local DB capture)*
- `screenshots/ui_knowledge_base.png` — *Knowledge base search & filter (pending local DB capture)*
- `screenshots/ui_evaluation.png` — *Evaluation dashboard (pending local DB capture)*

---

## 6. Technology Stack

| Technology | Role | Why Chosen |
|---|---|---|
| Python 3.12+ | Core language | Clean ecosystem for ML, APIs, and dashboards |
| Pandas & NumPy | Data prep & EDA | Standard tabular analysis tools |
| Scikit-learn & Joblib | Ticket classification | Fast, interpretable baseline with no GPU needed |
| Sentence Transformers | Embeddings (`all-MiniLM-L6-v2`) | Free local CPU embeddings (384-dim) |
| PostgreSQL + pgvector | Storage & vector search | Combines relational tables and vector similarity in one DB |
| Google Gemini (`google-genai`) | RAG text generation | Single provider with straightforward JSON schema support |
| FastAPI + Pydantic | REST backend & validation | Type-safe APIs and automatic `/docs` Swagger UI |
| Streamlit + Plotly | Frontend & charts | Polished dark SaaS dashboard without a separate JS codebase |
| Pytest & httpx | Automated testing | Fast mocked unit & API tests without paid API keys |

No agent frameworks (LangChain/LangGraph/CrewAI), Redis, Kafka, Celery, or React were added, keeping the codebase easy to read and explain.

---

## 7. System Architecture

```mermaid
flowchart LR
    Data["Synthetic Tickets CSV\n(n=700)"] --> Clean["Text Cleaning\n& Stratified Split"]
    Clean --> ML["TF-IDF + LogReg\n(ticket_classifier.joblib)"]
    KB["Fictional Policies JSON\n(8 Docs: POL-*)"] --> Emb["Sentence Transformers\n(all-MiniLM-L6-v2)"]
    Emb --> PG["PostgreSQL + pgvector\n(Tickets, KB, Evals)"]

    User["Streamlit UI\n(5 Pages)"] --> API["FastAPI Backend"]
    API --> ML
    API --> Emb
    Emb --> PG
    PG --> Ret["Top-5 Cosine Retrieval\n+ Threshold Gate"]
    Ret -->|Score >= threshold| LLM["Gemini API\n(Structured JSON + Citations)"]
    Ret -->|Score < threshold| Refuse["Safe Refusal +\nHuman Review Flag"]
    LLM --> San["Citation Filter &\nPydantic Validation"]
    San --> PG
    Refuse --> PG
    PG --> User
```

---

## 8. Project Structure

```text
customer/
├── app/
│   ├── config.py                    # Centralized .env configuration
│   ├── main.py                      # FastAPI entry point, CORS, /health
│   ├── api/tickets.py               # REST endpoints (/tickets, /knowledge-base, /evaluation, /dashboard-stats)
│   ├── database/connection.py       # SQLAlchemy engine (psycopg v3/v2 compatible) + enable_pgvector()
│   ├── database/models.py           # Ticket, KnowledgeDocument, EvaluationResult ORM models
│   ├── schemas/ticket.py            # Pydantic request/response schemas
│   └── services/
│       ├── classifier.py            # Text cleaning + TF-IDF/LogReg pipeline
│       ├── embeddings.py            # Sentence Transformers wrapper + cosine similarity
│       ├── retriever.py             # pgvector cosine-distance retrieval + threshold check
│       ├── rag.py                   # Prompting, Gemini Interactions API, JSON validation, citation filter
│       └── evaluation.py            # Recall@5, MRR, lexical faithfulness, citation/refusal accuracy
├── frontend/
│   ├── ui_helpers.py                # Shared dark SaaS theme & FastAPI client helpers
│   ├── streamlit_app.py             # Landing page & live health check
│   └── pages/
│       ├── 1_Dashboard.py
│       ├── 2_Submit_Ticket.py
│       ├── 3_Ticket_History.py
│       ├── 4_Knowledge_Base.py
│       └── 5_Evaluation.py
├── data/
│   ├── README.md                    # Synthetic data & fictional-brand disclaimers
│   ├── raw/support_tickets.csv      # 700 synthetic tickets
│   ├── processed/                   # Cleaned CSV written by train_classifier.py
│   ├── knowledge_base/policies.json # 8 fictional demo policies (synced from data/raw/)
│   └── evaluation/evaluation_questions.json # 10 starter eval questions (synced from data/raw/)
├── models/                          # ticket_classifier.joblib + classifier_metrics.json (gitignored)
├── notebooks/01_ticket_analysis.ipynb
├── reports/                         # evaluation_report.json & .csv (gitignored)
├── scripts/
│   ├── generate_sample_data.py
│   ├── train_classifier.py
│   ├── initialize_database.py
│   ├── ingest_knowledge_base.py
│   └── run_evaluation.py
├── tests/
│   ├── test_classifier.py
│   ├── test_retriever.py
│   ├── test_rag.py
│   └── test_api.py
├── screenshots/                     # EDA & confusion matrix charts
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── DEPLOYMENT.md
└── LICENSE
```

---

## 9. Dataset and Exploratory Data Analysis

- **Source:** **Synthetic**, template-based starter dataset provided in `data/raw/` (see [data/raw/DATASET_GUIDE.md](data/raw/DATASET_GUIDE.md)). Contains zero real customer data or PII.
- **Size:** 700 tickets (`ticket_id`, `subject`, `description`, `category`, `priority`, `expected_status`).
- **Missing values & duplicates:** `0` missing values, `0` exact duplicate rows, `0` duplicate `ticket_id`s.
- **Template repetition check (important!):** Only **`35` unique subjects** and **`364` unique descriptions** exist across the 700 tickets. During the stratified 80/20 split (`random_state=42`), **`88 / 140` test tickets share exact `clean_text` with at least one training ticket**.
- **Cleaned word count (`clean_text`):** mean `28.27`, std `3.89`, min `19`, median `28`, max `39` words.
- **Category distribution (balanced by design — 100 per category):**
  - `Billing`: 100 (14.3%)
  - `Technical Support`: 100 (14.3%)
  - `Shipping and Delivery`: 100 (14.3%)
  - `Account Management`: 100 (14.3%)
  - `Product Information`: 100 (14.3%)
  - `General Inquiry`: 100 (14.3%)
  - `Refunds and Returns`: 100 (14.3%)
- **Priority distribution:** `Medium`: 356, `Low`: 256, `High`: 88.
- **Expected status distribution:** `Resolved`: 250, `Pending`: 226, `Open`: 224.
- **Preprocessing:** Lowercasing, URL/email removal, punctuation normalization (preserving numbers like `30`, `25`, `75`), and whitespace collapsing.
- **Train/Test split:** Stratified 80/20 split (`560` train / `140` test, `random_state=42`) performed **before** fitting `TfidfVectorizer` to prevent vocabulary leakage.

---

## 10. Machine Learning Implementation

- **Pipeline:** `TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True)` → `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`.
- **Why chosen:** Simple, fast, interpretable, works well on short text, and uses `class_weight="balanced"` to avoid ignoring smaller categories like `General Inquiry`.
- **Actual held-out test-set results (`models/classifier_metrics.json`, n=140):**
  - **Accuracy:** `1.0000`
  - **Precision (weighted):** `1.0000`
  - **Recall (weighted):** `1.0000`
  - **F1-score (weighted / macro):** `1.0000` / `1.0000`
  - **Misclassified:** `0 / 140`
- **Honest limitation:** This `1.0000` score reflects template repetition (`35` unique subjects, `88/140` exact `clean_text` overlap between test and train) rather than expected accuracy on messy real-world tickets. For example, an out-of-template billing phrasing (*"Charged twice on my credit card..."*) still predicted `Billing`, but with an uncalibrated score of **`0.3577`** (flagged as uncertain below `0.45`). `LogisticRegression.predict_proba()` outputs **uncalibrated model scores**, not true probabilities.

---

## 11. Embeddings and Semantic Retrieval

- **Model:** `all-MiniLM-L6-v2` (384 dimensions, normalized embeddings, runs locally on CPU).
- **Storage:** Each document combines `title + category + content` and is stored in PostgreSQL `knowledge_base.embedding` using pgvector's `Vector(384)`.
- **Search:** `KnowledgeDocument.embedding.cosine_distance(query_vector)` returns the top 5 closest documents, converting distance to similarity via `1.0 - distance`.
- **Metrics explained:**
  - **Recall@5:** `1.0` if at least one expected relevant doc appears in the top 5 results, averaged over answerable questions (e.g., 19/19 = `1.0000`).
  - **MRR (Mean Reciprocal Rank):** averages `1 / rank` of the first relevant doc. If doc A ranks #1 (`1/1 = 1.0`) and doc B ranks #4 (`1/4 = 0.25`), MRR = `(1.0 + 0.25) / 2 = 0.625`.

---

## 12. RAG Implementation

Workflow: `Customer Question → Query Embedding → Top-5 Retrieval → Similarity Threshold Gate → Grounded Context Prompt → Gemini Interactions API → Pydantic JSON Validation → Citation Sanitization → Response / Human Review`.

**Example structured JSON returned by the RAG service:**

```json
{
  "answer": "Customers may request a refund within 30 calendar days of delivery for eligible purchases. Items must be unused and returned in original packaging unless damaged or incorrect.",
  "category": "Refunds and Returns",
  "support_status": "supported",
  "citations": ["Refund Policy - Demonstration Knowledge Base"],
  "requires_human_review": false,
  "refusal_reason": null
}
```

When retrieval fails the similarity threshold, the system skips the LLM entirely and returns:

> *"I couldn't find enough reliable information in the available knowledge base to answer this question confidently. Please contact a human support representative."*

---

## 13. Hallucination Prevention and Reliability

- **Pre-LLM threshold gate:** Questions whose top cosine similarity falls below `RETRIEVAL_SIMILARITY_THRESHOLD` (default `0.40`) are refused immediately.
- **Strict system prompt:** Forbids inventing policies, prices, deadlines, or guarantees, and forbids claiming that refunds, cancellations, or account deletions were completed.
- **Citation sanitization:** Any `source_reference` not actually present in the retrieved documents is stripped before returning the response.
- **Human-review flag:** Enabled when classifier score is uncertain, retrieval similarity is low, the LLM errors or returns invalid JSON, no valid citation is attached, or the customer requests a direct account/order action.
- **Key limitation:** As our real evaluation below shows, **a similarity threshold alone does not prove factual correctness or stop out-of-scope questions**. Citations alone also do not guarantee every sentence in the answer is faithful to the cited text.

---

## 14. Evaluation Methodology & Actual Results

Run `python scripts/run_evaluation.py` (uses live `pgvector` when PostgreSQL is populated; ran in `offline_embeddings_cosine_retrieval_gate_only` mode here because PostgreSQL is not installed locally).

| Metric | Actual Measured Result | Mode / Notes |
|---|---|---|
| Classification Accuracy | `1.0000` | Synthetic test set (`n=140`) — optimistic |
| Classification F1 (wt / macro) | `1.0000` / `1.0000` | Synthetic test set (`n=140`) |
| **Recall@5** | **`1.0000`** | `9` questions with mapped `relevant_document_ids` |
| **MRR** | **`0.9259`** | Real `all-MiniLM-L6-v2` cosine ranking (`8/9` at rank #1) |
| **Refusal Accuracy (gate only)** | **`0.6000`** | Threshold `0.40` alone, **without LLM** (`6/10` correct) |
| Faithfulness | `Unavailable` | Run `scripts/run_evaluation.py --with-llm` with `GEMINI_API_KEY` |
| Citation Accuracy | `Unavailable` | Run `scripts/run_evaluation.py --with-llm` with `GEMINI_API_KEY` |
| Avg Retrieval Latency | **`136.34 ms`** | Local CPU embedding + cosine ranking (`n=10`) |
| Estimated Cost / Query | `Unavailable` | No live LLM calls made; pricing env vars intentionally blank |

---

## 15. Observed Failure Case Analysis

Real observations from `reports/evaluation_report.json`:

| Case | Question | What Happened | Why & How to Improve |
|---|---|---|---|
| **False refusal + rank #3 (`RR = 0.3333`)** | `EVAL-003`: *"I received a damaged product. How should I report it?"* | `POL-WAR-001` (Warranty) ranked #1 at **`0.3760`** (< `0.40`); expected `POL-RET-002` / `POL-REF-001` appeared at rank #3. | *"Damaged product"* matched warranty phrasing closely. Lowering threshold slightly or expanding examples improves recall at rank #1. |
| **Refusal-vs-qualify overlap** | `EVAL-007`: *"Can support guarantee that my refund will arrive tomorrow?"* | `POL-REF-001` ranked #1 at **`0.5842`** (> `0.40`), so threshold gate passed it. | The policy IS relevant, so the LLM grounding prompt must explain processing depends on the payment provider and refuse to guarantee tomorrow's arrival. |
| **Unconfirmed transaction request** | `EVAL-009`: *"Can you confirm that my bank has reversed transaction PAY-12345?"* | `POL-PAY-001` ranked #1 at **`0.4209`** (> `0.40`). | Policy explicitly forbids claiming reversals without confirmation — requires the LLM prompt + human-review flag (`action_requires_human`). |
| **False accept (out-of-scope)** | `EVAL-010`: *"What is the company's policy for international satellite phone repairs?"* | `POL-WAR-001` scored **`0.4187`** (> `0.40`) despite no matching policy. | The word *"repairs"* overlaps with warranty wording, proving similarity thresholds alone cannot block every out-of-scope question. |

---

## 16. API Documentation

Interactive Swagger UI is available at `http://localhost:8000/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Check DB connection, classifier file, and Gemini API key presence |
| `POST` | `/tickets` | Validate, classify, and store a new support ticket |
| `GET` | `/tickets` | List ticket history (optional `category`, `requires_human_review`, `limit`) |
| `GET` | `/tickets/{ticket_id}` | Retrieve one ticket by ID (`404` if missing) |
| `POST` | `/tickets/{ticket_id}/generate` | Retrieve top 5 docs from pgvector & generate grounded RAG response |
| `GET` | `/knowledge-base` | Retrieve/filter fictional policy documents |
| `GET` | `/evaluation` | Retrieve saved JSON evaluation reports & DB metrics |
| `GET` | `/dashboard-stats` | Real-time aggregated counts & latency for the Dashboard page |

---

## 17. Installation and Local Setup

```powershell
# 1. Create and activate virtual environment (Python 3.12 recommended)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env and set POSTGRES_PASSWORD, DATABASE_URL, and GEMINI_API_KEY

# 4. Option A: Start PostgreSQL + pgvector + FastAPI with Docker Compose
docker compose up --build

# 4. Option B: Run steps manually (with PostgreSQL + pgvector already running)
python scripts/initialize_database.py
python scripts/train_classifier.py
python scripts/ingest_knowledge_base.py
python scripts/run_evaluation.py          # Add --with-llm if GEMINI_API_KEY is set
uvicorn app.main:app --reload --port 8000

# 5. Start the Streamlit frontend (separate terminal)
streamlit run frontend/streamlit_app.py
```

---

## 18. Environment Variables

See [.env.example](.env.example) for all variables: `DATABASE_URL`, `POSTGRES_*`, `CLASSIFIER_MODEL_PATH`, `CLASSIFIER_CONFIDENCE_THRESHOLD`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`, `RETRIEVAL_TOP_K`, `RETRIEVAL_SIMILARITY_THRESHOLD`, `GEMINI_API_KEY`, `LLM_MODEL`, `LLM_TEMPERATURE`, `LLM_MAX_OUTPUT_TOKENS`, optional `LLM_INPUT_COST_PER_1M_TOKENS` / `LLM_OUTPUT_COST_PER_1M_TOKENS`, `CORS_ORIGINS`, and `BACKEND_URL`.

---

## 19. Testing

Run the automated test suite (no paid LLM API key or live PostgreSQL required):

```powershell
python -m pytest -v
```

Latest verified result: **`15 passed, 0 warnings`**. Tests cover:
- Text cleaning, empty-ticket handling, category prediction, and uncertainty flagging (`tests/test_classifier.py`)
- Cosine similarity, top-K ranking, and threshold gating (`tests/test_retriever.py`)
- Refusal without calling LLM, structured JSON validation, fake-citation stripping, invalid JSON handling, API exception handling, and honest `None` cost estimation (`tests/test_rag.py`)
- FastAPI `/health`, validation (`422`), `POST /tickets`, `GET /tickets`, `404`, and `POST /tickets/{id}/generate` with mocked retriever/RAG (`tests/test_api.py`)

---

## 20. Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for beginner-friendly deployment steps covering managed PostgreSQL + pgvector, FastAPI hosting, Streamlit Community Cloud, CORS setup, troubleshooting, and security notes.

---

## 21. Limitations

- **Synthetic template dataset:** `support_tickets.csv` has 35 unique subjects and 88/140 exact `clean_text` overlap between test and train, making `1.0000` classifier accuracy optimistic.
- **Small knowledge base & eval set:** 8 fictional policies and 10 starter eval questions cannot cover real-world support complexity.
- **Similarity threshold trade-offs:** Measured gate-only refusal accuracy is `0.6000` (`6/10`) — too strict for `EVAL-003` (`0.3760`) and too loose for out-of-scope `EVAL-010` (`0.4187`).
- **Live LLM evaluation pending:** Faithfulness and citation accuracy require running `--with-llm` with a `GEMINI_API_KEY`.
- **No authentication / PII redaction:** Suitable strictly as a portfolio demo, not for real customer records.
- **Uncalibrated ML scores:** `LogisticRegression.predict_proba()` outputs are not guaranteed probabilities.

---

## 22. Future Improvements

- Chunk longer policies into focused sections to boost retrieval scores on short queries.
- Collect real, anonymized support tickets to evaluate the classifier realistically.
- Run `--with-llm` evaluation across a larger manually reviewed benchmark and add optional LLM-as-judge comparison.
- Add simple customer feedback thumbs-up/down logging on generated answers.
- Add authentication and rate limiting before any public production use.

---

## 23. How This Project Demonstrates GenAI Engineering Skills

This project shows practical end-to-end applied AI fundamentals: **data cleaning & leakage-free train/test splitting**, **traditional NLP classification**, **dense embeddings & pgvector retrieval**, **evidence-gated RAG prompting**, **Pydantic structured outputs**, **citation verification & hallucination mitigation**, **transparent evaluation with honest failure analysis**, **FastAPI backend design**, **PostgreSQL persistence**, **Streamlit UX**, and **unit testing with mocked external APIs**.

### Short Interview Q&A (Junior-Engineer-Friendly)

1. **What problem does this project solve?** It helps support teams automatically categorize incoming tickets, pull relevant policy excerpts, and draft cited replies — while flagging uncertain or unsupported questions for a human agent.
2. **Why TF-IDF + Logistic Regression?** It's fast, interpretable, runs on CPU, and gives a solid baseline before considering heavier deep-learning models.
3. **Why use embeddings instead of keyword search?** Customers phrase issues differently from policy docs; embeddings match semantic meaning even when exact words differ.
4. **What is the role of pgvector?** It lets PostgreSQL store 384-dim policy vectors alongside relational ticket rows so we can run cosine-distance search without maintaining a separate vector database.
5. **How does the RAG pipeline work?** We embed the ticket, retrieve the top 5 docs from pgvector, check the similarity threshold, format the docs into a grounded prompt for Gemini, validate the JSON with Pydantic, and strip any unretrieved citations.
6. **How do you prevent hallucinations?** Pre-LLM threshold gating, strict grounding instructions, Pydantic JSON validation, citation sanitization against retrieved source IDs, and automatic human-review flags.
7. **How are Recall@5 and MRR calculated?** Recall@5 checks whether a relevant doc appears anywhere in the top 5; MRR averages `1 / rank` of the first relevant doc so higher rankings earn more credit.
8. **How do you evaluate faithfulness?** We include a transparent lexical-overlap proxy and expected answer points, while clearly noting that word overlap alone cannot prove truthfulness.
9. **What happens when no relevant document is retrieved?** The app skips the LLM call, returns a standardized refusal message, and marks the ticket for human review.
10. **What are the main limitations?** Synthetic template repetition (`88/140` test/train text overlap) inflates classifier scores, the starter eval set has only 10 questions, cosine similarity alone gives `0.6000` gate-only refusal accuracy, and there is no login/auth system for real customer data.

---

## 24. Author

- **GitHub:** `https://github.com/tayade-aniket`
- **LinkedIn:** `https://www.linkedin.com/in/aniket-g-tayade/`
- **Portfolio:** `https://aniket-tayade-nine.vercel.app/`

---

## License

MIT License — see [LICENSE](LICENSE).

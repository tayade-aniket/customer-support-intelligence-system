# Deployment Guide — Customer Support Intelligence System

> **Note:** This guide provides beginner-friendly steps to deploy this portfolio project. Always check each hosting provider's current free-tier limits, pricing, and configuration docs before deploying, as cloud platforms update their plans over time.

---

## 1. Deployment Overview

The application has four components:

1. **PostgreSQL + pgvector database** — stores tickets, policy embeddings, and evaluation results.
2. **FastAPI backend** — serves ticket submission, classification, retrieval, and RAG generation endpoints.
3. **Streamlit frontend** — provides the 5-page dashboard UI.
4. **Google Gemini API** — external LLM API used for grounded answer generation.

**Local Docker vs. Cloud Deployment:**
- **Local Docker (`docker-compose.yml`)** starts PostgreSQL (`pgvector/pgvector:pg16`) and the FastAPI backend together on your machine, while you run Streamlit separately with `streamlit run frontend/streamlit_app.py`.
- **Cloud Deployment** hosts each service on managed platforms so anyone with a link can view your portfolio app.

---

## 2. Deployment Architecture

```mermaid
flowchart LR
    User["User Browser"] --> ST["Streamlit Community Cloud\n(frontend/streamlit_app.py)"]
    ST -->|HTTPS + BACKEND_URL| API["Render / Railway\n(FastAPI Backend)"]
    API --> DB["Neon / Supabase\n(PostgreSQL + pgvector)"]
    API --> LLM["Google Gemini API\n(GEMINI_API_KEY)"]
```

---

## 3. Environment Preparation

Before deploying, prepare:

- A GitHub account with this repository pushed (confirm `.env` is **not** committed).
- A **Google AI Studio** account and `GEMINI_API_KEY` from [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
- A managed PostgreSQL database that supports the **`pgvector`** extension (e.g., Neon or Supabase).
- A Python web-service host for FastAPI (e.g., Render or Railway).
- A **Streamlit Community Cloud** account for the frontend.

Required environment variables for the backend:

| Variable | Description |
|---|---|
| `DATABASE_URL` | PostgreSQL connection string (`postgresql+psycopg://...` or `postgresql://...`) |
| `GEMINI_API_KEY` | Your Gemini API key (keep secret!) |
| `LLM_MODEL` | e.g., `gemini-4-hydrogen` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` |
| `RETRIEVAL_SIMILARITY_THRESHOLD` | Default `0.40` (tune using evaluation results) |
| `CLASSIFIER_CONFIDENCE_THRESHOLD` | Default `0.45` |
| `CORS_ORIGINS` | Your deployed Streamlit URL (avoid `*` in production) |
| `LLM_INPUT_COST_PER_1M_TOKENS` | Optional; leave blank to show `"Unavailable"` |
| `LLM_OUTPUT_COST_PER_1M_TOKENS` | Optional; leave blank to show `"Unavailable"` |

---

## 4. Database Deployment (PostgreSQL + pgvector)

1. Provision a PostgreSQL database on a provider that supports `pgvector` (such as Neon or Supabase).
2. Copy the connection string into your backend's `DATABASE_URL` environment variable.
3. Run the one-time setup scripts from your local machine (with `DATABASE_URL` pointed at the cloud DB) or as a backend pre-deploy command:
   ```bash
   python scripts/initialize_database.py
   python scripts/train_classifier.py
   python scripts/ingest_knowledge_base.py
   ```
   `initialize_database.py` runs `CREATE EXTENSION IF NOT EXISTS vector;` before creating tables.

---

## 5. Backend Deployment (FastAPI on Render or Railway)

Using **Render** (or a similar Python host such as **Railway**):

1. Connect your GitHub repository to a new **Web Service** (or deploy via `Dockerfile`).
2. Set:
   - **Build Command:** `pip install -r requirements.txt && python scripts/train_classifier.py`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
3. Add all required environment variables listed in Section 3.
4. Set `CORS_ORIGINS` to your deployed Streamlit app URL (for example, `https://your-app.streamlit.app`).
5. After deployment finishes, open `https://<your-backend-url>/health` in a browser and confirm:
   - `database_connected: true`
   - `classifier_model_loaded: true`
   - `gemini_api_key_configured: true`
6. Confirm interactive API docs load at `https://<your-backend-url>/docs`.

> **Memory tip:** Loading `sentence-transformers` + PyTorch uses ~500 MB–1 GB RAM. On very small free tiers (512 MB), the backend may restart during embedding calls — check your host's current memory limits.

---

## 6. Frontend Deployment (Streamlit Community Cloud)

1. Sign in to [share.streamlit.io](https://share.streamlit.io/) and connect your GitHub repo.
2. Set **Main file path** to `frontend/streamlit_app.py`.
3. Open **Advanced settings → Secrets** and add:
   ```toml
   BACKEND_URL = "https://<your-backend-url>"
   ```
4. Deploy the app.
5. Copy the resulting Streamlit URL and update `CORS_ORIGINS` on your FastAPI backend to match it exactly (no trailing slash).

---

## 7. Post-Deployment Verification Checklist

- [ ] Frontend loads cleanly with dark SaaS styling.
- [ ] Backend `/health` returns `status: "healthy"`.
- [ ] Database connection works and `knowledge_base` contains 8 policies (`POL-*`).
- [ ] Submitting a test ticket returns a Ticket ID and predicted category.
- [ ] Semantic retrieval returns top 5 relevant policy documents.
- [ ] Answerable questions return a grounded response with `Demonstration Knowledge Base` citations.
- [ ] Out-of-scope or unsupported questions (e.g., *"international satellite phone repairs"* or *"exact opening hours"*) are refused and flagged for human review.
- [ ] Ticket History shows the submitted ticket and its saved answer.
- [ ] Evaluation page displays classifier and retrieval metrics.

---

## 8. Common Deployment Errors & Fixes

| Error | Likely Cause | Fix |
|---|---|---|
| `Connection refused` to PostgreSQL | Wrong `DATABASE_URL` or IP/SSL settings | Verify host, port, password, and `?sslmode=require` if required by your cloud DB. |
| `type "vector" does not exist` | `pgvector` extension not enabled | Run `CREATE EXTENSION IF NOT EXISTS vector;` or re-run `scripts/initialize_database.py`. |
| `No module named 'psycopg2'` | Driver mismatch | Use `psycopg[binary]` (included in `requirements.txt`) and `postgresql+psycopg://` prefix. |
| CORS error in browser | `CORS_ORIGINS` doesn't match frontend URL | Set `CORS_ORIGINS` to the exact Streamlit URL without a trailing slash. |
| `GEMINI_API_KEY is not configured` | Missing env var | Add `GEMINI_API_KEY` in the backend host's environment settings and restart. |
| `Trained classifier model not found` | `.joblib` is gitignored and wasn't built during deploy | Add `python scripts/train_classifier.py` to your build command or startup script. |
| Backend binds wrong port | Hardcoded port instead of `$PORT` | Use `--port $PORT` in the cloud start command. |
| Streamlit cannot reach backend | Missing or HTTP-vs-HTTPS `BACKEND_URL` | Set `BACKEND_URL` in Streamlit Secrets pointing to the deployed HTTPS backend URL. |

---

## 9. Cost and Security Considerations

- **Never commit `.env` or API keys** to GitHub; rotate any key immediately if accidentally exposed.
- **Avoid real customer data:** This app has no login/authentication system and stores submitted tickets in a shared database table. Never submit real personal information, emails, or payment details on a public demo.
- **API cost control:** Set usage alerts/quotas on your Google AI Studio account. Retrieval-threshold gating skips LLM calls when similarity is below threshold.
- **Free-tier limits:** Cloud free tiers commonly sleep after inactivity, so the first request after idle time may take 15–60 seconds.

---

## 10. Production Limitations

This is a **portfolio and learning project**, not a production-ready customer support system. It intentionally omits authentication, role-based access control, rate limiting, PII redaction, automated backups, high-availability scaling, observability stacks, and formal SLA monitoring.

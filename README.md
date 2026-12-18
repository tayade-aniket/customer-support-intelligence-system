# Customer Support Intelligence System

An end-to-end, portfolio-ready GenAI application designed with clean, beginner-friendly Python fundamentals: ticket classification (Scikit-learn), semantic search (Sentence Transformers + PostgreSQL/pgvector), evidence-based RAG responses (Google Gemini API), FastAPI backend, and Streamlit dashboard.

> **Project Status:** Currently at **Phase 1 — Project Foundation**.
> Only Phase 1 deliverables (project structure, configuration, dependencies, synthetic dataset generator, fictional knowledge base, and evaluation dataset) are implemented so far. Phases 2–8 will be built incrementally and documented honestly as each phase is verified.

## Phase 1 Contents

- Folder structure matching the planned architecture
- `requirements.txt` (minimal, stack-only dependencies — no agent frameworks or unnecessary infrastructure)
- `.env.example` and `.gitignore` (no hardcoded secrets)
- `app/config.py` (centralized environment-based settings)
- `scripts/generate_sample_data.py` → generates `data/raw/support_tickets.csv` (700 **synthetic** tickets)
- `data/knowledge_base/policies.json` (12 **fictional demonstration** policies for NovaCart)
- `data/evaluation/evaluation_questions.json` (24 manually authored evaluation questions)
- `data/README.md` (dataset documentation and synthetic-data disclaimers)

## Initial Setup (Phase 1)

```powershell
# 1. Create and activate a virtual environment (Python 3.12 recommended for ML wheels)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your local environment file (never commit .env)
Copy-Item .env.example .env

# 4. Regenerate the synthetic ticket dataset (optional — already included)
python scripts/generate_sample_data.py
```

## Planned Build Phases

1. **Phase 1 — Project Foundation** *(Complete)*
2. Phase 2 — Data Analysis and Classification
3. Phase 3 — Database and Knowledge Base
4. Phase 4 — Retrieval and RAG
5. Phase 5 — FastAPI Backend
6. Phase 6 — Streamlit Frontend
7. Phase 7 — Evaluation and Testing
8. Phase 8 — Documentation and Deployment

## License

MIT License — see [LICENSE](LICENSE).

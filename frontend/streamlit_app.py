"""
Streamlit entry point for the Customer Support Intelligence System.

Run locally with:
    streamlit run frontend/streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

from ui_helpers import api_get, apply_custom_theme, get_backend_url

st.set_page_config(
    page_title="Customer Support Intelligence System",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()

st.markdown(
    '<div class="hero-title">Customer Support Intelligence System</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="muted">End-to-end applied GenAI workflow: ML ticket classification, '
    'pgvector semantic retrieval, evidence-gated RAG answers, citations, and transparent evaluation.</p>',
    unsafe_allow_html=True,
)

st.divider()

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(
        """
        <div class="saas-card">
            <span class="badge badge-purple">Step 1 · ML</span>
            <h4>Ticket Classification</h4>
            <p class="muted">TF-IDF + Logistic Regression predicts the support category and flags uncertain predictions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        """
        <div class="saas-card">
            <span class="badge badge-cyan">Step 2 · Vector Search</span>
            <h4>Semantic Retrieval</h4>
            <p class="muted">Sentence Transformers + PostgreSQL pgvector retrieve the top 5 matching fictional NovaCart policies.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        """
        <div class="saas-card">
            <span class="badge badge-green">Step 3 · Grounded AI</span>
            <h4>RAG & Safe Refusal</h4>
            <p class="muted">Gemini returns structured JSON with source citations — or refuses and flags human review when evidence is weak.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("System Health Check")
health, err = api_get("/health", timeout=5)
if err:
    st.warning(err)
else:
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Backend Status", health["status"].title())
    h2.metric("PostgreSQL", "Connected" if health["database_connected"] else "Offline")
    h3.metric("Classifier Model", "Ready" if health["classifier_model_loaded"] else "Missing")
    h4.metric("Gemini API Key", "Configured" if health["gemini_api_key_configured"] else "Not Set")
    st.caption(f"Connected API: `{get_backend_url()}` · All policies are fictional NovaCart demonstration documents.")

st.info("Use the sidebar navigation to open **Dashboard**, **Submit Ticket**, **Ticket History**, **Knowledge Base**, or **Evaluation**.")

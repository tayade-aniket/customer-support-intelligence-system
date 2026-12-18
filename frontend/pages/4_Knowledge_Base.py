"""Page 4: Search and filter the fictional NovaCart knowledge-base policies."""

from __future__ import annotations

import streamlit as st

from ui_helpers import api_get, apply_custom_theme

st.set_page_config(page_title="Knowledge Base | Support Intelligence", page_icon="📚", layout="wide")
apply_custom_theme()

st.title("Knowledge Base")
st.caption("Fictional demonstration policies for NovaCart stored in PostgreSQL with pgvector embeddings.")

docs, err = api_get("/knowledge-base")
if err:
    st.error(err)
    st.stop()

if not docs:
    st.info(
        "The knowledge base table is currently empty. "
        "Run `python scripts/ingest_knowledge_base.py` to populate it."
    )
    st.stop()

categories = sorted({d["category"] for d in docs})
c1, c2 = st.columns([2, 1])
with c1:
    search_term = st.text_input("Search policies", placeholder="e.g., refund, warranty, 2FA, shipping...")
with c2:
    selected_cat = st.selectbox("Filter by Category", ["All"] + categories)

filtered = docs
if selected_cat != "All":
    filtered = [d for d in filtered if d["category"] == selected_cat]
if search_term.strip():
    q = search_term.strip().lower()
    filtered = [
        d for d in filtered
        if q in d["title"].lower() or q in d["content"].lower() or q in d["source_reference"].lower()
    ]

st.write(f"Showing **{len(filtered)}** of **{len(docs)}** demonstration policy documents.")

for doc in filtered:
    preview = doc["content"][:220].rstrip() + ("..." if len(doc["content"]) > 220 else "")
    st.markdown(
        f"""
        <div class="saas-card">
            <span class="badge badge-purple">{doc['category']}</span>
            <span class="badge badge-cyan">{doc['source_reference']}</span>
            <span class="badge badge-amber">Fictional Demo</span>
            <h4 style="margin-top:0.55rem; margin-bottom:0.3rem;">{doc['document_id']} — {doc['title']}</h4>
            <p class="muted" style="margin-bottom:0;">{preview}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander(f"Read full document ({doc['document_id']})"):
        st.write(doc["content"])

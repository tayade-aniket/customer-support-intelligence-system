"""Page 2: Submit a new support ticket and generate an evidence-based RAG answer."""

from __future__ import annotations

import streamlit as st

from ui_helpers import api_post, apply_custom_theme

st.set_page_config(page_title="Submit Ticket | Support Intelligence", page_icon="📝", layout="wide")
apply_custom_theme()

st.title("Submit a Support Ticket")
st.caption("Creates a ticket in PostgreSQL, classifies it, retrieves top-5 policies, and generates a cited response.")

with st.form("submit_ticket_form", clear_on_submit=False):
    col1, col2 = st.columns(2)
    with col1:
        customer_name = st.text_input("Customer Name *", placeholder="e.g., Alex Rivera")
    with col2:
        customer_email = st.text_input("Customer Email *", placeholder="e.g., alex@example.com")

    subject = st.text_input("Ticket Subject *", placeholder="e.g., How long do I have to return earbuds?")
    description = st.text_area(
        "Ticket Description *",
        height=140,
        placeholder="Describe your issue or question clearly...",
    )
    submitted = st.form_submit_button("Submit & Generate AI Response", type="primary", use_container_width=True)

if submitted:
    if not all([customer_name.strip(), customer_email.strip(), subject.strip(), description.strip()]):
        st.error("Please fill in all required fields.")
        st.stop()

    with st.spinner("Submitting ticket and classifying category..."):
        ticket, err = api_post(
            "/tickets",
            {
                "customer_name": customer_name.strip(),
                "customer_email": customer_email.strip(),
                "subject": subject.strip(),
                "description": description.strip(),
            },
        )
    if err:
        st.error(err)
        st.stop()

    st.success(f"Ticket created successfully! Ticket ID: **{ticket['ticket_id']}**")

    with st.spinner("Searching knowledge base and generating grounded response..."):
        result, gen_err = api_post(f"/tickets/{ticket['ticket_id']}/generate", timeout=90)
    if gen_err:
        st.warning(f"Ticket saved ({ticket['ticket_id']}), but response generation failed: {gen_err}")
        result = ticket

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ticket ID", result["ticket_id"])
    m2.metric("Predicted Category", result.get("predicted_category") or "Unknown")
    conf = result.get("classification_confidence")
    m3.metric("Model Score (Uncalibrated)", f"{conf:.2f}" if conf is not None else "N/A")
    m4.metric("Human Review", "Required" if result.get("requires_human_review") else "Not Required")

    if result.get("is_category_uncertain"):
        st.warning(
            "Classification uncertainty notice: the ML model score is below the configured "
            "confidence threshold. Note that Logistic Regression scores are uncalibrated."
        )

    st.subheader("AI-Generated Support Response")
    support_status = result.get("support_status") or "pending"
    box_class = "response-box" if support_status == "supported" else "refusal-box"
    st.markdown(
        f'<div class="{box_class}">{result.get("generated_answer") or "No response generated yet."}</div>',
        unsafe_allow_html=True,
    )

    if support_status != "supported":
        st.warning(
            f"**Human Review Status:** Flagged ({support_status}). "
            f"{result.get('refusal_reason') or ''}"
        )

    citations = result.get("citations") or []
    st.markdown("**Supporting Source References:**")
    if citations:
        badges = " ".join(f'<span class="badge badge-cyan">{ref}</span>' for ref in citations)
        st.markdown(badges, unsafe_allow_html=True)
    else:
        st.caption("No supporting citations attached.")

    # Latency & honest cost readout
    t_lat = result.get("total_latency_ms")
    r_lat = result.get("retrieval_latency_ms")
    l_lat = result.get("llm_latency_ms")
    cost = result.get("estimated_cost_usd")
    cost_label = f"${cost:.6f}" if cost is not None else "Unavailable"
    st.caption(
        f"Latency — Total: {t_lat if t_lat is not None else '—'} ms | "
        f"Retrieval: {r_lat if r_lat is not None else '—'} ms | "
        f"LLM: {l_lat if l_lat is not None else '—'} ms | "
        f"Estimated Cost: {cost_label}"
    )

    st.subheader("Retrieved Knowledge-Base Documents (Top 5)")
    retrieved_docs = result.get("retrieved_docs") or []
    if not retrieved_docs:
        st.info("No knowledge-base documents were retrieved.")
    else:
        for doc in retrieved_docs:
            label = (
                f"{doc['document_id']} · {doc['title']} "
                f"(Similarity: {doc['similarity_score']:.3f} — "
                f"{'Meets Threshold' if doc['meets_threshold'] else 'Below Threshold'})"
            )
            with st.expander(label):
                st.caption(f"Category: {doc['category']} | Source: `{doc['source_reference']}`")
                st.write(doc["content"])

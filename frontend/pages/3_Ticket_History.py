"""Page 3: Browse previously submitted tickets and inspect responses and citations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui_helpers import api_get, apply_custom_theme

st.set_page_config(page_title="Ticket History | Support Intelligence", page_icon="🗂️", layout="wide")
apply_custom_theme()

st.title("Ticket History")
st.caption("Inspect previously submitted tickets, AI answers, citations, and human-review status.")

tickets, err = api_get("/tickets", params={"limit": 200})
if err:
    st.error(err)
    st.stop()

if not tickets:
    st.info("No tickets found in PostgreSQL yet. Submit a ticket first on the **Submit Ticket** page.")
    st.stop()

categories = sorted({t.get("predicted_category") or "Unclassified" for t in tickets})
f1, f2 = st.columns([2, 1])
with f1:
    selected_cat = st.selectbox("Filter by Category", ["All"] + categories)
with f2:
    review_filter = st.selectbox("Human Review", ["All", "Required", "Not Required"])

filtered = tickets
if selected_cat != "All":
    filtered = [t for t in filtered if (t.get("predicted_category") or "Unclassified") == selected_cat]
if review_filter == "Required":
    filtered = [t for t in filtered if t.get("requires_human_review")]
elif review_filter == "Not Required":
    filtered = [t for t in filtered if not t.get("requires_human_review")]

table_rows = [
    {
        "Ticket ID": t["ticket_id"],
        "Subject": t["subject"],
        "Category": t.get("predicted_category") or "Unclassified",
        "Date": t["created_at"][:19].replace("T", " "),
        "Status": t.get("status", "Open"),
        "Human Review": "Flagged" if t.get("requires_human_review") else "No",
    }
    for t in filtered
]
st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

if filtered:
    st.divider()
    st.subheader("Ticket Details")
    ticket_ids = [t["ticket_id"] for t in filtered]
    chosen_id = st.selectbox("Select a ticket to inspect", ticket_ids)
    ticket = next(t for t in filtered if t["ticket_id"] == chosen_id)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(f"### {ticket['subject']}")
        st.caption(f"Customer: {ticket['customer_name']} ({ticket['customer_email']}) · {ticket['created_at'][:19].replace('T', ' ')}")
        st.write(ticket["description"])
    with c2:
        st.markdown(f"**Ticket ID:** `{ticket['ticket_id']}`")
        st.markdown(f"**Category:** {ticket.get('predicted_category') or 'Unclassified'}")
        st.markdown(f"**Status:** {ticket.get('status')}")
        st.markdown(f"**Human Review:** {'⚠️ Flagged' if ticket.get('requires_human_review') else '✅ No'}")

    st.markdown("#### Generated Response")
    answer = ticket.get("generated_answer")
    if answer:
        box_cls = "response-box" if ticket.get("support_status") == "supported" else "refusal-box"
        st.markdown(f'<div class="{box_cls}">{answer}</div>', unsafe_allow_html=True)
        if ticket.get("refusal_reason"):
            st.caption(f"Note: {ticket['refusal_reason']}")
        citations = ticket.get("citations") or []
        if citations:
            st.markdown("**Citations:** " + ", ".join(f"`{c}`" for c in citations))
    else:
        st.info("No AI response has been generated for this ticket yet.")

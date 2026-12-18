"""Page 1: Live Support Dashboard displaying real PostgreSQL metrics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui_helpers import COLORS, api_get, apply_custom_theme, render_kpi_card

st.set_page_config(page_title="Dashboard | Support Intelligence", page_icon="📊", layout="wide")
apply_custom_theme()

st.title("Support Intelligence Dashboard")
st.caption("Live statistics fetched directly from PostgreSQL via FastAPI.")

stats, err = api_get("/dashboard-stats")
if err:
    st.error(err)
    st.stop()

total = stats["total_tickets"]
human_review = stats["human_review_count"]
avg_latency = stats["average_latency_ms"]
review_pct = f"{(human_review / total * 100):.0f}% of total" if total else "No tickets yet"

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Total Tickets", str(total), "Stored in PostgreSQL")
with c2:
    render_kpi_card("Human Review Flagged", str(human_review), review_pct)
with c3:
    lat_display = f"{avg_latency:.0f} ms" if avg_latency is not None else "—"
    render_kpi_card("Avg Response Latency", lat_display, "Retrieval + LLM end-to-end")
with c4:
    top_cat = "—"
    if stats["tickets_by_category"]:
        top_cat = max(stats["tickets_by_category"], key=stats["tickets_by_category"].get)
    render_kpi_card("Top Category", top_cat, "Most frequent ticket type")

if total == 0:
    st.info("No support tickets have been submitted yet. Go to **Submit Ticket** to test the end-to-end pipeline.")
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader("Tickets by Category")
    cat_df = pd.DataFrame(
        list(stats["tickets_by_category"].items()),
        columns=["Category", "Count"],
    ).sort_values("Count", ascending=True)
    fig_cat = px.bar(
        cat_df,
        x="Count",
        y="Category",
        orientation="h",
        color_discrete_sequence=[COLORS["accent_primary"]],
    )
    fig_cat.update_layout(
        paper_bgcolor=COLORS["bg_card"],
        plot_bgcolor=COLORS["bg_card"],
        font_color=COLORS["text_main"],
        margin=dict(l=10, r=15, t=15, b=10),
        height=320,
    )
    st.plotly_chart(fig_cat, use_container_width=True)

with right:
    st.subheader("Ticket Activity Over Time")
    date_df = pd.DataFrame(
        list(stats["tickets_by_date"].items()),
        columns=["Date", "Tickets"],
    )
    fig_date = px.line(
        date_df,
        x="Date",
        y="Tickets",
        markers=True,
        color_discrete_sequence=[COLORS["accent_secondary"]],
    )
    fig_date.update_layout(
        paper_bgcolor=COLORS["bg_card"],
        plot_bgcolor=COLORS["bg_card"],
        font_color=COLORS["text_main"],
        margin=dict(l=10, r=15, t=15, b=10),
        height=320,
    )
    st.plotly_chart(fig_date, use_container_width=True)

st.subheader("Recent Tickets")
recent_df = pd.DataFrame(stats["recent_tickets"])
if not recent_df.empty:
    recent_df["human_review"] = recent_df["requires_human_review"].map({True: "Flagged", False: "No"})
    st.dataframe(
        recent_df[["ticket_id", "subject", "predicted_category", "status", "human_review", "created_at"]],
        use_container_width=True,
        hide_index=True,
    )

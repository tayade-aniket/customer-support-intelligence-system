"""Page 5: Evaluation dashboard displaying actual measured metrics and limitations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui_helpers import COLORS, api_get, apply_custom_theme, render_kpi_card

st.set_page_config(page_title="Evaluation | Support Intelligence", page_icon="🧪", layout="wide")
apply_custom_theme()

st.title("System Evaluation & Reliability")
st.caption("Transparent metrics computed from real scripts — no fabricated or hardcoded scores.")

data, err = api_get("/evaluation")
if err:
    st.error(err)
    st.stop()

clf = data.get("classifier_metrics")
report = data.get("evaluation_report")

if not clf and not report:
    st.info(
        "No evaluation reports found yet. Run `python scripts/train_classifier.py` "
        "and `python scripts/run_evaluation.py` first."
    )
    st.stop()

st.subheader("1. Classification Metrics (Actual Test-Set Run)")
if clf:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Accuracy", f"{clf['accuracy']:.4f}", f"n={clf['test_samples']} held-out tickets")
    with c2:
        render_kpi_card("Weighted F1", f"{clf['f1_weighted']:.4f}", "Balance of precision & recall")
    with c3:
        render_kpi_card("Macro F1", f"{clf['f1_macro']:.4f}", "Equal weight per category")
    with c4:
        render_kpi_card("Precision (wt)", f"{clf['precision_weighted']:.4f}", "Synthetic data — see note")
    st.caption(
        "Note: Because the training dataset is synthetic and templated, these scores are "
        "optimistic compared to messy real-world tickets. `predict_proba()` scores are uncalibrated."
    )

    if clf.get("confusion_matrix") and clf.get("labels"):
        cm_df = pd.DataFrame(clf["confusion_matrix"], index=clf["labels"], columns=clf["labels"])
        fig_cm = px.imshow(
            cm_df,
            text_auto=True,
            color_continuous_scale="Purples",
            title="Confusion Matrix (Held-out Test Set)",
        )
        fig_cm.update_layout(
            paper_bgcolor=COLORS["bg_card"],
            plot_bgcolor=COLORS["bg_card"],
            font_color=COLORS["text_main"],
            height=440,
        )
        st.plotly_chart(fig_cm, use_container_width=True)
else:
    st.info("Classifier metrics missing. Run `python scripts/train_classifier.py`.")

st.divider()
st.subheader("2. Retrieval, RAG Response & Performance Metrics")
if report:
    ret = report.get("retrieval", {})
    resp = report.get("response", {})
    perf = report.get("performance", {})

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        val = f"{ret['recall_at_5']:.3f}" if ret.get("recall_at_5") is not None else "N/A"
        render_kpi_card("Recall@5", val, "Relevant doc in top 5 results")
    with r2:
        val = f"{ret['mrr']:.3f}" if ret.get("mrr") is not None else "N/A"
        render_kpi_card("MRR", val, "Rank quality of first relevant doc")
    with r3:
        val = f"{resp['refusal_accuracy']:.3f}" if resp.get("refusal_accuracy") is not None else "Unavailable"
        render_kpi_card("Refusal Accuracy", val, resp.get("mode", ""))
    with r4:
        val = f"{perf['avg_total_latency_ms']:.1f} ms" if perf.get("avg_total_latency_ms") is not None else "Unavailable"
        render_kpi_card("Avg Latency", val, f"Est. Cost: {perf.get('estimated_cost_per_query', 'Unavailable')}")

    c_left, c_right = st.columns(2)
    with c_left:
        val = f"{resp['faithfulness_score']:.3f}" if resp.get("faithfulness_score") is not None else "Unavailable"
        render_kpi_card("Faithfulness (Lexical Overlap)", val, "Proxy metric — not a proof of truth")
    with c_right:
        val = f"{resp['citation_accuracy']:.3f}" if resp.get("citation_accuracy") is not None else "Unavailable"
        render_kpi_card("Citation Accuracy", val, "Expected source_reference cited")

    st.info(
        f"**Evaluation Mode:** {report.get('evaluation_mode', 'Unknown')} — "
        f"{report.get('limitations', '')}"
    )

    if report.get("per_question_results"):
        st.subheader("Per-Question Retrieval Breakdown")
        q_df = pd.DataFrame(report["per_question_results"])
        st.dataframe(q_df, use_container_width=True, hide_index=True)
else:
    st.info("Evaluation report missing. Run `python scripts/run_evaluation.py`.")

st.divider()
st.subheader("What Each Metric Means")
metric_guide = pd.DataFrame(
    [
        ("Accuracy / F1-score", "Measures how accurately the ML classifier routes tickets into the 7 categories."),
        ("Recall@5", "Fraction of answerable questions where at least one relevant policy appears in the top 5 retrieved docs."),
        ("MRR (Mean Reciprocal Rank)", "Rewards ranking the first relevant document near position #1 (1.0 = always first)."),
        ("Faithfulness", "Checks whether generated answer content is grounded in retrieved policy text. Automated overlap is only a rough proxy."),
        ("Citation Accuracy", "Checks whether the response cites the expected source_reference IDs from the context."),
        ("Refusal Accuracy", "Checks whether out-of-scope or direct-action requests are correctly refused and flagged for human review."),
        ("Latency & Cost", "Measured wall-clock time per query; cost is shown only when real token usage and pricing are configured."),
    ],
    columns=["Metric", "Explanation"],
)
st.dataframe(metric_guide, use_container_width=True, hide_index=True)

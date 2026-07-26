"""
Analyst-facing dashboard for the AI-Powered Behavioral Anomaly Detection
system. Run with:  streamlit run src/dashboard/app.py
"""

import json
import ast
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Behavioral Anomaly Detection - SOC Console",
                    layout="wide")

DATA_PATH = "models_out/dashboard_data.csv"
METRICS_PATH = "models_out/metrics.json"


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    return df, metrics


df, metrics = load_data()

st.title("🛡️ Behavioral Anomaly Detection — Analyst Console")
st.caption("AI-powered access-log monitoring | Honeywell Hackathon — Question 4")
st.markdown(
    "This console ranks login/access sessions by how suspicious the AI "
    "thinks they are, and explains **why** each one was flagged. Adjust "
    "the alert budget on the left to see how many sessions an analyst "
    "would need to review at different levels of strictness."
)

# KPI row -- precision and recall shown at the SAME budget (top 3%) so
# they're directly comparable, not two different percentages side by side
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}",
          help="Overall ability to separate normal from anomalous sessions. 1.0 = perfect.")
c2.metric("Sessions Scored", f"{metrics['n_test']:,}")
c3.metric("True Anomaly Rate", f"{metrics['test_anomaly_rate']*100:.2f}%",
          help="What fraction of all sessions were actually attacks.")
c4.metric("Precision @ Top 3%", f"{metrics['budgets']['top_3pct']['precision']*100:.0f}%",
          help="If an analyst reviews the top 3% riskiest sessions, this % of them are genuinely attacks.")
c5.metric("Recall @ Top 3%", f"{metrics['budgets']['top_3pct']['recall']*100:.0f}%",
          help="Of ALL real attacks in the data, this % were caught within that same top 3% review.")

st.divider()

# sidebar filters
st.sidebar.header("Alert Queue Filters")
alert_budget_pct = st.sidebar.slider("Analyst alert budget (top % by risk)", 1, 20, 3)
n_alerts = max(1, int(len(df) * alert_budget_pct / 100))

anomaly_types = ["All"] + sorted(df["predicted_type"].dropna().unique().tolist())
type_filter = st.sidebar.selectbox("Filter by anomaly type", anomaly_types)

show_cold_start_only = st.sidebar.checkbox("Cold-start entities only")

alert_queue = df.head(n_alerts).copy()
if type_filter != "All":
    alert_queue = alert_queue[alert_queue["predicted_type"] == type_filter]
if show_cold_start_only:
    alert_queue = alert_queue[alert_queue["is_cold_start"] == 1]

# queue + charts
left, right = st.columns([2, 1])

with right:
    st.subheader("Alert Mix")
    type_counts = alert_queue[alert_queue["predicted_type"] != "normal"]["predicted_type"].value_counts()
    if len(type_counts):
        fig = px.pie(values=type_counts.values, names=type_counts.index, hole=0.4)
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=280)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No anomalies in current filter.")

    st.subheader("Risk Score Distribution")
    fig2 = px.histogram(df, x="risk_score", nbins=40, color="label")
    fig2.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=280)
    st.plotly_chart(fig2, use_container_width=True)

with left:
    st.subheader(f"Ranked Alert Queue (top {alert_budget_pct}% = {len(alert_queue)} sessions)")
    st.caption("Sorted by risk score, highest first. Widen your browser or scroll "
               "the table horizontally to read the full explanation for each alert.")
    display_cols = ["rank", "entity_id", "predicted_type", "risk_score",
                     "is_cold_start", "rationale"]
    table = alert_queue[display_cols].copy()
    table["is_cold_start"] = table["is_cold_start"].map({1: "Yes", 0: "No"})
    st.dataframe(
        table,
        use_container_width=True, height=420, hide_index=True,
        column_config={
            "rank": st.column_config.NumberColumn("Rank", width="small"),
            "entity_id": st.column_config.TextColumn("Entity", width="medium"),
            "predicted_type": st.column_config.TextColumn("Attack Type", width="medium"),
            "risk_score": st.column_config.NumberColumn("Risk Score", format="%.3f", width="small"),
            "is_cold_start": st.column_config.TextColumn("New User?", width="small"),
            "rationale": st.column_config.TextColumn("Why Flagged", width="large"),
        },
    )

st.divider()

# drill-down
st.subheader("🔍 Investigate a Session")
selected_session = st.selectbox(
    "Select a session to inspect",
    alert_queue["session_id"].tolist() if len(alert_queue) else [],
)

if selected_session:
    row = df[df["session_id"] == selected_session].iloc[0]
    ic1, ic2 = st.columns([1, 1])

    with ic1:
        st.markdown(f"**Entity:** `{row['entity_id']}` ({row['entity_type']})")
        st.markdown(f"**Predicted type:** `{row['predicted_type']}`")
        st.markdown(f"**Risk score:** `{row['risk_score']:.3f}`  (rank #{int(row['rank'])} of {len(df)})")
        st.markdown(f"**Cold start entity:** {'Yes' if row['is_cold_start'] else 'No'}")
        st.info(f"**Why flagged:** {row['rationale']}")

        with st.expander("Analyst feedback"):
            decision = st.radio("Was this a true positive?",
                                 ["Not reviewed", "Accept (true anomaly)", "Reject (false positive)"],
                                 key=f"fb_{selected_session}")
            if decision != "Not reviewed":
                st.success(f"Feedback recorded: {decision}. "
                           f"(In production this writes back to a feedback store "
                           f"used to retrain / recalibrate the model and track precision over time.)")

    with ic2:
        try:
            feats = ast.literal_eval(row["top_features"]) if isinstance(row["top_features"], str) else row["top_features"]
        except Exception:
            feats = json.loads(row["top_features"])
        if feats:
            fdf = pd.DataFrame(feats)
            fig3 = px.bar(fdf, x="contribution", y="feature", orientation="h",
                          title="Top contributing features (SHAP)")
            fig3.update_layout(height=300, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig3, use_container_width=True)

    # Entity history
    st.markdown(f"**Recent history for `{row['entity_id']}`**")
    hist = df[df["entity_id"] == row["entity_id"]].sort_values("rank")
    st.dataframe(
        hist[["rank", "predicted_type", "risk_score", "auth_failed",
              "geo_distance_km", "is_new_resource"]].head(10),
        use_container_width=True, hide_index=True,
        column_config={
            "rank": st.column_config.NumberColumn("Rank", width="small"),
            "predicted_type": st.column_config.TextColumn("Attack Type"),
            "risk_score": st.column_config.NumberColumn("Risk Score", format="%.3f"),
            "auth_failed": st.column_config.TextColumn("Login Failed?"),
            "geo_distance_km": st.column_config.NumberColumn("Distance from Usual Location (km)", format="%.0f"),
            "is_new_resource": st.column_config.TextColumn("New Resource?"),
        },
    )

st.divider()
st.caption("System design note: this dashboard reads precomputed, batch-scored "
           "output (offline scoring job -> dashboard) so the analyst UI stays "
           "fast even at scale. In a streaming deployment, scoring runs "
           "continuously and the queue updates incrementally.")

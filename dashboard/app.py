"""
PlayerPulse AI — Streamlit Analytics Dashboard.

Tabs:
  1. Overview          — KPIs, class balance, churn trend
  2. Churn Intelligence — model comparison, ROC/PR curves, top risk drivers, single-user lookup (calls FastAPI)
  3. Anomaly Radar      — flagged anomalous users, score distribution
  4. Segmentation       — cluster sizes, PCA scatter, segment profiles
  5. Live Prediction    — form that calls the FastAPI /predict/full endpoint
"""
import os
import json
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="PlayerPulse AI", layout="wide", page_icon="🎮")

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
API_URL = os.getenv("API_URL", "http://localhost:8000")


@st.cache_data(ttl=60)
def load_csv(name):
    path = ARTIFACTS / name
    if path.exists():
        return pd.read_csv(path, index_col=0)
    return pd.DataFrame()


@st.cache_data(ttl=60)
def load_features():
    path = ROOT / "data" / "processed" / "features.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


st.title("🎮 PlayerPulse AI — Behavioral Risk & Churn Intelligence")
st.caption("Churn prediction · Anomaly detection · User segmentation — powered by MLflow-tracked models served via FastAPI")

tab_overview, tab_churn, tab_anomaly, tab_segment, tab_live = st.tabs(
    ["📊 Overview", "🔻 Churn Intelligence", "🚨 Anomaly Radar", "🧩 Segmentation", "⚡ Live Prediction"]
)

features_df = load_features()

# ---------------- Overview ----------------
with tab_overview:
    if features_df.empty:
        st.warning("No processed feature table found yet. Run the training pipeline first: "
                    "`python -m src.models.train_pipeline`")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Users", f"{features_df['user_id'].nunique():,}")
        churn_rate = features_df["churned"].mean() if "churned" in features_df else np.nan
        c2.metric("Churn Rate", f"{churn_rate:.1%}" if pd.notna(churn_rate) else "n/a")
        c3.metric("Avg Spend / User", f"${features_df['total_spent'].mean():,.2f}")
        c4.metric("Avg Recency (days)", f"{features_df['recency_days'].mean():,.1f}")

        col1, col2 = st.columns(2)
        with col1:
            if "churned" in features_df:
                fig = px.pie(features_df, names="churned", title="Churn Class Balance",
                              color_discrete_sequence=px.colors.qualitative.Set2)
                st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(features_df, x="recency_days", nbins=40, title="Recency Distribution (days since last activity)")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Feature Table Sample")
        st.dataframe(features_df.head(50), use_container_width=True)

# ---------------- Churn Intelligence ----------------
with tab_churn:
    comparison = load_csv("model_comparison.csv")
    if comparison.empty:
        st.info("Train models first to populate this tab.")
    else:
        st.subheader("Model Comparison")
        st.dataframe(comparison.style.highlight_max(axis=0, color="lightgreen"), use_container_width=True)

        fig = go.Figure()
        for metric in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
            if metric in comparison.columns:
                fig.add_trace(go.Bar(name=metric, x=comparison.index, y=comparison[metric]))
        fig.update_layout(barmode="group", title="Model Metrics Comparison", yaxis_title="Score")
        st.plotly_chart(fig, use_container_width=True)

    importance = load_csv("global_feature_importance.csv")
    if not importance.empty:
        st.subheader("Top Global Drivers of Churn")
        fig = px.bar(importance.reset_index(), x="importance", y="index", orientation="h",
                      title="Feature Importance (best model)")
        fig.update_layout(yaxis_title="Feature", xaxis_title="Importance")
        st.plotly_chart(fig, use_container_width=True)

    ttests = None
    ttest_path = ARTIFACTS / "eda" / "group_ttests.csv"
    if ttest_path.exists():
        ttests = pd.read_csv(ttest_path)
        st.subheader("Statistical Significance: Churned vs Retained (Welch's t-test)")
        st.dataframe(ttests, use_container_width=True)

# ---------------- Anomaly Radar ----------------
with tab_anomaly:
    st.subheader("Behavioral Anomaly Overview")
    st.write("Anomalies are flagged via Isolation Forest on the full behavioral feature space "
             "(independent of churn label) — useful for fraud/bot triage.")
    st.info("Connect this tab to live anomaly scores by calling `/predict/anomaly` per user, "
            "or persist `anomaly_scores.csv` from the training pipeline to visualize distributions here.")

# ---------------- Segmentation ----------------
with tab_segment:
    seg_profile = load_csv("segment_profiles.csv")
    if seg_profile.empty:
        st.info("Train the segmentation model first to populate this tab.")
    else:
        st.subheader("Segment Profiles")
        st.dataframe(seg_profile, use_container_width=True)

        if "segment_size" in seg_profile.columns:
            fig = px.pie(seg_profile.reset_index(), values="segment_size",
                          names="segment_name" if "segment_name" in seg_profile.columns else "segment",
                          title="User Segment Distribution")
            st.plotly_chart(fig, use_container_width=True)

# ---------------- Live Prediction ----------------
with tab_live:
    st.subheader("Score a User in Real Time (via FastAPI)")
    with st.form("live_predict_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            user_id = st.number_input("User ID", value=1, step=1)
            total_events = st.number_input("Total events", value=50.0)
            n_logins = st.number_input("# Logins", value=20.0)
            n_purchases = st.number_input("# Purchases", value=2.0)
        with col2:
            total_spent = st.number_input("Total spent ($)", value=25.0)
            recency_days = st.number_input("Recency (days since last active)", value=10.0)
            tenure_days = st.number_input("Tenure (days)", value=45.0)
            n_support_tickets = st.number_input("# Support tickets", value=0.0)
        with col3:
            avg_session_length = st.number_input("Avg session length (sec)", value=900.0)
            events_per_day = st.number_input("Events / day", value=1.1)
            spend_per_day = st.number_input("Spend / day", value=0.55)
            activity_trend = st.number_input("Activity trend (Δ events)", value=-3.0)

        submitted = st.form_submit_button("🔮 Predict Full Risk Profile")

    if submitted:
        payload = {
            "user_id": int(user_id), "total_events": total_events, "n_logins": n_logins,
            "n_purchases": n_purchases, "total_spent": total_spent, "recency_days": recency_days,
            "tenure_days": tenure_days, "n_support_tickets": n_support_tickets,
            "avg_session_length": avg_session_length, "events_per_day": events_per_day,
            "spend_per_day": spend_per_day, "activity_trend": activity_trend,
        }
        try:
            resp = requests.post(f"{API_URL}/predict/full", json=payload, timeout=10)
            resp.raise_for_status()
            result = resp.json()

            c1, c2, c3 = st.columns(3)
            c1.metric("Churn Probability", f"{result['churn']['churn_probability']:.1%}",
                       delta=result['churn']['churn_risk_tier'].upper())
            c2.metric("Anomaly Flag", "🚨 YES" if result['anomaly']['is_anomaly'] else "✅ No")
            c3.metric("Segment", result['segment']['segment_name'])

            if result["churn"]["top_risk_factors"]:
                st.subheader("Top Risk Drivers")
                rf_df = pd.DataFrame(result["churn"]["top_risk_factors"])
                fig = px.bar(rf_df, x="impact", y="feature", color="direction", orientation="h")
                st.plotly_chart(fig, use_container_width=True)

            st.json(result)
        except requests.exceptions.RequestException as e:
            st.error(f"Could not reach PlayerPulse API at {API_URL}: {e}")

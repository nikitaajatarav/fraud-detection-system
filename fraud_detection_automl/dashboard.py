"""
dashboard.py — Streamlit interactive dashboard.

Run with:
    streamlit run fraud_detection_automl/dashboard.py
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fraud_detection_automl.config      import DATA_DIR, MODEL_DIR, REPORT_DIR
from fraud_detection_automl.model_store import load_model, list_saved_models
from fraud_detection_automl.monitor     import load_prediction_log
from fraud_detection_automl.logger      import get_logger

logger = get_logger("dashboard")

st.set_page_config(
    page_title="Fraud Detection AutoML",
    page_icon="🔍",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🔍 Fraud Detection AutoML")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Live Prediction", "Prediction Log", "Model Reports"],
)

# ── Helper ────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_artifacts():
    try:
        model        = load_model("best_model")
        preprocessor = load_model("preprocessor")
        return model, preprocessor
    except FileNotFoundError:
        return None, None


@st.cache_data
def load_data():
    path = os.path.join(DATA_DIR, "transactions.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


# ── Pages ─────────────────────────────────────────────────────────────────────

# ── 1. Overview ───────────────────────────────────────────────────────────────
if page == "Overview":
    st.title("Fraud Detection System — Overview")

    df = load_data()
    if df is None:
        st.warning("No dataset found. Run `python -m fraud_detection_automl.pipeline` first.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Transactions", f"{len(df):,}")
        col2.metric("Fraud Cases",        f"{df['Class'].sum():,}")
        col3.metric("Fraud Rate",         f"{df['Class'].mean()*100:.2f}%")
        col4.metric("Features",           str(df.shape[1] - 1))

        st.subheader("Class Distribution")
        fig = px.pie(
            values=df["Class"].value_counts().values,
            names=["Legitimate", "Fraud"],
            color_discrete_sequence=["steelblue", "tomato"],
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Transaction Amount Distribution")
        fig2 = px.histogram(
            df, x="Amount", color=df["Class"].map({0: "Legitimate", 1: "Fraud"}),
            nbins=80, barmode="overlay", opacity=0.7,
            color_discrete_map={"Legitimate": "steelblue", "Fraud": "tomato"},
            labels={"color": "Class"},
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Feature Correlation Heatmap (first 10 features)")
        corr = df.iloc[:, :10].corr()
        fig3 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r")
        st.plotly_chart(fig3, use_container_width=True)


# ── 2. Live Prediction ────────────────────────────────────────────────────────
elif page == "Live Prediction":
    st.title("Live Transaction Scoring")

    model, preprocessor = load_artifacts()
    if model is None:
        st.error("No trained model found. Run the pipeline first.")
    else:
        st.info("Enter transaction feature values below and click **Score**.")

        with st.form("prediction_form"):
            cols = st.columns(4)
            feature_vals = {}
            for i, name in enumerate([f"V{j}" for j in range(1, 29)] + ["Amount", "Time"]):
                with cols[i % 4]:
                    feature_vals[name] = st.number_input(name, value=0.0, format="%.4f")

            threshold = st.slider("Fraud Threshold", 0.0, 1.0, 0.5, 0.01)
            submitted = st.form_submit_button("Score Transaction")

        if submitted:
            df_input = pd.DataFrame([feature_vals])
            X        = preprocessor.transform(df_input)
            score    = float(model.predict_proba(X)[0, 1])
            pred     = int(score >= threshold)

            st.subheader("Result")
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Fraud Score", f"{score:.4f}")
            col_b.metric("Prediction",  "🚨 FRAUD" if pred else "✅ Legitimate")
            col_c.metric("Alert",       "YES" if score >= threshold else "NO")

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score * 100,
                title={"text": "Fraud Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": "tomato" if pred else "steelblue"},
                    "steps": [
                        {"range": [0, threshold * 100],  "color": "#e8f5e9"},
                        {"range": [threshold * 100, 100], "color": "#ffebee"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": threshold * 100,
                    },
                },
            ))
            st.plotly_chart(fig, use_container_width=True)


# ── 3. Prediction Log ─────────────────────────────────────────────────────────
elif page == "Prediction Log":
    st.title("Prediction Log")

    log_df = load_prediction_log()
    if log_df.empty:
        st.info("No predictions logged yet.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Predictions", len(log_df))
        col2.metric("Fraud Alerts",      int(log_df["alert"].sum()))
        col3.metric("Alert Rate",        f"{log_df['alert'].mean()*100:.1f}%")

        st.dataframe(log_df.sort_values("timestamp", ascending=False), use_container_width=True)

        st.subheader("Fraud Score Over Time")
        log_df["timestamp"] = pd.to_datetime(log_df["timestamp"])
        fig = px.scatter(
            log_df, x="timestamp", y="fraud_score",
            color=log_df["alert"].map({True: "Fraud", False: "Legitimate"}),
            color_discrete_map={"Fraud": "tomato", "Legitimate": "steelblue"},
        )
        st.plotly_chart(fig, use_container_width=True)


# ── 4. Model Reports ──────────────────────────────────────────────────────────
elif page == "Model Reports":
    st.title("Model Reports")

    report_path = os.path.join(REPORT_DIR, "automl_report.html")
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as f:
            html_content = f.read()
        components.html(html_content, height=900, scrolling=True)
    else:
        st.warning("No report found. Run the pipeline first.")

    st.subheader("Saved Models")
    models = list_saved_models()
    if models:
        st.write(models)
    else:
        st.info("No saved models yet.")

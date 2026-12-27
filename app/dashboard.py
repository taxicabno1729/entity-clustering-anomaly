"""Streamlit dashboard for entity-clustering-anomaly."""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cluster_pipeline import run_pipeline

st.set_page_config(page_title="Entity Clustering Anomaly Detection", page_icon="🗿", layout="wide")

st.title("🗿 Entity Clustering & Graph Anomaly Detection")
st.markdown("Upload transaction data → build graph → community clustering → IsolationForest anomaly scoring")

# Sidebar
with st.sidebar:
    st.header("Data Source")
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    run_btn = st.button("Run Pipeline")

# Main
if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("Transaction Preview")
    st.dataframe(df.head())

    if run_btn:
        with st.spinner("Building graph and clustering..."):
            out_df = run_pipeline(df)

        st.subheader("Cluster Summary")
        cluster_summary = out_df.groupby("cluster_id").agg(
            size=("wallet_address", "count"),
            avg_anomaly=("anomaly_score", "mean"),
            avg_degree=("degree", "mean"),
        ).reset_index()
        st.dataframe(cluster_summary)

        st.subheader("Anomaly Score Distribution")
        fig = px.histogram(out_df, x="anomaly_score", nbins=20)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top Anomalies")
        st.dataframe(out_df.sort_values("anomaly_score", ascending=False).head(20))

else:
    st.info("Upload a transaction CSV to begin. Expected columns: `from_address`, `to_address`, `amount_usd`, `timestamp`")

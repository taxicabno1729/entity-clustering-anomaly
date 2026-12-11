"""Streamlit dashboard for entity-clustering-anomaly."""
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Entity Clustering Anomaly Detection", page_icon="🗿", layout="wide")

st.title("🗿 Entity Clustering & Graph Anomaly Detection")
st.markdown("Upload transaction data → build graph → Louvain clustering → IsolationForest/LOF anomaly scoring")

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
            # Placeholder pipeline
            import networkx as nx
            from sklearn.ensemble import IsolationForest
            from sklearn.neighbors import LocalOutlierFactor
            from sklearn.preprocessing import MinMaxScaler
            import numpy as np

            G = nx.DiGraph()
            for _, row in df.iterrows():
                src = row.get("from_address")
                dst = row.get("to_address")
                if src and dst:
                    if src not in G.nodes:
                        G.add_node(src)
                    if dst not in G.nodes:
                        G.add_node(dst)
                    G.add_edge(src, dst)

            # Simple Louvain clustering
            try:
                import community as community_louvain
                G_und = G.to_undirected()
                partition = community_louvain.best_partition(G_und)
            except ImportError:
                # Fallback: greedy modularity
                from networkx.algorithms.community import greedy_modularity_communities
                comms = list(greedy_modularity_communities(G_und))
                partition = {}
                for i, comm in enumerate(comms):
                    for node in comm:
                        partition[node] = i

            # Feature matrix for anomaly detection
            X = []
            wallet_addresses = []
            for node in G.nodes:
                wallet_addresses.append(node)
                deg = G.degree(node)
                cid = partition.get(node, -1)
                # Simple features
                X.append([deg, cid, 0.0])  # placeholder features

            X = np.array(X)
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X)

            iso = IsolationForest(contamination=0.05, random_state=42)
            scores = iso.fit_predict(X_scaled)
            anomaly_scores = 100 - (scores + 1) * 50  # map to ~0-100

            out_df = pd.DataFrame({
                "wallet_address": wallet_addresses,
                "cluster_id": [partition.get(n, -1) for n in wallet_addresses],
                "anomaly_score": anomaly_scores,
                "degree": [G.degree(n) for n in wallet_addresses]
            })

        st.subheader("Cluster Summary")
        cluster_summary = out_df.groupby("cluster_id").agg(
            size=("wallet_address", "count"),
            avg_anomaly=("anomaly_score", "mean"),
            avg_degree=("degree", "mean")
        ).reset_index()
        st.dataframe(cluster_summary)

        st.subheader("Anomaly Score Distribution")
        fig = px.histogram(out_df, x="anomaly_score", nbins=20)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top Anomalies")
        st.dataframe(out_df.sort_values("anomaly_score", ascending=False).head(20))

else:
    st.info("Upload a transaction CSV to begin. Expected columns: `from_address`, `to_address`, `amount_usd`, `timestamp`")
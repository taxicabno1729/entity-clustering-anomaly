"""Entity-clustering and anomaly-scoring pipeline.

Build a directed wallet graph from transactions, detect communities with
NetworkX greedy modularity (Louvain-style), compute per-wallet graph features
and score anomalies with IsolationForest. Scores are mapped to 0-100.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import networkx as nx
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS = ("from_address", "to_address", "amount_usd")


def build_graph(transactions: pd.DataFrame) -> nx.DiGraph:
    """Build a directed wallet graph from a transactions table."""
    missing = [c for c in REQUIRED_COLUMNS if c not in transactions.columns]
    if missing:
        raise ValueError(f"transactions missing required columns: {missing}")

    graph = nx.DiGraph()
    for row in transactions.itertuples(index=False):
        src = row.from_address
        dst = row.to_address
        amount = float(row.amount_usd)
        if src not in graph:
            graph.add_node(src, total_volume=0.0)
        if dst not in graph:
            graph.add_node(dst, total_volume=0.0)
        graph.nodes[src]["total_volume"] += amount
        graph.add_edge(src, dst)
    return graph


def cluster_graph(graph: nx.DiGraph) -> dict[str, int]:
    """Assign each node a community id using NetworkX greedy modularity."""
    if graph.number_of_nodes() == 0:
        return {}
    undirected = graph.to_undirected()
    communities = nx.algorithms.community.greedy_modularity_communities(undirected)
    partition: dict[str, int] = {}
    for cluster_id, community in enumerate(communities):
        for node in community:
            partition[node] = cluster_id
    return partition


def score_anomalies(graph: nx.DiGraph, partition: dict[str, int]) -> pd.DataFrame:
    """Compute a 0-100 anomaly score plus cluster details for every node."""
    nodes = list(graph.nodes)
    if not nodes:
        return pd.DataFrame(
            columns=[
                "wallet_address",
                "cluster_id",
                "anomaly_score",
                "degree",
                "cluster_size",
            ]
        )

    cluster_sizes: dict[int, int] = {}
    for node in nodes:
        cid = partition.get(node, -1)
        cluster_sizes[cid] = cluster_sizes.get(cid, 0) + 1

    features = []
    for node in nodes:
        cid = partition.get(node, -1)
        features.append(
            [
                float(graph.degree(node)),
                float(graph.nodes[node].get("total_volume", 0.0)),
                float(cluster_sizes[cid]),
            ]
        )

    if len(nodes) >= 2 and len({tuple(f) for f in features}) > 1:
        matrix = StandardScaler().fit_transform(features)
        model = IsolationForest(contamination=0.05, random_state=42)
        model.fit(matrix)
        raw = -model.decision_function(matrix)
        low, high = float(raw.min()), float(raw.max())
        scores = [50.0] * len(nodes) if high == low else [
            100.0 * (value - low) / (high - low) for value in raw
        ]
    else:
        scores = [0.0] * len(nodes)

    return pd.DataFrame(
        {
            "wallet_address": nodes,
            "cluster_id": [partition.get(n, -1) for n in nodes],
            "anomaly_score": [round(float(s), 2) for s in scores],
            "degree": [graph.degree(n) for n in nodes],
            "cluster_size": [cluster_sizes[partition.get(n, -1)] for n in nodes],
        }
    )


def run_pipeline(transactions: pd.DataFrame) -> pd.DataFrame:
    """Run graph build → clustering → anomaly scoring end to end."""
    graph = build_graph(transactions)
    partition = cluster_graph(graph)
    return score_anomalies(graph, partition)


def main() -> int:
    parser = argparse.ArgumentParser(description="Cluster wallets and score anomalies")
    parser.add_argument(
        "--transactions",
        default=str(Path(__file__).resolve().parents[1] / "data" / "sample_transactions.csv"),
        help="Path to a transactions CSV",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "data" / "sample_clusters.csv"),
        help="Where to write the scored clusters CSV",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.transactions)
    scored = run_pipeline(df)
    scored.to_csv(args.out, index=False)
    print(f"Scored {len(scored)} wallets -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

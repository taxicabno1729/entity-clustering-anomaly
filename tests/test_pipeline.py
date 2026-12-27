"""Tests for the entity-clustering-anomaly pipeline."""

import pandas as pd
import pytest

from src.cluster_pipeline import build_graph, cluster_graph, run_pipeline, score_anomalies
from src.validate_clusters import validate


def make_transactions():
    return pd.DataFrame(
        {
            "from_address": ["0xA", "0xA", "0xA", "0xB", "0xC"],
            "to_address": ["0xB", "0xC", "0xD", "0xC", "0xD"],
            "amount_usd": [100.0, 200.0, 50.0, 80.0, 1000.0],
        }
    )


def test_build_graph_nodes_and_edges():
    graph = build_graph(make_transactions())
    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 5
    assert graph.nodes["0xA"]["total_volume"] == 350.0


def test_build_graph_requires_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        build_graph(pd.DataFrame({"from_address": ["0xA"]}))


def test_cluster_graph_assigns_cluster_ids():
    graph = build_graph(make_transactions())
    partition = cluster_graph(graph)
    assert set(partition) == set(graph.nodes)
    assert len(set(partition.values())) >= 1


def test_score_anomalies_scores_in_range():
    graph = build_graph(make_transactions())
    partition = cluster_graph(graph)
    scored = score_anomalies(graph, partition)
    assert len(scored) == 4
    assert scored["anomaly_score"].between(0, 100).all()
    assert scored["wallet_address"].is_unique
    assert (scored["cluster_size"] > 0).all()


def test_run_pipeline_on_committed_fixture():
    df = pd.read_csv("data/sample_transactions.csv")
    scored = run_pipeline(df)
    assert len(scored) == 9
    assert scored["anomaly_score"].between(0, 100).all()
    assert (scored["cluster_size"] > 0).all()
    # Two disconnected components -> at least two clusters
    assert scored["cluster_id"].nunique() >= 2


def test_committed_clusters_fixture_passes_validation():
    df = pd.read_csv("data/sample_clusters.csv")
    results = validate(df)
    assert results["failed"] == []
    assert results["passed"] == 4

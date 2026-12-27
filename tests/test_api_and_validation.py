"""Tests for the FastAPI /score endpoint."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client():
    return TestClient(app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_score_known_wallet(client):
    df = pd.read_csv("data/sample_clusters.csv")
    wallet = df.iloc[0]["wallet_address"]
    resp = client.post("/score", json={"wallet_address": wallet})
    assert resp.status_code == 200
    body = resp.json()
    assert body["wallet_address"] == wallet
    assert body["cluster_id"] == int(df.iloc[0]["cluster_id"])
    assert body["anomaly_score"] == float(df.iloc[0]["anomaly_score"])


def test_score_unknown_wallet_returns_404(client):
    resp = client.post("/score", json={"wallet_address": "0xdoesnotexist"})
    assert resp.status_code == 404


def test_validate_module_flags_bad_scores():
    from src.validate_clusters import validate

    df = pd.DataFrame(
        {
            "wallet_address": ["0xA", "0xA", None],
            "anomaly_score": [50.0, 150.0, 10.0],
            "cluster_size": [2, 0, 1],
        }
    )
    results = validate(df)
    assert any("anomaly_score outside" in f for f in results["failed"])
    assert any("null wallet_address" in f for f in results["failed"])
    assert any("Duplicate wallet_address" in f for f in results["failed"])
    assert any("cluster_size <= 0" in f for f in results["failed"])

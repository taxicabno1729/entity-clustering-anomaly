"""FastAPI service for entity-clustering-anomaly."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLUSTERS_PATH = ROOT / "data" / "sample_clusters.csv"

app = FastAPI(title="Entity Clustering Anomaly Detection")


class ScoreRequest(BaseModel):
    """Request schema for scoring a wallet."""

    wallet_address: str
    data: dict | None = None


class ScoreResponse(BaseModel):
    """Response schema for scoring."""

    wallet_address: str
    cluster_id: int
    anomaly_score: float
    message: str = "Anomaly score and cluster id computed"


def load_clusters(path: str | Path | None = None) -> pd.DataFrame:
    """Load pre-computed clusters from the CSV specified by CLUSTERS_PATH."""
    clusters_path = Path(path or os.environ.get("CLUSTERS_PATH", DEFAULT_CLUSTERS_PATH))
    if not clusters_path.exists():
        raise FileNotFoundError(
            f"clusters file not found: {clusters_path}. "
            "Run `python -m src.cluster_pipeline` or set CLUSTERS_PATH."
        )
    return pd.read_csv(clusters_path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResponse)
def score_wallet(request: ScoreRequest) -> ScoreResponse:
    """POST /score → anomaly score (0-100) + cluster id for a wallet."""
    try:
        df = load_clusters()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    row = df[df["wallet_address"] == request.wallet_address]
    if row.empty:
        raise HTTPException(status_code=404, detail="Wallet not found in clusters data")
    record = row.iloc[0]
    return ScoreResponse(
        wallet_address=request.wallet_address,
        cluster_id=int(record["cluster_id"]),
        anomaly_score=float(record["anomaly_score"]),
    )

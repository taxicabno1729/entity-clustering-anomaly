"""FastAPI service for entity-clustering-anomaly."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd

app = FastAPI(title="Entity Clustering Anomaly Detection")


class ScoreRequest(BaseModel):
    """Request schema for scoring a wallet."""

    wallet_address: str
    data: dict = None  # placeholder for feature data


class ScoreResponse(BaseModel):
    """Response schema for scoring."""

    wallet_address: str
    cluster_id: int
    anomaly_score: float
    message: str = "Anomaly score and cluster id computed"


@app.post("/score", response_model=ScoreResponse)
def score_wallet(request: ScoreRequest) -> ScoreResponse:
    """POST /score → anomaly score (0-100) + cluster id for a wallet."""
    # Placeholder: in production, load from pre-computed clusters.csv
    # Example: 
    # df = pd.read_csv('clusters.csv')
    # row = df[df['wallet_address'] == request.wallet_address]
    # if row.empty: raise HTTPException(status_code=404, detail="Wallet not found")
    # return ScoreResponse(
    #     wallet_address=request.wallet_address,
    #     cluster_id=int(row.iloc[0]['cluster_id']),
    #     anomaly_score=float(row.iloc[0]['anomaly_score'])
    # )
    raise HTTPException(status_code=404, detail="Wallet not found in clusters data")
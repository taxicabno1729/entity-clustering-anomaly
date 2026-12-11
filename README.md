# Entity-Clustering Anomaly Detection

Build a wallet/account graph from public transaction data, cluster entities (Louvain communities), compute cluster-level graph features (degree, centrality, bridge/mixer proximity, velocity), and score anomalies with IsolationForest and LOF.

## Quick Start

```bash
pip install -r requirements.txt
python -m src.validate_clusters --clusters data/sample_clusters.csv
uvicorn app.main:app --reload
streamlit run app/dashboard.py
```

## Structure

- `notebooks/build_graph.ipynb` — graph construction from transactions
- `notebooks/cluster_and_score.ipynb` — Louvain clustering + anomaly scoring
- `src/validate_clusters.py` — data-quality tests (nulls, uniqueness, score range 0–100, cluster size >0)
- `app/main.py` — FastAPI `POST /score` → anomaly score + cluster id
- `app/dashboard.py` — Streamlit: upload CSV, view clusters, top anomalies
- `.github/workflows/ci.yml` — pytest on push

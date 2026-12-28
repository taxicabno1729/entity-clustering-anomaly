# Entity-Clustering Anomaly Detection

Build a wallet/account graph from transaction data, cluster entities (NetworkX
greedy-modularity communities), compute graph features (degree, cluster size,
volume) and score anomalies with IsolationForest (mapped to 0–100).

## Live demo

- **Dashboard:** https://entity-clustering-anomaly.onrender.com — upload `data/sample_transactions.csv` and click **Run Pipeline**.
- **Scoring API:** https://entity-clustering-anomaly-api.onrender.com/docs (`GET /health`, `POST /score` with `{"wallet_address": "0x..."}`).

Both run on Render's free plan and sleep when idle, so the first load can take 30–60 s.

## Quick Start

```bash
pip install -r requirements.txt
python -m src.cluster_pipeline                    # scores the sample data → data/sample_clusters.csv
python -m src.validate_clusters --clusters data/sample_clusters.csv
pytest -q
uvicorn app.main:app --reload
streamlit run app/dashboard.py
```

The sample fixtures under `data/` are small **synthetic** CSVs with dummy
`0x…` addresses; point the pipeline at your own CSV with the same columns.

## Structure

- `notebooks/build_graph.ipynb` — graph construction from transactions (exploratory)
- `notebooks/cluster_and_score.ipynb` — clustering + anomaly scoring notes
- `src/cluster_pipeline.py` — graph build → community clustering → 0–100 anomaly scores
- `src/validate_clusters.py` — data-quality checks (nulls, uniqueness, score range 0–100, cluster size > 0)
- `app/main.py` — FastAPI `GET /health`, `POST /score` → anomaly score + cluster id (reads `CLUSTERS_PATH`, default `data/sample_clusters.csv`)
- `app/dashboard.py` — Streamlit: upload CSV, run the pipeline, view clusters and top anomalies
- `tests/` — pytest suite (pipeline, validation, API, notebook JSON validity)
- `.github/workflows/ci.yml` — pytest + validation on push

## License

Apache-2.0 — see [LICENSE](LICENSE). Copyright notice in [NOTICE](NOTICE).

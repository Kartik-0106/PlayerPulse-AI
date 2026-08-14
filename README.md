# 🎮 PlayerPulse AI — Behavioral Risk, Churn & Anomaly Intelligence Platform

A production-oriented, end-to-end ML platform that ingests user event/transaction data and
delivers three intelligence products:

1. **Churn Prediction** — Logistic Regression, Random Forest, Gradient Boosting, and a PyTorch
   neural network, tuned, imbalance-corrected, and compared on Precision/Recall/F1/ROC-AUC/PR-AUC.
2. **Behavioral Anomaly Detection** — Isolation Forest over the full user behavioral feature space
   (bot-like login bursts, fraud-like spend spikes).
3. **User Segmentation** — K-Means clustering with automatic K selection (silhouette score) and
   human-readable segment naming (e.g. "High-Value Loyal", "At-Risk / Dormant").

Everything is tracked in **MLflow** (experiments + model registry), served via **FastAPI**,
persisted in **PostgreSQL**, visualized in a **Streamlit** dashboard, and containerized with
**Docker Compose**.

---

## Architecture

```
                         ┌─────────────────────┐
   raw events (CSV/DB)   │   Data Pipeline      │
   ───────────────────▶  │ ingest→validate→     │
                         │ clean→feature-eng     │
                         └──────────┬───────────┘
                                    │ user-level feature table
                                    ▼
                    ┌───────────────────────────────┐
                    │        EDA & Statistics        │
                    │  (t-tests, chi², correlations) │
                    └───────────────┬────────────────┘
                                    ▼
      ┌──────────────────────────────────────────────────────┐
      │                    Model Training                     │
      │  Churn: LogReg / RF / GB / PyTorch NN  (tuned, SMOTE)  │
      │  Anomaly: Isolation Forest                             │
      │  Segmentation: K-Means (auto-K)                        │
      │  → tracked & versioned in MLflow                       │
      └───────────────────────┬────────────────────────────────┘
                               ▼
       ┌──────────────┐   ┌───────────────┐   ┌────────────────┐
       │  PostgreSQL  │◀─▶│  FastAPI      │──▶│  Streamlit      │
       │  (events,    │   │  /predict/*   │   │  Dashboard      │
       │  pred. logs) │   │  /health      │   │  (analytics +   │
       └──────────────┘   └───────────────┘   │  live scoring)  │
                                               └────────────────┘
```

## Project layout

```
playerpulse-ai/
├── config/config.yaml          # all tunables: paths, hyperparameter grids, thresholds
├── src/
│   ├── config.py, logger.py    # settings + structured logging (loguru)
│   ├── data/                   # ingestion, validation, cleaning, synthetic data generator
│   ├── features/                # feature engineering (RFM, rolling windows, trend)
│   ├── eda/                     # statistical analysis (t-tests, chi², correlations)
│   ├── models/                  # logreg, rf/gb, pytorch NN, isolation forest, kmeans,
│   │                             #   imbalance handling, training orchestrator
│   ├── evaluation/               # precision/recall/F1/ROC-AUC/PR-AUC + comparison table
│   ├── explainability/           # SHAP + rule-based fallback risk explanations
│   ├── db/                       # SQLAlchemy models + session mgmt
│   └── api/                      # FastAPI app, schemas, inference service
├── dashboard/app.py              # Streamlit analytics + live-prediction UI
├── sql/init.sql                  # Postgres bootstrap schema
├── tests/                        # pytest unit tests
├── scripts/run_pipeline.sh       # local convenience runner
├── Dockerfile.api / .dashboard / .train
└── docker-compose.yml
```

---

## Quickstart (Docker — recommended)

```bash
cp .env.example .env          # adjust secrets/DB creds for prod
docker compose up -d postgres mlflow      # infra first
docker compose --profile train up trainer # run the full training pipeline once
docker compose up -d api dashboard        # bring up serving layer
```

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501
- MLflow UI: http://localhost:5000

Re-run `docker compose --profile train up trainer` any time you want to retrain on fresh data
and register a new model version.

## Quickstart (local Python, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# point DATABASE_URL/MLFLOW_TRACKING_URI at local services, or run:
#   docker compose up -d postgres mlflow

bash scripts/run_pipeline.sh          # generate data + train everything + log to MLflow

uvicorn src.api.main:app --reload     # serving API on :8000
streamlit run dashboard/app.py        # dashboard on :8501
```

## Testing

```bash
pytest -v
```

---

## Key design decisions

- **Config-driven**: every hyperparameter grid, threshold, and path lives in `config/config.yaml`
  + `.env` — no hardcoded magic numbers in model code.
- **Class imbalance**: SMOTE oversampling by default (`class_imbalance.strategy` in config;
  `undersample` and pure `class_weight` also supported) applied only to the training split.
- **Model comparison**: all four churn models are evaluated on an untouched test split with the
  same metric bundle (Precision/Recall/F1/ROC-AUC/PR-AUC) and automatically ranked by PR-AUC
  (more informative than ROC-AUC under class imbalance); the best model is registered in the
  MLflow Model Registry and used by the API.
- **Explainability**: SHAP `TreeExplainer` for tree models, `KernelExplainer` fallback for linear
  models, and a z-score-based rule engine as a last resort (e.g., for the PyTorch model or when
  SHAP is too slow for a real-time request) — the API always returns top-N human-readable risk
  factors with each churn prediction.
- **Serving resilience**: the inference service prefers loading the `Production`-staged model
  from the MLflow Model Registry, with a local joblib fallback so the API can still start if
  MLflow is temporarily unreachable.
- **Observability**: every prediction served by the API is logged to PostgreSQL
  (`prediction_logs`) for downstream drift/monitoring analysis, alongside rotating file logs.

## Extending this platform

- Swap the synthetic data generator for a real ingestion job (Kafka/S3/warehouse export) that
  writes into `raw_events` and re-run `run_pipeline.sh` on a schedule (Airflow/Prefect/cron).
- Add a scheduled retraining + auto-promotion job that compares new PR-AUC against the current
  `Production` model before promoting (`MlflowClient.transition_model_version_stage`).
- Add a feature store (e.g., Feast) if features need to be shared across multiple models/services.

#!/usr/bin/env bash
# Convenience script: generate synthetic data (if needed) + run full training pipeline locally.
set -euo pipefail

echo "== PlayerPulse AI: local pipeline run =="

if [ ! -f "data/raw/events.csv" ]; then
  echo "-> No raw data found, generating synthetic dataset..."
  python -m src.data.generate_synthetic_data
fi

echo "-> Running training pipeline (data -> EDA -> churn/anomaly/segmentation -> MLflow)..."
python -m src.models.train_pipeline

echo "== Done. Artifacts in ./artifacts, experiments in MLflow UI (mlflow ui). =="

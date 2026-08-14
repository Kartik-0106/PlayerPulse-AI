"""
Inference service layer: loads the production churn model (from the MLflow
Model Registry, falling back to local artifacts), the anomaly detector, and
the segmentation model; exposes scoring functions used by the FastAPI routes.
"""
from __future__ import annotations
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from src.config import get_settings
from src.logger import logger
from src.explainability.shap_explainer import RiskExplainer

settings = get_settings()


class InferenceService:
    def __init__(self):
        self.churn_model = None
        self.churn_model_version = "unknown"
        self.anomaly_model = None
        self.segmenter_model = None
        self.feature_cols: list[str] = []
        self.background: pd.DataFrame | None = None
        self.explainer: RiskExplainer | None = None
        self._load_models()

    def _load_models(self):
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        # 1. Churn model — prefer MLflow Model Registry (Production stage), fallback to local artifact
        try:
            model_uri = f"models:/{settings.mlflow_registry_model_name}/{settings.model_stage}"
            self.churn_model = mlflow.sklearn.load_model(model_uri)
            self.churn_model_version = settings.model_stage
            logger.success(f"Loaded churn model from MLflow registry: {model_uri}")
        except Exception as e:
            logger.warning(f"Could not load model from MLflow registry ({e}); trying local artifact fallback")
            local_path = settings.model_artifacts_dir / "churn_model_fallback.joblib"
            if local_path.exists():
                self.churn_model = joblib.load(local_path)
                self.churn_model_version = "local-fallback"
                logger.success(f"Loaded churn model from local fallback: {local_path}")
            else:
                logger.error("No churn model available. Train a model first via `python -m src.models.train_pipeline`")

        # 2. Feature schema (persisted at training time)
        feat_cfg_path = settings.model_artifacts_dir / "feature_columns.json"
        if feat_cfg_path.exists():
            self.feature_cols = json.loads(feat_cfg_path.read_text())
        else:
            processed = settings.data_processed_path
            if processed.exists():
                df = pd.read_parquet(processed)
                self.feature_cols = [c for c in df.columns if c not in ("user_id", "churned")]
                self.background = df[self.feature_cols]

        if self.background is None and settings.data_processed_path.exists():
            self.background = pd.read_parquet(settings.data_processed_path)[self.feature_cols]

        if self.churn_model is not None and self.feature_cols:
            underlying = getattr(self.churn_model, "named_steps", {}).get("clf", self.churn_model) \
                if hasattr(self.churn_model, "named_steps") else self.churn_model
            self.explainer = RiskExplainer(underlying, self.feature_cols, self.background)

        # 3. Anomaly detector
        anomaly_path = settings.model_artifacts_dir / "anomaly_detector.joblib"
        if anomaly_path.exists():
            self.anomaly_model = joblib.load(anomaly_path)
            logger.success("Loaded anomaly detector from local artifact")

        # 4. Segmentation model
        seg_path = settings.model_artifacts_dir / "segmenter.joblib"
        if seg_path.exists():
            self.segmenter_model = joblib.load(seg_path)
            logger.success("Loaded segmentation model from local artifact")

    def _align_features(self, payload: dict) -> pd.DataFrame:
        row = {c: payload.get(c, 0.0) for c in self.feature_cols} if self.feature_cols else payload
        return pd.DataFrame([row])

    def predict_churn(self, payload: dict) -> dict:
        if self.churn_model is None:
            raise RuntimeError("Churn model not loaded. Train and register a model first.")
        X = self._align_features(payload)
        proba = float(self.churn_model.predict_proba(X)[:, 1][0])
        thresholds = settings.get("api", "risk_thresholds", default={"high": 0.7, "medium": 0.4})
        tier = "high" if proba >= thresholds["high"] else ("medium" if proba >= thresholds["medium"] else "low")
        risk_factors = self.explainer.explain_instance(X) if self.explainer else []
        return {
            "churn_probability": proba,
            "churn_risk_tier": tier,
            "model_name": type(self.churn_model).__name__,
            "model_version": self.churn_model_version,
            "top_risk_factors": risk_factors,
        }

    def predict_anomaly(self, payload: dict) -> dict:
        if self.anomaly_model is None:
            return {"is_anomaly": False, "anomaly_risk": 0.0}
        X = self._align_features(payload)
        scaler = self.anomaly_model["scaler"]
        model = self.anomaly_model["model"]
        Xs = scaler.transform(X)
        raw_score = model.score_samples(Xs)[0]
        label = model.predict(Xs)[0]
        return {"is_anomaly": bool(label == -1), "anomaly_risk": float(max(0.0, min(1.0, 0.5 - raw_score)))}

    def predict_segment(self, payload: dict) -> dict:
        if self.segmenter_model is None:
            return {"segment_id": -1, "segment_name": "unknown"}
        X = self._align_features(payload)
        scaler = self.segmenter_model["scaler"]
        model = self.segmenter_model["model"]
        names = self.segmenter_model.get("segment_names", {})
        Xs = scaler.transform(X)
        seg_id = int(model.predict(Xs)[0])
        return {"segment_id": seg_id, "segment_name": names.get(seg_id, f"segment_{seg_id}")}


@lru_cache
def get_inference_service() -> InferenceService:
    return InferenceService()

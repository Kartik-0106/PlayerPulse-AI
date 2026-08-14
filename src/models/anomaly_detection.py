"""
Behavioral anomaly detection using Isolation Forest.
Flags users whose behavioral feature profile is statistically unusual
(e.g., bot-like login bursts, fraud-like spend spikes) — independent of
the churn label, useful for trust & safety / fraud triage.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.logger import logger

settings = get_settings()


class AnomalyDetector:
    def __init__(self, n_estimators=None, contamination=None, max_samples=None):
        cfg = settings.get("models", "anomaly", "isolation_forest", default={})
        self.n_estimators = n_estimators or cfg.get("n_estimators", 300)
        self.contamination = contamination or cfg.get("contamination", 0.05)
        self.max_samples = max_samples or cfg.get("max_samples", "auto")
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            random_state=settings.random_seed,
            n_jobs=-1,
        )

    def fit(self, X: pd.DataFrame):
        logger.info(f"Fitting Isolation Forest on {X.shape[0]:,} users x {X.shape[1]} features "
                     f"(contamination={self.contamination})")
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs)
        return self

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        """Returns anomaly labels (-1 anomaly / 1 normal), continuous scores, and a normalized risk score in [0,1]."""
        Xs = self.scaler.transform(X)
        raw_scores = self.model.score_samples(Xs)             # higher = more normal
        labels = self.model.predict(Xs)                        # -1 anomaly, 1 normal
        # normalize to [0,1] risk where 1 = most anomalous
        risk = (raw_scores.max() - raw_scores) / (raw_scores.max() - raw_scores.min() + 1e-9)
        return pd.DataFrame({
            "anomaly_label": labels,
            "anomaly_score_raw": raw_scores,
            "anomaly_risk": risk,
            "is_anomaly": (labels == -1).astype(int),
        }, index=X.index)

    def fit_score(self, X: pd.DataFrame) -> pd.DataFrame:
        self.fit(X)
        return self.score(X)

"""
User segmentation via K-Means clustering, with automatic K selection using
silhouette score across a configured range, plus human-readable segment
naming based on centroid characteristics (e.g., "High-Value Loyal",
"At-Risk Low-Engagement").
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from src.config import get_settings
from src.logger import logger

settings = get_settings()


class UserSegmenter:
    def __init__(self, k_range=None, n_init=None):
        cfg = settings.get("models", "segmentation", "kmeans", default={})
        self.k_range = k_range or cfg.get("k_range", [2, 10])
        self.n_init = n_init or cfg.get("n_init", 10)
        self.scaler = StandardScaler()
        self.model: KMeans | None = None
        self.best_k: int | None = None
        self.silhouette_scores_: dict[int, float] = {}

    def find_best_k(self, X: pd.DataFrame) -> int:
        Xs = self.scaler.fit_transform(X)
        best_k, best_score = None, -1
        for k in range(self.k_range[0], self.k_range[1] + 1):
            km = KMeans(n_clusters=k, n_init=self.n_init, random_state=settings.random_seed)
            labels = km.fit_predict(Xs)
            score = silhouette_score(Xs, labels, sample_size=min(5000, len(Xs)), random_state=settings.random_seed)
            self.silhouette_scores_[k] = score
            logger.debug(f"[KMeans] k={k} silhouette={score:.4f}")
            if score > best_score:
                best_k, best_score = k, score
        logger.success(f"Best K selected: {best_k} (silhouette={best_score:.4f})")
        self.best_k = best_k
        return best_k

    def fit(self, X: pd.DataFrame, k: int | None = None):
        k = k or self.best_k or self.find_best_k(X)
        Xs = self.scaler.fit_transform(X)
        self.model = KMeans(n_clusters=k, n_init=self.n_init, random_state=settings.random_seed)
        self.model.fit(Xs)
        self.best_k = k
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return self.model.predict(Xs)

    def segment_profile(self, X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
        """Compute per-segment mean feature profile plus a human-readable label."""
        profile = X.copy()
        profile["segment"] = labels
        agg = profile.groupby("segment").mean(numeric_only=True)
        agg["segment_size"] = profile.groupby("segment").size()
        agg["segment_name"] = agg.apply(self._name_segment, axis=1)
        return agg

    @staticmethod
    def _name_segment(row) -> str:
        spend = row.get("total_spent", row.get("spend_per_day", 0))
        recency = row.get("recency_days", 0)
        activity = row.get("events_per_day", row.get("total_events", 0))
        if spend and spend > row.get("total_spent", 0) * 0 and spend > 50 and recency < 7:
            return "High-Value Loyal"
        if recency > 21:
            return "At-Risk / Dormant"
        if activity and activity > 1.5:
            return "Highly Engaged"
        if spend and spend > 20:
            return "Moderate Spender"
        return "Casual / Low-Engagement"

    def project_2d(self, X: pd.DataFrame) -> pd.DataFrame:
        Xs = self.scaler.transform(X)
        coords = PCA(n_components=2, random_state=settings.random_seed).fit_transform(Xs)
        return pd.DataFrame(coords, columns=["pc1", "pc2"], index=X.index)

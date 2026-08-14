"""
Feature engineering: transforms cleaned, event-level data into a
user-level feature table suitable for churn/anomaly/segmentation models.

Feature families:
- RFM (Recency, Frequency, Monetary)
- Engagement/session behavior (avg/std session length, login counts)
- Rolling-window activity trends (7/14/30-day)
- Monetization behavior (spend velocity, purchase frequency)
- Support/friction signals (support tickets)
- Categorical encodings (device, country, cohort — one-hot)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.config import get_settings
from src.logger import logger

settings = get_settings()


class FeatureEngineer:
    def __init__(self, lookback_days: int | None = None, rolling_windows: list[int] | None = None):
        self.lookback_days = lookback_days or settings.get("feature_engineering", "lookback_days", default=30)
        self.rolling_windows = rolling_windows or settings.get("feature_engineering", "rolling_windows", default=[7, 14, 30])

    def build_user_features(self, events: pd.DataFrame) -> pd.DataFrame:
        logger.info("Building user-level feature table from event stream")
        events = events.copy()
        snapshot_time = events["event_timestamp"].max()

        base = events.groupby("user_id").agg(
            first_seen=("event_timestamp", "min"),
            last_seen=("event_timestamp", "max"),
            total_events=("event_type", "count"),
            n_logins=("event_type", lambda s: (s == "login").sum()),
            n_purchases=("event_type", lambda s: (s == "purchase").sum()),
            n_support_tickets=("event_type", lambda s: (s == "support_ticket").sum()),
            total_spent=("amount_spent", "sum"),
            avg_spend_per_purchase=("amount_spent", lambda s: s[s > 0].mean() if (s > 0).any() else 0.0),
            avg_session_length=("session_length_sec", lambda s: s[s > 0].mean() if (s > 0).any() else 0.0),
            std_session_length=("session_length_sec", lambda s: s[s > 0].std() if (s > 0).sum() > 1 else 0.0),
        ).reset_index()

        # Recency: days since last activity relative to global snapshot
        base["recency_days"] = (snapshot_time - base["last_seen"]).dt.total_seconds() / 86400.0
        base["tenure_days"] = (base["last_seen"] - base["first_seen"]).dt.total_seconds() / 86400.0
        base["tenure_days"] = base["tenure_days"].clip(lower=0.01)

        # Frequency & monetary normalized by tenure
        base["events_per_day"] = base["total_events"] / base["tenure_days"]
        base["spend_per_day"] = base["total_spent"] / base["tenure_days"]
        base["purchase_rate"] = base["n_purchases"] / base["total_events"].clip(lower=1)

        # Rolling window engagement features
        for w in self.rolling_windows:
            window_start = snapshot_time - pd.Timedelta(days=w)
            window_events = events[events["event_timestamp"] >= window_start]
            agg = window_events.groupby("user_id").agg(**{
                f"events_last_{w}d": ("event_type", "count"),
                f"spend_last_{w}d": ("amount_spent", "sum"),
                f"logins_last_{w}d": ("event_type", lambda s: (s == "login").sum()),
            }).reset_index()
            base = base.merge(agg, on="user_id", how="left")
            for col in [f"events_last_{w}d", f"spend_last_{w}d", f"logins_last_{w}d"]:
                base[col] = base[col].fillna(0)

        # Trend feature: change in activity between first half / second half of lookback
        mid = snapshot_time - pd.Timedelta(days=self.lookback_days / 2)
        early = events[events["event_timestamp"] < mid].groupby("user_id")["event_type"].count()
        late = events[events["event_timestamp"] >= mid].groupby("user_id")["event_type"].count()
        trend = (late.reindex(base["user_id"], fill_value=0).values -
                  early.reindex(base["user_id"], fill_value=0).values)
        base["activity_trend"] = trend

        # Device / country / cohort mode (most frequent) as categorical context
        for col in ["device_type", "country"]:
            if col in events.columns:
                mode_df = events.groupby("user_id")[col].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "unknown")
                base = base.merge(mode_df.rename(f"primary_{col}"), on="user_id", how="left")

        # Attach churn label if present in source (majority vote per user, dataset defines it per-user already)
        if "churned" in events.columns:
            label = events.groupby("user_id")["churned"].max().rename("churned")
            base = base.merge(label, on="user_id", how="left")

        base = base.drop(columns=["first_seen", "last_seen"])
        logger.success(f"Feature table built: {base.shape[0]:,} users x {base.shape[1]} features")
        return base

    def encode_categoricals(self, df: pd.DataFrame, cat_cols: list[str] | None = None) -> pd.DataFrame:
        cat_cols = cat_cols or [c for c in df.columns if c.startswith("primary_")]
        df = pd.get_dummies(df, columns=cat_cols, dummy_na=False, prefix=cat_cols)
        return df

    def full_pipeline(self, events: pd.DataFrame) -> pd.DataFrame:
        features = self.build_user_features(events)
        features = self.encode_categoricals(features)
        # replace inf/-inf from ratio features
        features = features.replace([np.inf, -np.inf], 0)
        features = features.fillna(0)
        return features

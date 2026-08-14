"""
Generates a realistic synthetic user event/transaction dataset for a
gaming / subscription-style product, used for local dev, tests and demos.

Simulates:
- multiple event types (login, session_end, purchase, level_up, support_ticket, etc.)
- heterogeneous user cohorts (whales, casuals, at-risk, churned)
- time-decayed engagement patterns that make churn learnable
- a handful of injected behavioral anomalies (fraud-like burst spending, bot-like login bursts)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from src.config import get_settings
from src.logger import logger

settings = get_settings()
rng = np.random.default_rng(settings.random_seed)

EVENT_TYPES = ["login", "session_end", "purchase", "level_up", "support_ticket", "invite_sent", "logout"]


def _simulate_user_cohort(user_id: int, cohort: str, start: datetime, horizon_days: int) -> list[dict]:
    """Simulate an event stream for a single user based on behavioral cohort."""
    events = []

    cohort_params = {
        "whale":     dict(activity_rate=0.9, spend_mu=80, spend_sigma=40, decay=0.001, churn_base=0.02),
        "engaged":   dict(activity_rate=0.6, spend_mu=15, spend_sigma=10, decay=0.004, churn_base=0.05),
        "casual":    dict(activity_rate=0.3, spend_mu=5,  spend_sigma=5,  decay=0.01,  churn_base=0.12),
        "at_risk":   dict(activity_rate=0.15, spend_mu=2, spend_sigma=3,  decay=0.03,  churn_base=0.35),
        "churned":   dict(activity_rate=0.03, spend_mu=0, spend_sigma=1,  decay=0.08,  churn_base=0.9),
    }
    p = cohort_params[cohort]
    engagement = p["activity_rate"]

    for day in range(horizon_days):
        ts_day = start + timedelta(days=day)
        engagement = max(engagement - p["decay"] * rng.uniform(0.5, 1.5), 0.0)

        if rng.random() < engagement:
            n_sessions = rng.poisson(1 + 3 * engagement)
            for _ in range(max(n_sessions, 0)):
                session_start = ts_day + timedelta(
                    hours=rng.uniform(0, 23), minutes=rng.uniform(0, 59)
                )
                session_len = max(rng.normal(15 + 40 * engagement, 10), 1)
                events.append({
                    "user_id": user_id,
                    "event_timestamp": session_start,
                    "event_type": "login",
                    "session_length_sec": round(session_len * 60, 1),
                    "amount_spent": 0.0,
                    "device_type": rng.choice(["mobile", "desktop", "console"], p=[0.55, 0.30, 0.15]),
                    "country": rng.choice(["US", "UK", "DE", "IN", "BR", "AE", "JP"]),
                })
                if rng.random() < 0.25 + 0.4 * engagement:
                    spend = max(rng.normal(p["spend_mu"], p["spend_sigma"]), 0)
                    if spend > 0.5:
                        events.append({
                            "user_id": user_id,
                            "event_timestamp": session_start + timedelta(minutes=rng.uniform(1, 20)),
                            "event_type": "purchase",
                            "session_length_sec": 0.0,
                            "amount_spent": round(spend, 2),
                            "device_type": rng.choice(["mobile", "desktop", "console"]),
                            "country": rng.choice(["US", "UK", "DE", "IN", "BR", "AE", "JP"]),
                        })
                if rng.random() < 0.1:
                    events.append({
                        "user_id": user_id,
                        "event_timestamp": session_start + timedelta(minutes=rng.uniform(1, 30)),
                        "event_type": rng.choice(["level_up", "support_ticket", "invite_sent", "logout"]),
                        "session_length_sec": 0.0,
                        "amount_spent": 0.0,
                        "device_type": rng.choice(["mobile", "desktop", "console"]),
                        "country": rng.choice(["US", "UK", "DE", "IN", "BR", "AE", "JP"]),
                    })

    # churn label: prob increases as engagement decays; sampled once at horizon end
    churn_prob = min(p["churn_base"] + (1 - engagement) * 0.3, 0.97)
    churned = int(rng.random() < churn_prob)
    for e in events:
        e["churned"] = churned
        e["cohort"] = cohort
    return events


def _inject_anomalies(df: pd.DataFrame, n_anomalies: int = 40) -> pd.DataFrame:
    """Inject a small number of behaviorally anomalous events (bot-like bursts, fraud-like spend spikes)."""
    anomaly_users = rng.choice(df["user_id"].unique(), size=min(n_anomalies, df["user_id"].nunique()), replace=False)
    rows = []
    for uid in anomaly_users:
        base_ts = df["event_timestamp"].sample(1, random_state=int(uid)).iloc[0]
        if rng.random() < 0.5:
            # bot-like login burst: dozens of logins within minutes
            for i in range(rng.integers(15, 40)):
                rows.append({
                    "user_id": uid,
                    "event_timestamp": base_ts + timedelta(seconds=int(i * rng.uniform(1, 5))),
                    "event_type": "login",
                    "session_length_sec": rng.uniform(1, 5),
                    "amount_spent": 0.0,
                    "device_type": "mobile",
                    "country": "US",
                    "churned": 0,
                    "cohort": "anomaly_bot",
                })
        else:
            # fraud-like spend spike
            spike = rng.uniform(500, 2000)
            rows.append({
                "user_id": uid,
                "event_timestamp": base_ts,
                "event_type": "purchase",
                "session_length_sec": 0.0,
                "amount_spent": round(spike, 2),
                "device_type": "desktop",
                "country": "US",
                "churned": 0,
                "cohort": "anomaly_fraud",
            })
    if rows:
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    return df


def generate(n_users: int = 3000, horizon_days: int = 60, out_path=None) -> pd.DataFrame:
    logger.info(f"Generating synthetic dataset: n_users={n_users}, horizon_days={horizon_days}")
    cohort_dist = {"whale": 0.03, "engaged": 0.22, "casual": 0.40, "at_risk": 0.25, "churned": 0.10}
    cohorts = rng.choice(list(cohort_dist.keys()), size=n_users, p=list(cohort_dist.values()))
    start = datetime.utcnow() - timedelta(days=horizon_days)

    all_events = []
    for uid in range(1, n_users + 1):
        all_events.extend(_simulate_user_cohort(uid, cohorts[uid - 1], start, horizon_days))

    df = pd.DataFrame(all_events)
    df = _inject_anomalies(df)

    # Introduce a bit of realistic messiness for the cleaning pipeline to handle
    null_idx = df.sample(frac=0.01, random_state=settings.random_seed).index
    df.loc[null_idx, "device_type"] = np.nan
    dup_rows = df.sample(frac=0.005, random_state=settings.random_seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    df = df.sort_values("event_timestamp").reset_index(drop=True)

    out_path = out_path or settings.data_raw_path
    df.to_csv(out_path, index=False)
    logger.success(f"Synthetic dataset written to {out_path} ({len(df):,} rows, {df['user_id'].nunique():,} users)")
    return df


if __name__ == "__main__":
    generate()

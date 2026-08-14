"""
SQLAlchemy ORM models for PlayerPulse persistence layer:
raw events, user features snapshot, and prediction logs
(churn risk, anomaly score, segment) written by the FastAPI service.
"""
from __future__ import annotations
from datetime import datetime
from sqlalchemy import Column, Integer, BigInteger, Float, String, DateTime, JSON, Boolean, Index

from src.db.database import Base


class RawEvent(Base):
    __tablename__ = "raw_events"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    event_timestamp = Column(DateTime, nullable=False)
    event_type = Column(String(50), nullable=False)
    session_length_sec = Column(Float, default=0.0)
    amount_spent = Column(Float, default=0.0)
    device_type = Column(String(30))
    country = Column(String(10))
    cohort = Column(String(30))
    churned = Column(Integer)

    __table_args__ = (Index("ix_raw_events_user_ts", "user_id", "event_timestamp"),)


class PredictionLog(Base):
    """Every prediction served by the API is logged here for monitoring / drift analysis."""
    __tablename__ = "prediction_logs"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    request_timestamp = Column(DateTime, default=datetime.utcnow, index=True)

    churn_probability = Column(Float)
    churn_risk_tier = Column(String(10))          # low / medium / high
    model_name = Column(String(50))
    model_version = Column(String(20))

    is_anomaly = Column(Boolean)
    anomaly_risk = Column(Float)

    segment_id = Column(Integer)
    segment_name = Column(String(50))

    top_risk_factors = Column(JSON)
    features_snapshot = Column(JSON)


class UserFeatureSnapshot(Base):
    """Latest computed feature vector per user, for fast API lookups / batch scoring cache."""
    __tablename__ = "user_feature_snapshots"

    user_id = Column(Integer, primary_key=True)
    computed_at = Column(DateTime, default=datetime.utcnow)
    features = Column(JSON, nullable=False)

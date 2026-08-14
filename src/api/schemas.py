"""
Pydantic request/response schemas for the FastAPI prediction service.
"""
from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


class UserEventFeatures(BaseModel):
    """Raw behavioral inputs the caller supplies for a single user; the service
    derives/aligns these into the trained feature vector."""
    user_id: int
    total_events: float = 0
    n_logins: float = 0
    n_purchases: float = 0
    n_support_tickets: float = 0
    total_spent: float = 0
    avg_spend_per_purchase: float = 0
    avg_session_length: float = 0
    std_session_length: float = 0
    recency_days: float = 0
    tenure_days: float = 1
    events_per_day: float = 0
    spend_per_day: float = 0
    purchase_rate: float = 0
    events_last_7d: float = 0
    spend_last_7d: float = 0
    logins_last_7d: float = 0
    events_last_14d: float = 0
    spend_last_14d: float = 0
    logins_last_14d: float = 0
    events_last_30d: float = 0
    spend_last_30d: float = 0
    logins_last_30d: float = 0
    activity_trend: float = 0

    class Config:
        extra = "allow"  # tolerate extra one-hot encoded / future columns


class RiskFactor(BaseModel):
    feature: str
    impact: float
    direction: str


class ChurnPredictionResponse(BaseModel):
    user_id: int
    churn_probability: float
    churn_risk_tier: str
    model_name: str
    model_version: str
    top_risk_factors: list[RiskFactor] = Field(default_factory=list)


class AnomalyResponse(BaseModel):
    user_id: int
    is_anomaly: bool
    anomaly_risk: float


class SegmentResponse(BaseModel):
    user_id: int
    segment_id: int
    segment_name: str


class FullRiskProfile(BaseModel):
    user_id: int
    churn: ChurnPredictionResponse
    anomaly: AnomalyResponse
    segment: SegmentResponse


class BatchPredictionRequest(BaseModel):
    users: list[UserEventFeatures]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None

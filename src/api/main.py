"""
PlayerPulse AI — FastAPI prediction service.

Endpoints:
  GET  /health                 - liveness/readiness + model status
  POST /predict/churn          - single-user churn probability + risk tier + explanation
  POST /predict/anomaly        - single-user behavioral anomaly flag
  POST /predict/segment        - single-user segment assignment
  POST /predict/full           - combined churn + anomaly + segment risk profile
  POST /predict/batch          - batch churn scoring for many users
  GET  /users/{user_id}/history - recent prediction history for a user (from PostgreSQL)
"""
from __future__ import annotations
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware

from src.config import get_settings
from src.logger import logger
from src.db.database import init_db, get_db_session
from src.db.models import PredictionLog
from src.api.schemas import (
    UserEventFeatures, ChurnPredictionResponse, AnomalyResponse, SegmentResponse,
    FullRiskProfile, BatchPredictionRequest, HealthResponse,
)
from src.api.inference import get_inference_service

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting PlayerPulse API — initializing DB schema & loading models")
    try:
        init_db()
    except Exception as e:
        logger.warning(f"DB init skipped/failed (will retry on first request): {e}")
    get_inference_service()  # warm the model cache at startup
    yield
    logger.info("Shutting down PlayerPulse API")


app = FastAPI(
    title="PlayerPulse AI",
    description="Behavioral Risk, Churn & Anomaly Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _log_prediction(payload: dict):
    try:
        with get_db_session() as db:
            db.add(PredictionLog(
                user_id=payload["user_id"],
                request_timestamp=datetime.utcnow(),
                churn_probability=payload.get("churn_probability"),
                churn_risk_tier=payload.get("churn_risk_tier"),
                model_name=payload.get("model_name"),
                model_version=payload.get("model_version"),
                is_anomaly=payload.get("is_anomaly"),
                anomaly_risk=payload.get("anomaly_risk"),
                segment_id=payload.get("segment_id"),
                segment_name=payload.get("segment_name"),
                top_risk_factors=payload.get("top_risk_factors"),
                features_snapshot=payload.get("features_snapshot"),
            ))
    except Exception as e:
        logger.warning(f"Failed to persist prediction log (non-fatal): {e}")


@app.get("/health", response_model=HealthResponse)
def health():
    svc = get_inference_service()
    return HealthResponse(
        status="ok",
        model_loaded=svc.churn_model is not None,
        model_version=svc.churn_model_version,
    )


@app.post("/predict/churn", response_model=ChurnPredictionResponse)
def predict_churn(payload: UserEventFeatures):
    svc = get_inference_service()
    try:
        result = svc.predict_churn(payload.dict())
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    response = {"user_id": payload.user_id, **result}
    _log_prediction({**response, "features_snapshot": payload.dict()})
    return response


@app.post("/predict/anomaly", response_model=AnomalyResponse)
def predict_anomaly(payload: UserEventFeatures):
    svc = get_inference_service()
    result = svc.predict_anomaly(payload.dict())
    return {"user_id": payload.user_id, **result}


@app.post("/predict/segment", response_model=SegmentResponse)
def predict_segment(payload: UserEventFeatures):
    svc = get_inference_service()
    result = svc.predict_segment(payload.dict())
    return {"user_id": payload.user_id, **result}


@app.post("/predict/full", response_model=FullRiskProfile)
def predict_full(payload: UserEventFeatures):
    svc = get_inference_service()
    data = payload.dict()
    try:
        churn = svc.predict_churn(data)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    anomaly = svc.predict_anomaly(data)
    segment = svc.predict_segment(data)

    response = {
        "user_id": payload.user_id,
        "churn": {"user_id": payload.user_id, **churn},
        "anomaly": {"user_id": payload.user_id, **anomaly},
        "segment": {"user_id": payload.user_id, **segment},
    }
    _log_prediction({
        "user_id": payload.user_id, **churn, **anomaly, **segment,
        "features_snapshot": data,
    })
    return response


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):
    svc = get_inference_service()
    results = []
    for user in request.users:
        data = user.dict()
        try:
            churn = svc.predict_churn(data)
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
        results.append({"user_id": user.user_id, **churn})
    return {"count": len(results), "predictions": results}


@app.get("/users/{user_id}/history")
def user_history(user_id: int, limit: int = 20):
    with get_db_session() as db:
        rows = (
            db.query(PredictionLog)
            .filter(PredictionLog.user_id == user_id)
            .order_by(PredictionLog.request_timestamp.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "request_timestamp": r.request_timestamp,
                "churn_probability": r.churn_probability,
                "churn_risk_tier": r.churn_risk_tier,
                "is_anomaly": r.is_anomaly,
                "segment_name": r.segment_name,
            }
            for r in rows
        ]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host=settings.api_host, port=settings.api_port, reload=True)

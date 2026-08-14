-- Executed automatically by the postgres container on first start (docker-entrypoint-initdb.d).
-- SQLAlchemy's init_db() also creates these via ORM metadata; this file guarantees
-- the DB + extensions exist even if the app container starts first.

CREATE TABLE IF NOT EXISTS raw_events (
    id BIGSERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL,
    event_timestamp TIMESTAMP NOT NULL,
    event_type VARCHAR(50) NOT NULL,
    session_length_sec DOUBLE PRECISION DEFAULT 0,
    amount_spent DOUBLE PRECISION DEFAULT 0,
    device_type VARCHAR(30),
    country VARCHAR(10),
    cohort VARCHAR(30),
    churned INTEGER
);
CREATE INDEX IF NOT EXISTS ix_raw_events_user_ts ON raw_events(user_id, event_timestamp);

CREATE TABLE IF NOT EXISTS prediction_logs (
    id BIGSERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL,
    request_timestamp TIMESTAMP DEFAULT now(),
    churn_probability DOUBLE PRECISION,
    churn_risk_tier VARCHAR(10),
    model_name VARCHAR(50),
    model_version VARCHAR(20),
    is_anomaly BOOLEAN,
    anomaly_risk DOUBLE PRECISION,
    segment_id INTEGER,
    segment_name VARCHAR(50),
    top_risk_factors JSONB,
    features_snapshot JSONB
);
CREATE INDEX IF NOT EXISTS ix_prediction_logs_user ON prediction_logs(user_id);
CREATE INDEX IF NOT EXISTS ix_prediction_logs_ts ON prediction_logs(request_timestamp);

CREATE TABLE IF NOT EXISTS user_feature_snapshots (
    user_id INTEGER PRIMARY KEY,
    computed_at TIMESTAMP DEFAULT now(),
    features JSONB NOT NULL
);

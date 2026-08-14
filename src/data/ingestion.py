"""
Data ingestion layer: reads raw event data from CSV/Parquet or PostgreSQL
and returns a normalized pandas DataFrame ready for validation.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine

from src.config import get_settings
from src.logger import logger

settings = get_settings()


def load_from_file(path: Path | str | None = None) -> pd.DataFrame:
    path = Path(path or settings.data_raw_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data file not found at {path}. Run `python -m src.data.generate_synthetic_data` first."
        )
    logger.info(f"Ingesting raw events from {path}")
    if path.suffix == ".csv":
        df = pd.read_csv(path, parse_dates=["event_timestamp"])
    elif path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file extension: {path.suffix}")
    logger.info(f"Loaded {len(df):,} raw rows, {df['user_id'].nunique():,} unique users")
    return df


def load_from_postgres(query: str | None = None) -> pd.DataFrame:
    engine = create_engine(settings.database_url)
    query = query or "SELECT * FROM raw_events;"
    logger.info("Ingesting raw events from PostgreSQL")
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, parse_dates=["event_timestamp"])
    logger.info(f"Loaded {len(df):,} rows from PostgreSQL")
    return df


def persist_raw_to_postgres(df: pd.DataFrame, table_name: str = "raw_events", if_exists: str = "replace"):
    engine = create_engine(settings.database_url)
    logger.info(f"Persisting {len(df):,} raw rows to PostgreSQL table `{table_name}`")
    df.to_sql(table_name, engine, if_exists=if_exists, index=False, chunksize=5000)
    logger.success("Raw events persisted to PostgreSQL")

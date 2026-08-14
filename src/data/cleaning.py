"""
Data cleaning layer: deduplication, missing-value imputation, type coercion,
outlier handling, and standardization of categorical values.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.logger import logger


class DataCleaner:
    def __init__(self, cap_quantile: float = 0.995):
        self.cap_quantile = cap_quantile
        self._caps: dict[str, float] = {}

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        n_before = len(df)
        df = df.copy()

        # 1. dtype coercion
        df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], errors="coerce")
        df = df.dropna(subset=["event_timestamp", "user_id"])

        # 2. drop exact duplicates
        df = df.drop_duplicates()

        # 3. standardize categorical text
        for col in ["event_type", "device_type", "country", "cohort"]:
            if col in df.columns:
                df[col] = df[col].astype("string").str.strip().str.lower()

        # 4. impute missing categoricals with mode / 'unknown'
        if "device_type" in df.columns:
            mode_val = df["device_type"].mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else "unknown"
            df["device_type"] = df["device_type"].fillna(fill_val)

        # 5. numeric coercion + negative-value fix
        for col in ["amount_spent", "session_length_sec"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            df[col] = df[col].clip(lower=0)

        # 6. outlier capping (winsorization) at configurable quantile per numeric column
        for col in ["amount_spent", "session_length_sec"]:
            cap = df[col].quantile(self.cap_quantile)
            self._caps[col] = cap
            n_capped = (df[col] > cap).sum()
            if n_capped > 0:
                logger.debug(f"Capping {n_capped} outliers in '{col}' at {cap:.2f} (p{self.cap_quantile:.1%})")
            df[col] = df[col].clip(upper=cap)

        n_after = len(df)
        logger.info(f"Cleaning complete: {n_before:,} -> {n_after:,} rows "
                    f"({n_before - n_after:,} removed, {(n_before - n_after) / max(n_before,1):.2%})")
        return df.reset_index(drop=True)

"""
Data validation layer.
Enforces schema, null-fraction thresholds, dtype, and value-range checks
before data proceeds to cleaning/feature engineering. Fails loudly and
informatively rather than silently passing bad data downstream.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import pandas as pd
import numpy as np

from src.config import get_settings
from src.logger import logger

settings = get_settings()


@dataclass
class ValidationReport:
    passed: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_rows: int = 0
    n_cols: int = 0

    def summary(self) -> str:
        lines = [f"ValidationReport(passed={self.passed}, rows={self.n_rows}, cols={self.n_cols})"]
        if self.issues:
            lines.append("ISSUES:")
            lines += [f"  - {i}" for i in self.issues]
        if self.warnings:
            lines.append("WARNINGS:")
            lines += [f"  - {w}" for w in self.warnings]
        return "\n".join(lines)


class DataValidator:
    """Rule-based validator for the raw events dataset."""

    def __init__(self, required_columns=None, max_null_fraction=None):
        self.required_columns = required_columns or settings.get("validation", "required_columns", default=[])
        self.max_null_fraction = max_null_fraction or settings.get("validation", "max_null_fraction", default=0.4)

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        issues, warnings = [], []

        # 1. required columns present
        missing = [c for c in self.required_columns if c not in df.columns]
        if missing:
            issues.append(f"Missing required columns: {missing}")

        # 2. empty dataframe
        if df.empty:
            issues.append("DataFrame is empty.")

        # 3. null-fraction thresholds per column
        if not df.empty:
            null_fracs = df.isna().mean()
            for col, frac in null_fracs.items():
                if frac > self.max_null_fraction:
                    issues.append(f"Column '{col}' exceeds max null fraction: {frac:.2%} > {self.max_null_fraction:.0%}")
                elif frac > 0:
                    warnings.append(f"Column '{col}' has {frac:.2%} nulls")

        # 4. dtype checks
        if "event_timestamp" in df.columns and not np.issubdtype(df["event_timestamp"].dtype, np.datetime64):
            warnings.append("event_timestamp is not datetime64 — will attempt coercion downstream")

        # 5. value range checks
        if "amount_spent" in df.columns:
            neg = (df["amount_spent"] < 0).sum()
            if neg > 0:
                issues.append(f"{neg} rows have negative amount_spent")
        if "session_length_sec" in df.columns:
            neg = (df["session_length_sec"] < 0).sum()
            if neg > 0:
                issues.append(f"{neg} rows have negative session_length_sec")

        # 6. duplicate rows
        dupes = df.duplicated().sum()
        if dupes > 0:
            warnings.append(f"{dupes} exact duplicate rows detected (will be dropped in cleaning)")

        # 7. referential sanity: user_id present & non-null
        if "user_id" in df.columns and df["user_id"].isna().any():
            issues.append("Null user_id values found — cannot attribute events to a user")

        report = ValidationReport(
            passed=len(issues) == 0,
            issues=issues,
            warnings=warnings,
            n_rows=len(df),
            n_cols=len(df.columns),
        )
        logger.info(report.summary())
        return report

    def validate_or_raise(self, df: pd.DataFrame) -> ValidationReport:
        report = self.validate(df)
        if not report.passed:
            raise ValueError(f"Data validation failed:\n{report.summary()}")
        return report

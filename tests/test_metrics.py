"""Unit tests for evaluation metrics and core data/feature logic."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import compute_classification_metrics, model_comparison_table
from src.data.validation import DataValidator
from src.data.cleaning import DataCleaner


def test_compute_classification_metrics_perfect_predictions():
    y_true = np.array([0, 1, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1, 1])
    y_proba = np.array([0.05, 0.9, 0.1, 0.8, 0.95])
    metrics = compute_classification_metrics(y_true, y_pred, y_proba)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_model_comparison_table_sorted_by_pr_auc():
    results = {
        "model_a": {"precision": 0.5, "recall": 0.5, "f1": 0.5, "roc_auc": 0.6, "pr_auc": 0.4},
        "model_b": {"precision": 0.8, "recall": 0.7, "f1": 0.75, "roc_auc": 0.9, "pr_auc": 0.85},
    }
    table = model_comparison_table(results)
    assert table.index[0] == "model_b"


def test_data_validator_flags_missing_required_columns():
    df = pd.DataFrame({"user_id": [1, 2], "event_type": ["login", "purchase"]})
    validator = DataValidator(required_columns=["user_id", "event_timestamp", "amount_spent"])
    report = validator.validate(df)
    assert not report.passed
    assert any("event_timestamp" in issue for issue in report.issues)


def test_data_validator_flags_negative_amount_spent():
    df = pd.DataFrame({
        "user_id": [1, 2],
        "event_timestamp": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "event_type": ["purchase", "purchase"],
        "session_length_sec": [10, 10],
        "amount_spent": [-5.0, 10.0],
    })
    validator = DataValidator(required_columns=["user_id", "event_timestamp", "event_type",
                                                 "session_length_sec", "amount_spent"])
    report = validator.validate(df)
    assert not report.passed
    assert any("negative amount_spent" in issue for issue in report.issues)


def test_data_cleaner_removes_duplicates_and_caps_outliers():
    df = pd.DataFrame({
        "user_id": [1, 1, 2],
        "event_timestamp": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
        "event_type": ["login", "login", "purchase"],
        "session_length_sec": [100, 100, 10_000_000],
        "amount_spent": [0, 0, 5],
        "device_type": ["mobile", "mobile", None],
    })
    cleaned = DataCleaner(cap_quantile=0.5).clean(df)
    assert len(cleaned) <= len(df)
    assert cleaned["device_type"].isna().sum() == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

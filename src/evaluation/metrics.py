"""
Unified evaluation utilities for binary classification (churn) models:
Precision / Recall / F1 / ROC-AUC / PR-AUC, confusion matrix, and a
side-by-side model comparison table used for MLflow logging & the dashboard.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, roc_curve, precision_recall_curve,
    classification_report,
)

from src.logger import logger


def compute_classification_metrics(y_true, y_pred, y_proba) -> dict:
    """Compute the standard metric bundle for a binary classifier."""
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else float("nan"),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics.update({"true_negatives": int(tn), "false_positives": int(fp),
                     "false_negatives": int(fn), "true_positives": int(tp)})
    return metrics


def roc_pr_curves(y_true, y_proba) -> dict:
    fpr, tpr, roc_thresh = roc_curve(y_true, y_proba)
    prec, rec, pr_thresh = precision_recall_curve(y_true, y_proba)
    return {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"precision": prec.tolist(), "recall": rec.tolist()},
    }


def model_comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """results: {model_name: metrics_dict}"""
    df = pd.DataFrame(results).T
    cols = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    df = df[[c for c in cols if c in df.columns]]
    df = df.sort_values("pr_auc", ascending=False)
    logger.info(f"Model comparison:\n{df.round(4).to_string()}")
    return df


def full_report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, zero_division=0)

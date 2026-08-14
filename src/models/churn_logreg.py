"""
Logistic Regression churn model with GridSearchCV hyperparameter tuning
and class-imbalance handling via class_weight='balanced'.
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.logger import logger

settings = get_settings()


def build_and_tune_logreg(X_train, y_train, cv=5, scoring="average_precision"):
    cfg = settings.get("models", "churn", "logistic_regression", default={})
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight=cfg.get("class_weight", "balanced"),
                                    max_iter=cfg.get("max_iter", 1000),
                                    random_state=settings.random_seed)),
    ])
    param_grid = {
        "clf__C": cfg.get("C", [0.01, 0.1, 1, 10]),
    }
    logger.info(f"Tuning Logistic Regression with grid: {param_grid}")
    search = GridSearchCV(pipe, param_grid, cv=cv, scoring=scoring, n_jobs=-1, verbose=0)
    search.fit(X_train, y_train)
    logger.success(f"Best LogReg params: {search.best_params_} | best {scoring}={search.best_score_:.4f}")
    return search.best_estimator_, search.best_params_, search.best_score_

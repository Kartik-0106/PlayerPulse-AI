"""
Ensemble churn models: Random Forest and Gradient Boosting, each tuned
via RandomizedSearchCV (cheaper than exhaustive grid search over larger
hyperparameter spaces), with class-imbalance handling.
"""
from __future__ import annotations
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV

from src.config import get_settings
from src.logger import logger

settings = get_settings()


def build_and_tune_random_forest(X_train, y_train, cv=5, scoring="average_precision", n_iter=15):
    cfg = settings.get("models", "churn", "random_forest", default={})
    base = RandomForestClassifier(
        class_weight=cfg.get("class_weight", "balanced_subsample"),
        random_state=settings.random_seed,
        n_jobs=-1,
    )
    param_dist = {
        "n_estimators": cfg.get("n_estimators", [200, 400]),
        "max_depth": cfg.get("max_depth", [6, 10, 16, None]),
        "min_samples_leaf": cfg.get("min_samples_leaf", [1, 3, 5]),
    }
    logger.info(f"Tuning Random Forest with param distribution: {param_dist}")
    search = RandomizedSearchCV(base, param_dist, n_iter=n_iter, cv=cv, scoring=scoring,
                                 n_jobs=-1, random_state=settings.random_seed, verbose=0)
    search.fit(X_train, y_train)
    logger.success(f"Best RF params: {search.best_params_} | best {scoring}={search.best_score_:.4f}")
    return search.best_estimator_, search.best_params_, search.best_score_


def build_and_tune_gradient_boosting(X_train, y_train, cv=5, scoring="average_precision", n_iter=15):
    cfg = settings.get("models", "churn", "gradient_boosting", default={})
    base = GradientBoostingClassifier(random_state=settings.random_seed)
    param_dist = {
        "n_estimators": cfg.get("n_estimators", [150, 300]),
        "learning_rate": cfg.get("learning_rate", [0.03, 0.1]),
        "max_depth": cfg.get("max_depth", [2, 3, 4]),
    }
    logger.info(f"Tuning Gradient Boosting with param distribution: {param_dist}")
    search = RandomizedSearchCV(base, param_dist, n_iter=n_iter, cv=cv, scoring=scoring,
                                 n_jobs=-1, random_state=settings.random_seed, verbose=0)
    search.fit(X_train, y_train)
    logger.success(f"Best GB params: {search.best_params_} | best {scoring}={search.best_score_:.4f}")
    return search.best_estimator_, search.best_params_, search.best_score_

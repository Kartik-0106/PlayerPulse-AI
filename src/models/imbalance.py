"""
Class-imbalance handling strategies for churn model training: SMOTE
oversampling, random undersampling, or plain class-weighting (handled
inside each model instead). Selected via config `class_imbalance.strategy`.
"""
from __future__ import annotations
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from src.config import get_settings
from src.logger import logger

settings = get_settings()


def resample(X_train, y_train, strategy: str | None = None, sampling_strategy: float | None = None):
    strategy = strategy or settings.get("class_imbalance", "strategy", default="class_weight")
    sampling_strategy = sampling_strategy or settings.get("class_imbalance", "sampling_strategy", default=0.5)

    if strategy == "smote":
        logger.info(f"Applying SMOTE oversampling (sampling_strategy={sampling_strategy})")
        sampler = SMOTE(sampling_strategy=sampling_strategy, random_state=settings.random_seed)
        X_res, y_res = sampler.fit_resample(X_train, y_train)
    elif strategy == "undersample":
        logger.info(f"Applying random undersampling (sampling_strategy={sampling_strategy})")
        sampler = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=settings.random_seed)
        X_res, y_res = sampler.fit_resample(X_train, y_train)
    else:
        logger.info("No resampling applied — relying on model-level class_weight balancing")
        X_res, y_res = X_train, y_train

    logger.info(f"Post-resample class distribution: {dict(zip(*__import__('numpy').unique(y_res, return_counts=True)))}")
    return X_res, y_res

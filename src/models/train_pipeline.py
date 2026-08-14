"""
End-to-end training pipeline orchestrator:

  ingest -> validate -> clean -> feature-engineer -> EDA ->
  [churn: logreg / rf / gb / pytorch-nn, tuned + imbalance-handled] ->
  [anomaly: isolation forest] -> [segmentation: kmeans] ->
  evaluate & compare -> log everything to MLflow -> register best churn model

Run: python -m src.models.train_pipeline
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import mlflow.pytorch
from sklearn.model_selection import train_test_split

from src.config import get_settings
from src.logger import logger
from src.data.ingestion import load_from_file
from src.data.validation import DataValidator
from src.data.cleaning import DataCleaner
from src.features.feature_engineering import FeatureEngineer
from src.eda.analysis import EDAReport
from src.models.imbalance import resample
from src.models.churn_logreg import build_and_tune_logreg
from src.models.churn_rf_gb import build_and_tune_random_forest, build_and_tune_gradient_boosting
from src.models.churn_nn import TorchChurnClassifier
from src.models.anomaly_detection import AnomalyDetector
from src.models.segmentation import UserSegmenter
from src.evaluation.metrics import compute_classification_metrics, model_comparison_table
from src.explainability.shap_explainer import RiskExplainer

settings = get_settings()


def run_data_pipeline() -> pd.DataFrame:
    raw = load_from_file()
    DataValidator().validate_or_raise(raw)
    cleaned = DataCleaner().clean(raw)
    features = FeatureEngineer().full_pipeline(cleaned)
    features.to_parquet(settings.data_processed_path, index=False)
    logger.success(f"Feature table persisted to {settings.data_processed_path}")
    return features


def run_eda(features: pd.DataFrame):
    eda = EDAReport(features, target_col=settings.raw["data"]["target_column"])
    out_dir = settings.root_dir / "artifacts" / "eda"
    eda.save(out_dir)
    return out_dir


def train_and_evaluate_churn_models(features: pd.DataFrame):
    target_col = settings.raw["data"]["target_column"]
    id_col = settings.raw["data"]["id_column"]
    feature_cols = [c for c in features.columns if c not in (target_col, id_col)]

    X = features[feature_cols].astype(float)
    y = features[target_col].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=settings.raw["data"]["test_size"] + settings.raw["data"]["val_size"],
        stratify=y, random_state=settings.random_seed,
    )
    val_frac = settings.raw["data"]["val_size"] / (settings.raw["data"]["test_size"] + settings.raw["data"]["val_size"])
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1 - val_frac, stratify=y_temp, random_state=settings.random_seed
    )
    logger.info(f"Split sizes -> train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    X_train_res, y_train_res = resample(X_train, y_train)

    results = {}
    fitted_models = {}

    with mlflow.start_run(run_name="logistic_regression"):
        model, params, cv_score = build_and_tune_logreg(X_train_res, y_train_res)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = compute_classification_metrics(y_test, pred, proba)
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.sklearn.log_model(model, "model")
        results["logistic_regression"] = metrics
        fitted_models["logistic_regression"] = model
        logger.info(f"LogReg test metrics: {metrics}")

    with mlflow.start_run(run_name="random_forest"):
        model, params, cv_score = build_and_tune_random_forest(X_train_res, y_train_res)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = compute_classification_metrics(y_test, pred, proba)
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.sklearn.log_model(model, "model")
        results["random_forest"] = metrics
        fitted_models["random_forest"] = model
        logger.info(f"RandomForest test metrics: {metrics}")

    with mlflow.start_run(run_name="gradient_boosting"):
        model, params, cv_score = build_and_tune_gradient_boosting(X_train_res, y_train_res)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = compute_classification_metrics(y_test, pred, proba)
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.sklearn.log_model(model, "model")
        results["gradient_boosting"] = metrics
        fitted_models["gradient_boosting"] = model
        logger.info(f"GradientBoosting test metrics: {metrics}")

    with mlflow.start_run(run_name="pytorch_nn"):
        nn_cfg = settings.get("models", "churn", "neural_net", default={})
        model = TorchChurnClassifier(**{k: v for k, v in nn_cfg.items() if k != "hidden_dims"} | {"hidden_dims": nn_cfg.get("hidden_dims")})
        model.fit(X_train_res.values, y_train_res.values, X_val.values, y_val.values)
        proba = model.predict_proba(X_test.values)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = compute_classification_metrics(y_test, pred, proba)
        mlflow.log_params({k: v for k, v in nn_cfg.items()})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        nn_path = settings.model_artifacts_dir / "churn_nn.pt"
        model.save(str(nn_path))
        mlflow.log_artifact(str(nn_path))
        results["pytorch_nn"] = metrics
        fitted_models["pytorch_nn"] = model
        logger.info(f"PyTorch NN test metrics: {metrics}")

    comparison = model_comparison_table(results)
    comparison.to_csv(settings.model_artifacts_dir / "model_comparison.csv")

    best_name = comparison.index[0]
    best_model = fitted_models[best_name]
    logger.success(f"Best churn model selected: {best_name} (PR-AUC={comparison.loc[best_name, 'pr_auc']:.4f})")

    # Register best model in MLflow Model Registry
    with mlflow.start_run(run_name=f"register_{best_name}"):
        mlflow.log_metrics({k: v for k, v in results[best_name].items() if isinstance(v, (int, float))})
        if best_name == "pytorch_nn":
            mlflow.log_artifact(str(nn_path))
        else:
            mlflow.sklearn.log_model(
                best_model, "model",
                registered_model_name=settings.mlflow_registry_model_name,
            )

    # Explainability on best model (skip for NN — SHAP path handled separately at inference time)
    if best_name != "pytorch_nn":
        explainer = RiskExplainer(best_model.named_steps.get("clf", best_model) if hasattr(best_model, "named_steps") else best_model,
                                   feature_names=feature_cols, background=X_train)
        global_imp = explainer.global_importance(X_train)
        global_imp.to_csv(settings.model_artifacts_dir / "global_feature_importance.csv")
        logger.info(f"Top drivers of churn:\n{global_imp.head(10)}")

    return {
        "comparison": comparison,
        "results": results,
        "best_model_name": best_name,
        "best_model": best_model,
        "fitted_models": fitted_models,
        "feature_cols": feature_cols,
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
    }


def train_anomaly_detector(features: pd.DataFrame, feature_cols: list[str]):
    with mlflow.start_run(run_name="isolation_forest_anomaly"):
        detector = AnomalyDetector()
        scored = detector.fit_score(features[feature_cols])
        n_anomalies = scored["is_anomaly"].sum()
        mlflow.log_param("contamination", detector.contamination)
        mlflow.log_metric("n_anomalies_flagged", int(n_anomalies))
        mlflow.sklearn.log_model(detector.model, "isolation_forest_model")
        logger.success(f"Isolation Forest flagged {n_anomalies:,} / {len(features):,} users as anomalous")
        return detector, scored


def train_segmentation(features: pd.DataFrame, feature_cols: list[str]):
    with mlflow.start_run(run_name="kmeans_segmentation"):
        segmenter = UserSegmenter()
        best_k = segmenter.find_best_k(features[feature_cols])
        segmenter.fit(features[feature_cols], k=best_k)
        labels = segmenter.predict(features[feature_cols])
        profile = segmenter.segment_profile(features[feature_cols], labels)
        mlflow.log_param("k", best_k)
        mlflow.log_metric("silhouette_score", segmenter.silhouette_scores_[best_k])
        profile.to_csv(settings.model_artifacts_dir / "segment_profiles.csv")
        mlflow.log_artifact(str(settings.model_artifacts_dir / "segment_profiles.csv"))
        logger.success(f"Segmentation complete: k={best_k}\n{profile[['segment_size','segment_name']]}")
        return segmenter, labels, profile


def main():
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    logger.info("=== STAGE 1/5: Data pipeline (ingest -> validate -> clean -> features) ===")
    features = run_data_pipeline()

    logger.info("=== STAGE 2/5: Exploratory & statistical analysis ===")
    run_eda(features)

    logger.info("=== STAGE 3/5: Churn model training, tuning & comparison ===")
    churn_results = train_and_evaluate_churn_models(features)

    logger.info("=== STAGE 4/5: Behavioral anomaly detection ===")
    detector, anomaly_scores = train_anomaly_detector(features, churn_results["feature_cols"])

    logger.info("=== STAGE 5/5: User segmentation ===")
    segmenter, seg_labels, seg_profile = train_segmentation(features, churn_results["feature_cols"])

    # --- Persist local-fallback artifacts consumed directly by the FastAPI service ---
    # (in addition to MLflow registry, so the API can start even if MLflow is briefly unavailable)
    best_model_name = churn_results["best_model_name"]
    if best_model_name != "pytorch_nn":
        joblib.dump(churn_results["best_model"],
                    settings.model_artifacts_dir / "churn_model_fallback.joblib")
    (settings.model_artifacts_dir / "feature_columns.json").write_text(
        json.dumps(churn_results["feature_cols"])
    )
    joblib.dump({"scaler": detector.scaler, "model": detector.model},
                settings.model_artifacts_dir / "anomaly_detector.joblib")
    joblib.dump({"scaler": segmenter.scaler, "model": segmenter.model,
                 "segment_names": seg_profile["segment_name"].to_dict()},
                settings.model_artifacts_dir / "segmenter.joblib")

    logger.success("Training pipeline complete. Artifacts in ./artifacts, experiments tracked in MLflow.")
    return {
        "churn": churn_results,
        "anomaly": (detector, anomaly_scores),
        "segmentation": (segmenter, seg_labels, seg_profile),
    }


if __name__ == "__main__":
    main()

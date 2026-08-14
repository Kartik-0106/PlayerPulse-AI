"""
Centralized configuration management.
Loads YAML config + environment variables (.env) into a single settings object.
"""
import os
from pathlib import Path
from functools import lru_cache
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


class Settings:
    """Single source of truth for app configuration."""

    def __init__(self):
        self.raw: Dict[str, Any] = _load_yaml(ROOT_DIR / "config" / "config.yaml")

        # --- Environment / secrets ---
        self.env = os.getenv("ENV", "development")
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        self.random_seed = int(os.getenv("RANDOM_SEED", self.raw["app"]["random_seed"]))

        self.database_url = os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg2://playerpulse:playerpulse@localhost:5432/playerpulse",
        )

        self.mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        self.mlflow_experiment_name = os.getenv(
            "MLFLOW_EXPERIMENT_NAME", self.raw["mlflow"]["experiment_name"]
        )
        self.mlflow_registry_model_name = self.raw["mlflow"]["registry_model_name"]

        self.api_host = os.getenv("API_HOST", "0.0.0.0")
        self.api_port = int(os.getenv("API_PORT", 8000))
        self.model_stage = os.getenv("MODEL_STAGE", "Production")

        # --- Paths ---
        self.root_dir = ROOT_DIR
        self.data_raw_path = ROOT_DIR / self.raw["data"]["raw_path"]
        self.data_processed_path = ROOT_DIR / self.raw["data"]["processed_path"]
        self.model_artifacts_dir = ROOT_DIR / "artifacts"
        self.model_artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.data_raw_path.parent.mkdir(parents=True, exist_ok=True)
        self.data_processed_path.parent.mkdir(parents=True, exist_ok=True)

    def __getitem__(self, key):
        return self.raw[key]

    def get(self, *keys, default=None):
        node = self.raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node


@lru_cache
def get_settings() -> Settings:
    return Settings()

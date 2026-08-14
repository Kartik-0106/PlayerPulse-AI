"""
Explainable risk insights: SHAP-based feature attribution for tree/linear
churn models, plus a lightweight rule-based fallback explainer (used for
the PyTorch model or when SHAP is unavailable/too slow for real-time API calls).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.logger import logger

try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False


class RiskExplainer:
    def __init__(self, model, feature_names: list[str], background: pd.DataFrame | None = None):
        self.model = model
        self.feature_names = feature_names
        self.background = background
        self._shap_explainer = None

        if _SHAP_AVAILABLE:
            try:
                if hasattr(model, "predict_proba") and hasattr(model, "estimators_"):
                    self._shap_explainer = shap.TreeExplainer(model)
                elif background is not None:
                    self._shap_explainer = shap.KernelExplainer(
                        lambda x: model.predict_proba(x)[:, 1],
                        shap.sample(background, min(50, len(background))),
                    )
            except Exception as e:
                logger.warning(f"SHAP explainer init failed, falling back to rule-based: {e}")
                self._shap_explainer = None

    def explain_instance(self, x_row: pd.DataFrame, top_n: int = 5) -> list[dict]:
        """Returns top_n features driving the prediction for a single user, with direction."""
        if self._shap_explainer is not None:
            try:
                shap_values = self._shap_explainer.shap_values(x_row)
                values = shap_values[1][0] if isinstance(shap_values, list) else np.asarray(shap_values)[0]
                pairs = sorted(zip(self.feature_names, values), key=lambda p: abs(p[1]), reverse=True)[:top_n]
                return [{"feature": f, "impact": float(v), "direction": "increases_risk" if v > 0 else "decreases_risk"}
                        for f, v in pairs]
            except Exception as e:
                logger.warning(f"SHAP explanation failed, using rule-based fallback: {e}")

        return self._rule_based_explanation(x_row, top_n)

    def _rule_based_explanation(self, x_row: pd.DataFrame, top_n: int) -> list[dict]:
        """Heuristic explanation: flags extreme feature values (z-score vs background) as risk drivers."""
        if self.background is None or self.background.empty:
            return []
        mu = self.background[self.feature_names].mean()
        sigma = self.background[self.feature_names].std().replace(0, 1)
        z = ((x_row[self.feature_names].iloc[0] - mu) / sigma).fillna(0)

        risk_directions = {
            "recency_days": 1, "n_support_tickets": 1, "std_session_length": 1,
            "events_per_day": -1, "spend_per_day": -1, "total_spent": -1,
            "activity_trend": -1, "avg_session_length": -1, "n_logins": -1,
        }
        scored = []
        for f in self.feature_names:
            direction_hint = risk_directions.get(f, 0)
            impact = z[f] * direction_hint if direction_hint != 0 else abs(z[f]) * np.sign(z[f])
            scored.append((f, impact))
        scored = sorted(scored, key=lambda p: abs(p[1]), reverse=True)[:top_n]
        return [{"feature": f, "impact": float(v), "direction": "increases_risk" if v > 0 else "decreases_risk"}
                for f, v in scored]

    def global_importance(self, X_sample: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
        if hasattr(self.model, "feature_importances_"):
            imp = pd.Series(self.model.feature_importances_, index=self.feature_names)
            return imp.sort_values(ascending=False).head(top_n).to_frame("importance")
        if hasattr(self.model, "coef_"):
            imp = pd.Series(np.abs(self.model.coef_[0]), index=self.feature_names)
            return imp.sort_values(ascending=False).head(top_n).to_frame("importance")
        return pd.DataFrame()

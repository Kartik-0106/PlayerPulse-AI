"""
Exploratory data analysis & statistical analysis utilities.
Produces summary statistics, distribution diagnostics, correlation analysis,
and hypothesis tests comparing churned vs retained users — used both in
notebooks/dashboard and logged as MLflow artifacts during training.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.logger import logger


class EDAReport:
    """Computes and serializes an exploratory/statistical analysis report on the feature table."""

    def __init__(self, df: pd.DataFrame, target_col: str = "churned"):
        self.df = df
        self.target_col = target_col

    def describe(self) -> pd.DataFrame:
        return self.df.describe(include="all").transpose()

    def missingness(self) -> pd.Series:
        return self.df.isna().mean().sort_values(ascending=False)

    def class_balance(self) -> dict:
        if self.target_col not in self.df.columns:
            return {}
        counts = self.df[self.target_col].value_counts(normalize=True).to_dict()
        return {str(k): float(v) for k, v in counts.items()}

    def correlation_with_target(self, numeric_cols: list[str] | None = None) -> pd.Series:
        if self.target_col not in self.df.columns:
            return pd.Series(dtype=float)
        numeric_cols = numeric_cols or self.df.select_dtypes(include=np.number).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c != self.target_col]
        corrs = self.df[numeric_cols + [self.target_col]].corr()[self.target_col].drop(self.target_col)
        return corrs.sort_values(key=lambda s: s.abs(), ascending=False)

    def group_ttests(self, numeric_cols: list[str] | None = None) -> pd.DataFrame:
        """Welch's t-test per numeric feature: churned vs retained users."""
        if self.target_col not in self.df.columns:
            return pd.DataFrame()
        numeric_cols = numeric_cols or self.df.select_dtypes(include=np.number).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c != self.target_col]

        rows = []
        churned = self.df[self.df[self.target_col] == 1]
        retained = self.df[self.df[self.target_col] == 0]
        for col in numeric_cols:
            a, b = churned[col].dropna(), retained[col].dropna()
            if len(a) < 2 or len(b) < 2:
                continue
            t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
            rows.append({
                "feature": col,
                "mean_churned": a.mean(),
                "mean_retained": b.mean(),
                "t_stat": t_stat,
                "p_value": p_val,
                "significant_at_0.05": p_val < 0.05,
            })
        return pd.DataFrame(rows).sort_values("p_value")

    def chi_square_categorical(self, cat_cols: list[str]) -> pd.DataFrame:
        """Chi-square test of independence for categorical features vs churn."""
        if self.target_col not in self.df.columns:
            return pd.DataFrame()
        rows = []
        for col in cat_cols:
            if col not in self.df.columns:
                continue
            contingency = pd.crosstab(self.df[col], self.df[self.target_col])
            if contingency.shape[0] < 2:
                continue
            chi2, p, dof, _ = stats.chi2_contingency(contingency)
            rows.append({"feature": col, "chi2": chi2, "dof": dof, "p_value": p, "significant_at_0.05": p < 0.05})
        return pd.DataFrame(rows).sort_values("p_value")

    def full_report(self) -> dict:
        report = {
            "n_rows": len(self.df),
            "n_cols": self.df.shape[1],
            "class_balance": self.class_balance(),
            "missingness_top10": self.missingness().head(10).to_dict(),
            "target_correlations_top10": self.correlation_with_target().head(10).to_dict(),
        }
        logger.info(f"EDA summary: {json.dumps(report, default=str, indent=2)}")
        return report

    def save(self, out_dir: Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.describe().to_csv(out_dir / "describe.csv")
        self.correlation_with_target().to_csv(out_dir / "target_correlations.csv")
        self.group_ttests().to_csv(out_dir / "group_ttests.csv", index=False)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(self.full_report(), f, default=str, indent=2)
        logger.info(f"EDA artifacts saved to {out_dir}")

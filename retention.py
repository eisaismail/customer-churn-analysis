"""Out-of-fold review capacity for the IBM sample. Run from repository root."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = ["Contract", "InternetService", "TechSupport", "OnlineSecurity"]
REQUIRED = ["customerID", "Churn", *NUMERIC, *CATEGORICAL]


def capacity_metrics(y, score, budgets=(5, 10, 20), seed=42):
    """Return deterministic ranking metrics for fixed review budgets."""
    y = np.asarray(y)
    score = np.asarray(score)
    if y.ndim != 1 or score.ndim != 1 or len(y) != len(score) or len(y) == 0:
        raise ValueError("Labels and scores must be non-empty aligned vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(score).all():
        raise ValueError("Labels must be binary and scores must be finite")

    ranking = np.lexsort((np.random.default_rng(seed).permutation(len(y)), -score))
    prevalence = y.mean()
    rows = []
    for pct in budgets:
        n = len(y) * pct // 100
        if not 0 < n <= len(y):
            raise ValueError("Each budget must select at least one record")
        hits = int(y[ranking[:n]].sum())
        expected = n * prevalence
        rows.append({
            "budget_pct": pct,
            "reviewed": n,
            "recorded_churn": hits,
            "expected_random": expected,
            "lift": hits / expected,
        })
    return rows


def evaluate(df):
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.customerID.isna().any() or not df.customerID.is_unique:
        raise ValueError("Require one record per customer")
    if not df.Churn.isin(["Yes", "No"]).all():
        raise ValueError("Invalid label")
    if df[NUMERIC + CATEGORICAL].isna().any().any():
        raise ValueError("Predictors must not contain missing values")
    y = (df.Churn == "Yes").astype(int).to_numpy()
    features = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("plans", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    model = make_pipeline(features, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    score = cross_val_predict(model, df[NUMERIC + CATEGORICAL], y, cv=folds,
                              method="predict_proba")[:, 1]
    return capacity_metrics(y, score)


def print_metrics(rows):
    for row in rows:
        print(
            f"{row['budget_pct']}% | {row['reviewed']} | "
            f"{row['recorded_churn']} | {row['expected_random']:.1f} | "
            f"{row['lift']:.2f}x"
        )


if __name__ == "__main__":
    print_metrics(evaluate(pd.read_csv("Telco-Customer-Churn.csv")))

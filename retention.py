"""Out-of-fold review capacity for the IBM sample. Run from repository root."""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def evaluate(df):
    if df.customerID.isna().any() or not df.customerID.is_unique:
        raise ValueError("Require one record per customer")
    if not df.Churn.isin(["Yes", "No"]).all():
        raise ValueError("Invalid label")
    y = (df.Churn == "Yes").astype(int).to_numpy()
    numeric = ["tenure", "MonthlyCharges"]
    categorical = ["Contract", "InternetService", "TechSupport", "OnlineSecurity"]
    features = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("plans", OneHotEncoder(handle_unknown="ignore"), categorical)])
    model = make_pipeline(features, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    score = cross_val_predict(model, df[numeric+categorical], y, cv=folds,
                              method="predict_proba")[:, 1]
    ranking = np.lexsort((np.random.default_rng(42).permutation(len(y)), -score))
    for pct in [5, 10, 20]:
        n = len(y)*pct//100
        hits = y[ranking[:n]].sum()
        print(f"{pct}% | {n} | {hits} | {n*y.mean():.1f} | {hits/n/y.mean():.2f}x")


if __name__ == "__main__":
    evaluate(pd.read_csv("Telco-Customer-Churn.csv"))

"""
ml_models.py
------------
Simple, explainable predictive analytics. Given a target column, we build a
small regression model from the other numeric/categorical columns and report
MAE / RMSE / R2 on a held-out test split. Intentionally uses plain
scikit-learn (+ optional XGBoost) rather than a pipeline framework, so every
step is easy to point to and explain in an interview.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


MODELS = {
    "linear_regression": LinearRegression,
    "random_forest": lambda: RandomForestRegressor(n_estimators=200, random_state=42),
}
if HAS_XGBOOST:
    MODELS["xgboost"] = lambda: XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42
    )


def _prepare_features(df: pd.DataFrame, target: str):
    """Encode categorical columns as simple label-encoded integers."""
    data = df.copy()

    # Drop columns that are clearly identifiers or dates - not useful raw features
    drop_like = [c for c in data.columns if "id" in c.lower() or "date" in c.lower()]
    feature_cols = [c for c in data.columns if c != target and c not in drop_like]

    X = data[feature_cols].copy()
    for col in X.select_dtypes(include="object").columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    X = X.fillna(0)

    y = data[target]
    return X, y, feature_cols


def train_and_predict(df: pd.DataFrame, target: str, model_name: str = "random_forest") -> dict:
    """Train a regression model on `target` and return metrics + predictions."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset")
    if not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError("Target column must be numeric for regression")

    X, y, feature_cols = _prepare_features(df, target)
    if len(X) < 10:
        raise ValueError("Not enough rows to train a model (need at least 10)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_name = model_name if model_name in MODELS else "random_forest"
    model = MODELS[model_name]()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    # Predict on the next "period" using the average feature row (simple, explainable demo)
    next_period_pred = float(model.predict(X.tail(1))[0])

    feature_importance = {}
    if hasattr(model, "feature_importances_"):
        feature_importance = {
            col: round(float(imp), 4)
            for col, imp in zip(feature_cols, model.feature_importances_)
        }

    return {
        "model_used": model_name,
        "target": target,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 3),
        "sample_predictions": [
            {"actual": round(float(a), 2), "predicted": round(float(p), 2)}
            for a, p in list(zip(y_test.tolist(), y_pred.tolist()))[:10]
        ],
        "next_period_prediction": round(next_period_pred, 2),
        "feature_importance": feature_importance,
        "available_models": list(MODELS.keys()),
    }

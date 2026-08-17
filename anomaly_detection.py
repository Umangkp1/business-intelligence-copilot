"""
anomaly_detection.py
---------------------
Flags unusual rows (e.g. abnormally large orders) using Isolation Forest,
then explains each anomaly in a plain-language sentence.
"""

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder


def detect_anomalies(df: pd.DataFrame, roles: dict, contamination: float = 0.03) -> dict:
    numeric_cols = roles.get("numeric_columns", [])
    numeric_cols = [c for c in numeric_cols if "id" not in c.lower()]

    if len(numeric_cols) < 1:
        return {"anomaly_count": 0, "normal_count": len(df), "anomalies": []}

    X = df[numeric_cols].fillna(0)

    model = IsolationForest(contamination=contamination, random_state=42)
    preds = model.fit_predict(X)  # -1 = anomaly, 1 = normal
    scores = model.decision_function(X)

    result_df = df.copy()
    result_df["_is_anomaly"] = preds == -1
    result_df["_anomaly_score"] = scores

    anomalies = result_df[result_df["_is_anomaly"]].copy()
    anomalies = anomalies.sort_values("_anomaly_score").head(25)

    rev_col = roles.get("revenue_column")
    qty_col = roles.get("quantity_column")
    product_col = roles.get("product_column")

    explained = []
    for _, row in anomalies.iterrows():
        reason_parts = []
        if qty_col and row[qty_col] > df[qty_col].mean() + 2 * df[qty_col].std():
            reason_parts.append("unusually high quantity")
        if rev_col and row[rev_col] > df[rev_col].mean() + 2 * df[rev_col].std():
            reason_parts.append("unusually high revenue")
        if not reason_parts:
            reason_parts.append("statistically unusual combination of values")

        explained.append({
            "details": {
                k: (str(v) if not isinstance(v, (int, float, bool)) else v)
                for k, v in row.drop(labels=["_is_anomaly", "_anomaly_score"]).items()
            },
            "product": str(row[product_col]) if product_col else None,
            "reason": "Flagged due to " + " and ".join(reason_parts) + ".",
        })

    return {
        "anomaly_count": int(result_df["_is_anomaly"].sum()),
        "normal_count": int((~result_df["_is_anomaly"]).sum()),
        "anomalies": explained,
        "chart_data": [
            {
                "x": float(row[numeric_cols[0]]),
                "y": float(row[numeric_cols[1]]) if len(numeric_cols) > 1 else float(row[numeric_cols[0]]),
                "is_anomaly": bool(row["_is_anomaly"]),
            }
            for _, row in result_df.sample(min(400, len(result_df)), random_state=1).iterrows()
        ],
    }

"""
data_processor.py
------------------
Everything related to loading a raw file (CSV/Excel) and turning it into a
clean pandas DataFrame, plus simple profiling info (rows, columns, missing
values, duplicates, dtypes). Kept intentionally simple: a handful of small
functions instead of a class-heavy pipeline.
"""

import io
import pandas as pd


def load_dataframe(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file into a DataFrame."""
    if filename.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        df = pd.read_csv(io.BytesIO(file_bytes))
    return df


def profile_dataframe(df: pd.DataFrame) -> dict:
    """Return basic profiling info used by the Upload page."""
    missing = df.isnull().sum()
    dtypes = df.dtypes.astype(str)

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "dtypes": dtypes.to_dict(),
        "missing_values": {col: int(v) for col, v in missing.items() if v > 0},
        "total_missing": int(missing.sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "preview": df.head(10).fillna("").to_dict(orient="records"),
    }


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Very simple, explainable cleaning pipeline:
    1. Drop exact duplicate rows
    2. Try to parse a Date column if present
    3. Fill missing numeric values with the column median
    4. Fill missing text values with "Unknown"
    """
    clean = df.copy()
    clean = clean.drop_duplicates()

    for col in clean.columns:
        if "date" in col.lower():
            clean[col] = pd.to_datetime(clean[col], errors="coerce")

    numeric_cols = clean.select_dtypes(include="number").columns
    for col in numeric_cols:
        if clean[col].isnull().any():
            clean[col] = clean[col].fillna(clean[col].median())

    text_cols = clean.select_dtypes(include="object").columns
    for col in text_cols:
        if clean[col].isnull().any():
            clean[col] = clean[col].fillna("Unknown")

    return clean


def detect_column_roles(df: pd.DataFrame) -> dict:
    """
    Very small heuristic column classifier used across the app so we don't
    hard-code column names like "Revenue" everywhere.
    """
    numeric_cols = list(df.select_dtypes(include="number").columns)
    date_cols = [c for c in df.columns if "date" in c.lower()]
    category_cols = [
        c for c in df.select_dtypes(include="object").columns if c not in date_cols
    ]

    def find(keywords):
        for c in df.columns:
            if any(k in c.lower() for k in keywords):
                return c
        return None

    return {
        "numeric_columns": numeric_cols,
        "date_columns": date_cols,
        "category_columns": category_cols,
        "revenue_column": find(["revenue", "sales", "amount", "total"]),
        "quantity_column": find(["quantity", "qty", "units"]),
        "product_column": find(["product", "item"]),
        "region_column": find(["region", "location", "state", "country"]),
        "customer_column": find(["customer", "client"]),
        "category_column": find(["category", "segment"]),
        "date_column": date_cols[0] if date_cols else None,
    }

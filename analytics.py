"""
analytics.py
------------
KPI generation, exploratory data analysis (EDA), and trend analysis.
Every function takes a clean DataFrame (+ column roles) and returns plain
dicts/lists that are easy to serialize to JSON and easy to explain.
"""

import numpy as np
import pandas as pd


def calculate_kpis(df: pd.DataFrame, roles: dict) -> dict:
    """Top-level KPI cards shown on the Overview dashboard."""
    rev_col = roles.get("revenue_column")
    cust_col = roles.get("customer_column")
    date_col = roles.get("date_column")

    total_revenue = float(df[rev_col].sum()) if rev_col else 0.0
    total_orders = int(len(df))
    total_customers = int(df[cust_col].nunique()) if cust_col else 0
    avg_order_value = round(total_revenue / total_orders, 2) if total_orders else 0.0

    growth_pct = 0.0
    if rev_col and date_col and date_col in df.columns:
        monthly = df.dropna(subset=[date_col]).copy()
        monthly["month"] = pd.to_datetime(monthly[date_col]).dt.to_period("M")
        by_month = monthly.groupby("month")[rev_col].sum().sort_index()
        if len(by_month) >= 2:
            prev, last = by_month.iloc[-2], by_month.iloc[-1]
            if prev > 0:
                growth_pct = round(((last - prev) / prev) * 100, 1)

    return {
        "total_revenue": round(total_revenue, 2),
        "total_orders": total_orders,
        "total_customers": total_customers,
        "avg_order_value": avg_order_value,
        "growth_pct": growth_pct,
    }


def revenue_trend(df: pd.DataFrame, roles: dict) -> list:
    """Monthly revenue trend for the line chart."""
    rev_col, date_col = roles.get("revenue_column"), roles.get("date_column")
    if not (rev_col and date_col):
        return []
    data = df.dropna(subset=[date_col]).copy()
    data["month"] = pd.to_datetime(data[date_col]).dt.strftime("%Y-%m")
    trend = data.groupby("month")[rev_col].sum().round(2).reset_index()
    return trend.rename(columns={rev_col: "revenue", "month": "month"}).to_dict("records")


def breakdown_by(df: pd.DataFrame, group_col: str, value_col: str, top_n: int = None) -> list:
    """Generic 'sum value_col grouped by group_col' used for category/region/product charts."""
    if not group_col or not value_col or group_col not in df.columns:
        return []
    result = (
        df.groupby(group_col)[value_col].sum().round(2).sort_values(ascending=False)
    )
    if top_n:
        result = result.head(top_n)
    return [{"name": str(k), "value": float(v)} for k, v in result.items()]


def summary_statistics(df: pd.DataFrame) -> dict:
    """Numeric summary stats table for the Analytics page."""
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return {}
    desc = numeric.describe().round(2)
    return desc.to_dict()


def correlation_matrix(df: pd.DataFrame) -> dict:
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return {}
    corr = numeric.corr().round(2)
    return corr.to_dict()


def category_distribution(df: pd.DataFrame, col: str) -> list:
    if not col or col not in df.columns:
        return []
    counts = df[col].value_counts().head(10)
    return [{"name": str(k), "value": int(v)} for k, v in counts.items()]


def generate_insights(df: pd.DataFrame, roles: dict, kpis: dict) -> list:
    """Small set of rule-based 'insights' shown on the Overview page (no LLM needed)."""
    insights = []
    rev_col, cat_col, region_col, product_col = (
        roles.get("revenue_column"),
        roles.get("category_column"),
        roles.get("region_column"),
        roles.get("product_column"),
    )

    if kpis["growth_pct"] > 0:
        insights.append(f"Revenue grew {kpis['growth_pct']}% versus the previous month.")
    elif kpis["growth_pct"] < 0:
        insights.append(f"Revenue dropped {abs(kpis['growth_pct'])}% versus the previous month.")

    if product_col and rev_col:
        top_product = df.groupby(product_col)[rev_col].sum().idxmax()
        insights.append(f"'{top_product}' is the top revenue-generating product.")

    if region_col and rev_col:
        top_region = df.groupby(region_col)[rev_col].sum().idxmax()
        insights.append(f"The '{top_region}' region contributes the most revenue.")

    if cat_col and rev_col:
        top_cat = df.groupby(cat_col)[rev_col].sum().idxmax()
        insights.append(f"'{top_cat}' is the strongest performing category.")

    insights.append(f"Average order value is ${kpis['avg_order_value']}.")
    return insights

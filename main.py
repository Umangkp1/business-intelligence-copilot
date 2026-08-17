"""
main.py
-------
FastAPI entry point. Holds the current dataset in memory (simple global
variable - deliberately not a database, so the whole flow stays easy to
explain: Upload -> Clean -> Analyze -> Ask -> Predict).

Run with:  uvicorn main:app --reload --port 8000
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pathlib import Path
import pandas as pd
import io

import auth
import data_processor
import analytics
import ml_models
import anomaly_detection
import llm_service
import report_generator

app = FastAPI(title="Business Intelligence Copilot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Require a valid login (Authorization: Bearer <token>) for every data
# endpoint below. Only /api/health and /api/auth/* stay public.
RequireUser = Depends(auth.get_current_user)

# ---------------------------------------------------------------------------
# In-memory "database". Starts pre-loaded with the sample dataset so the
# dashboard works immediately, per the spec.
# ---------------------------------------------------------------------------
STATE = {"df": None, "roles": None, "filename": None}

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_PATH = BASE_DIR.parent / "sample_data" / "sample_sales_data.csv"


def _load_sample():
    df = pd.read_csv(SAMPLE_DATA_PATH)
    df = data_processor.clean_dataframe(df)
    STATE["df"] = df
    STATE["roles"] = data_processor.detect_column_roles(df)
    STATE["filename"] = "sample_sales_data.csv"


try:
    _load_sample()
except Exception as exc:
    # Allow the app to start even if the sample data path differs in some
    # deployment - the dashboard will just show its "no dataset" empty state
    # until a file is uploaded.
    print(f"[startup] Could not preload sample dataset from {SAMPLE_DATA_PATH}: {exc}")


def get_df() -> pd.DataFrame:
    if STATE["df"] is None:
        raise HTTPException(status_code=400, detail="No dataset loaded yet. Upload a file first.")
    return STATE["df"]


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
class RegisterRequest(BaseModel):
    name: str = ""
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


@app.post("/api/auth/register")
def register(payload: RegisterRequest):
    try:
        user = auth.create_user(payload.name, payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"token": auth.issue_token(user), "user": auth.public_user(user)}


@app.post("/api/auth/login")
def login(payload: LoginRequest):
    user = auth.verify_user(payload.email, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    return {"token": auth.issue_token(user), "user": auth.public_user(user)}


@app.get("/api/auth/me")
def me(current_user: dict = RequireUser):
    return {"user": current_user}


# ---------------------------------------------------------------------------
# Upload & profiling
# ---------------------------------------------------------------------------
@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...), current_user: dict = RequireUser):
    contents = await file.read()
    try:
        raw_df = data_processor.load_dataframe(contents, file.filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read file: {exc}")

    profile = data_processor.profile_dataframe(raw_df)
    clean_df = data_processor.clean_dataframe(raw_df)

    STATE["df"] = clean_df
    STATE["roles"] = data_processor.detect_column_roles(clean_df)
    STATE["filename"] = file.filename

    return {"filename": file.filename, "profile": profile, "roles": STATE["roles"]}


@app.get("/api/dataset/status")
def dataset_status(current_user: dict = RequireUser):
    if STATE["df"] is None:
        return {"loaded": False}
    df = STATE["df"]
    return {
        "loaded": True,
        "filename": STATE["filename"],
        "rows": len(df),
        "columns": len(df.columns),
        "roles": STATE["roles"],
    }


# ---------------------------------------------------------------------------
# Dashboard / Overview
# ---------------------------------------------------------------------------
@app.get("/api/dashboard")
def dashboard(current_user: dict = RequireUser):
    df, roles = get_df(), STATE["roles"]
    kpis = analytics.calculate_kpis(df, roles)
    top_products = analytics.breakdown_by(df, roles.get("product_column"), roles.get("revenue_column"), top_n=5)
    top_regions = analytics.breakdown_by(df, roles.get("region_column"), roles.get("revenue_column"), top_n=5)
    by_category = analytics.breakdown_by(df, roles.get("category_column"), roles.get("revenue_column"))
    trend = analytics.revenue_trend(df, roles)
    customer_dist = analytics.category_distribution(df, roles.get("customer_column"))
    insights = analytics.generate_insights(df, roles, kpis)

    return {
        "kpis": kpis,
        "revenue_trend": trend,
        "by_category": by_category,
        "by_region": analytics.breakdown_by(df, roles.get("region_column"), roles.get("revenue_column")),
        "top_products": top_products,
        "customer_distribution": customer_dist[:8],
        "insights": insights,
    }


# ---------------------------------------------------------------------------
# Analytics / EDA
# ---------------------------------------------------------------------------
@app.get("/api/analytics")
def analytics_page(current_user: dict = RequireUser):
    df, roles = get_df(), STATE["roles"]
    return {
        "summary_statistics": analytics.summary_statistics(df),
        "correlation": analytics.correlation_matrix(df),
        "missing_values": {c: int(v) for c, v in df.isnull().sum().items() if v > 0},
        "roles": roles,
        "category_distribution": {
            c: analytics.category_distribution(df, c) for c in roles.get("category_columns", [])[:3]
        },
    }


@app.get("/api/analytics/chart")
def analytics_chart(x: str = Query(...), y: str = Query(None), current_user: dict = RequireUser):
    df = get_df()
    if x not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column '{x}' not found")

    if y and y in df.columns:
        grouped = df.groupby(x)[y].sum().round(2).sort_values(ascending=False).head(20)
        return [{"name": str(k), "value": float(v)} for k, v in grouped.items()]

    counts = df[x].value_counts().head(20)
    return [{"name": str(k), "value": int(v)} for k, v in counts.items()]


# ---------------------------------------------------------------------------
# AI Copilot
# ---------------------------------------------------------------------------
class CopilotRequest(BaseModel):
    question: str


@app.post("/api/copilot")
def copilot(payload: CopilotRequest, current_user: dict = RequireUser):
    df, roles = get_df(), STATE["roles"]
    kpis = analytics.calculate_kpis(df, roles)
    insights = analytics.generate_insights(df, roles, kpis)
    top_products = analytics.breakdown_by(df, roles.get("product_column"), roles.get("revenue_column"), top_n=5)
    top_regions = analytics.breakdown_by(df, roles.get("region_column"), roles.get("revenue_column"), top_n=5)

    result = llm_service.ask_copilot(payload.question, kpis, insights, top_products, top_regions)
    result["chart"] = top_products
    return result


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    target_column: str
    model_name: str = "random_forest"


@app.get("/api/predictions/columns")
def predictable_columns(current_user: dict = RequireUser):
    df = get_df()
    numeric_cols = list(df.select_dtypes(include="number").columns)
    return {"numeric_columns": numeric_cols, "available_models": list(ml_models.MODELS.keys())}


@app.post("/api/predictions/train")
def train_prediction(payload: PredictRequest, current_user: dict = RequireUser):
    df = get_df()
    try:
        result = ml_models.train_and_predict(df, payload.target_column, payload.model_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return result


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------
@app.get("/api/anomalies")
def anomalies(current_user: dict = RequireUser):
    df, roles = get_df(), STATE["roles"]
    return anomaly_detection.detect_anomalies(df, roles)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
@app.get("/api/report/excel")
def report_excel():
    df, roles = get_df(), STATE["roles"]
    kpis = analytics.calculate_kpis(df, roles)
    insights = analytics.generate_insights(df, roles, kpis)
    top_products = analytics.breakdown_by(df, roles.get("product_column"), roles.get("revenue_column"), top_n=10)
    top_regions = analytics.breakdown_by(df, roles.get("region_column"), roles.get("revenue_column"), top_n=10)
    anomaly_result = anomaly_detection.detect_anomalies(df, roles)

    excel_bytes = report_generator.build_excel_report(
        kpis, insights, top_products, top_regions, anomaly_result["anomalies"]
    )
    return StreamingResponse(
        io.BytesIO(excel_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=bi_copilot_report.xlsx"},
    )


@app.get("/api/report/pdf")
def report_pdf():
    df, roles = get_df(), STATE["roles"]
    kpis = analytics.calculate_kpis(df, roles)
    insights = analytics.generate_insights(df, roles, kpis)
    top_products = analytics.breakdown_by(df, roles.get("product_column"), roles.get("revenue_column"), top_n=10)
    top_regions = analytics.breakdown_by(df, roles.get("region_column"), roles.get("revenue_column"), top_n=10)

    try:
        pdf_bytes = report_generator.build_pdf_report(kpis, insights, top_products, top_regions)
    except ImportError:
        raise HTTPException(status_code=500, detail="reportlab is not installed on the server")

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=bi_copilot_report.pdf"},
    )


@app.get("/api/report/summary")
def report_summary():
    df, roles = get_df(), STATE["roles"]
    kpis = analytics.calculate_kpis(df, roles)
    insights = analytics.generate_insights(df, roles, kpis)
    top_products = analytics.breakdown_by(df, roles.get("product_column"), roles.get("revenue_column"), top_n=5)
    top_regions = analytics.breakdown_by(df, roles.get("region_column"), roles.get("revenue_column"), top_n=5)
    anomaly_result = anomaly_detection.detect_anomalies(df, roles)

    return {
        "kpis": kpis,
        "insights": insights,
        "top_products": top_products,
        "top_regions": top_regions,
        "anomaly_count": anomaly_result["anomaly_count"],
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}

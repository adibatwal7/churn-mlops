"""
app.py · FastAPI serving layer for ChurnGuard.

Loads the PRODUCTION model from the MLflow registry on startup and
serves churn predictions. Two prediction paths:

  POST /predict/features   → caller sends raw feature values
  POST /predict/{cust_id}  → API looks up features from Postgres

Plus operational endpoints the dashboard uses:
  GET  /health             → liveness + which model version is loaded
  GET  /metrics            → latest model metrics from the DB
  GET  /drift              → recent drift alerts

Every prediction is logged to the `predictions` table.

RUN:
    uvicorn serving.app:app --host 0.0.0.0 --port 8000 --reload
"""
import os
import sys
import time
from pathlib import Path
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from db import get_engine  # noqa: E402

load_dotenv()

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
MODEL_NAME = "churn_xgb"
MODEL_ALIAS = "production"

# The exact feature order the model was trained on. MUST match train.py.
FEATURE_COLS = [
    "tenure_months", "avg_monthly_charges", "total_support_tickets",
    "avg_logins_30d", "avg_gb_used",
    "contract_month_to_month", "contract_one_year", "contract_two_year",
    "payment_credit_card", "payment_bank_transfer", "payment_electronic",
    "has_streaming", "has_support_plan",
]

# Holds the loaded model + metadata; populated on startup.
STATE: dict = {"model": None, "version": None}


# ─────────────────────────────────────────────────────────────
# Startup: load the production model once
# ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(TRACKING_URI)
    uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    try:
        STATE["model"] = mlflow.xgboost.load_model(uri)
        from mlflow.tracking import MlflowClient
        mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        STATE["version"] = mv.version
        logger.success(f"Loaded {MODEL_NAME} v{mv.version} from '{MODEL_ALIAS}' alias")
    except Exception as e:
        logger.error(f"Could not load model: {e}")
        STATE["model"] = None
    STATE["engine"] = get_engine()        # <-- ADD THIS: one engine for the whole app
    yield
    if STATE.get("engine"):
        STATE["engine"].dispose()          # <-- ADD THIS: clean up on shutdown
    logger.info("Shutting down serving layer")


app = FastAPI(title="ChurnGuard API", version="1.0", lifespan=lifespan)

# Allow the dashboard (served from a file or another port) to call this API
# from the browser. Wide-open for local dev; tighten origins in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# Request / response schemas
# ─────────────────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    """Raw features for one customer. Used by /predict/features."""
    tenure_months: int = Field(ge=0)
    avg_monthly_charges: float = Field(ge=0)
    total_support_tickets: int = Field(ge=0)
    avg_logins_30d: float = Field(ge=0)
    avg_gb_used: float = Field(ge=0)
    contract_month_to_month: bool
    contract_one_year: bool
    contract_two_year: bool
    payment_credit_card: bool
    payment_bank_transfer: bool
    payment_electronic: bool
    has_streaming: bool
    has_support_plan: bool


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    risk_tier: str
    model_version: str
    latency_ms: int


# ─────────────────────────────────────────────────────────────
# Core prediction helper
# ─────────────────────────────────────────────────────────────
def _risk_tier(prob: float) -> str:
    if prob >= 0.66:
        return "high"
    if prob >= 0.33:
        return "medium"
    return "low"


def _predict(features: dict, customer_id: str) -> PredictionResponse:
    if STATE["model"] is None:
        raise HTTPException(503, "Model not loaded. Is MLflow running and a model promoted?")

    start = time.perf_counter()

    # Build a single-row frame in the exact training column order
    row = pd.DataFrame([[int(features[c]) if isinstance(features[c], bool)
                         else features[c] for c in FEATURE_COLS]],
                       columns=FEATURE_COLS)

    prob = float(STATE["model"].predict_proba(row)[0, 1])
    tier = _risk_tier(prob)
    latency_ms = int((time.perf_counter() - start) * 1000)

    resp = PredictionResponse(
        customer_id=customer_id,
        churn_probability=round(prob, 4),
        risk_tier=tier,
        model_version=str(STATE["version"]),
        latency_ms=latency_ms,
    )
    _log_prediction(resp)
    return resp


def _log_prediction(resp: PredictionResponse):
    """Persist the prediction so the dashboard can show a live feed."""
    try:
        engine = STATE["engine"]
        with engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO predictions
                  (customer_id, churn_probability, risk_tier,
                   model_version, latency_ms)
                VALUES (:cid, :prob, :tier, :ver, :lat)
            """), {
                "cid": resp.customer_id, "prob": resp.churn_probability,
                "tier": resp.risk_tier, "ver": resp.model_version,
                "lat": resp.latency_ms,
            })
    except Exception as e:
        logger.warning(f"Could not log prediction: {e}")


# ─────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok" if STATE["model"] is not None else "no_model",
        "model_name": MODEL_NAME,
        "model_version": STATE["version"],
    }


@app.post("/predict/features", response_model=PredictionResponse)
def predict_features(features: CustomerFeatures, customer_id: str = "anonymous"):
    """Predict from raw feature values (new customers, what-if scenarios)."""
    return _predict(features.model_dump(), customer_id)


@app.post("/predict/{customer_id}", response_model=PredictionResponse)
def predict_by_id(customer_id: str):
    """Predict for an existing customer by looking up their features in the DB."""
    engine = STATE["engine"]
    df = pd.read_sql(
        text("SELECT * FROM features WHERE customer_id = :cid"),
        engine, params={"cid": customer_id},
    )
    if df.empty:
        raise HTTPException(404, f"Customer {customer_id} not found in features table")

    # Convert bools to ints, keep only model columns
    feats = {c: df.iloc[0][c] for c in FEATURE_COLS}
    return _predict(feats, customer_id)


@app.get("/metrics")
def metrics():
    """Latest model metrics from the model_metrics table (for the dashboard)."""
    engine = STATE["engine"]
    df = pd.read_sql(
        "SELECT model_version, auc_roc, f1_score, precision, recall, "
        "stage, trained_at FROM model_metrics ORDER BY trained_at DESC LIMIT 5",
        engine,
    )
    return df.to_dict(orient="records")


@app.get("/drift")
def drift():
    """Recent drift alerts (for the dashboard)."""
    engine = STATE["engine"]
    df = pd.read_sql(
        "SELECT feature_name, psi_score, status, detected_at "
        "FROM drift_alerts ORDER BY detected_at DESC LIMIT 10",
        engine,
    )
    return df.to_dict(orient="records")


@app.get("/predictions/recent")
def recent_predictions(limit: int = 20):
    """Most recent predictions, for the dashboard's live feed."""
    engine = STATE["engine"]
    df = pd.read_sql(
        text("SELECT customer_id, churn_probability, risk_tier, "
             "latency_ms, predicted_at FROM predictions "
             "ORDER BY predicted_at DESC LIMIT :lim"),
        engine, params={"lim": limit},
    )
    return df.to_dict(orient="records")


@app.get("/stats")
def stats():
    """Summary stats for the dashboard KPI cards."""
    engine = STATE["engine"]
    with engine.connect() as conn:
        total_customers = conn.execute(
            text("SELECT COUNT(*) FROM customers")).scalar() or 0
        high_risk = conn.execute(
            text("SELECT COUNT(*) FROM predictions WHERE risk_tier = 'high'")
        ).scalar() or 0
        total_preds = conn.execute(
            text("SELECT COUNT(*) FROM predictions")).scalar() or 0
        avg_latency = conn.execute(
            text("SELECT COALESCE(AVG(latency_ms), 0) FROM predictions")
        ).scalar() or 0
        active_alerts = conn.execute(
            text("SELECT COUNT(*) FROM drift_alerts "
                 "WHERE status = 'critical'")).scalar() or 0
    return {
        "total_customers": int(total_customers),
        "high_risk_predictions": int(high_risk),
        "total_predictions": int(total_preds),
        "avg_latency_ms": round(float(avg_latency), 1),
        "active_drift_alerts": int(active_alerts),
        "model_version": STATE["version"],
    }

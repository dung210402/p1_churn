from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


# ==========================================
# 1. CONFIGURATION
# ==========================================

HERE = Path(__file__).resolve().parent
ARTIFACT_PATH = HERE / "artifacts" / "model.pkl"
METRICS_PATH = HERE / "artifacts" / "metrics.json"
app = FastAPI(
    title="p1_churn",
    description="Customer churn predictor"
)

_BUNDLE: Optional[dict] = None


# ==========================================
# 2. INPUT DATA MODEL
# ==========================================

class Customer(BaseModel):
    """A single customer's features for churn scoring."""

    tenure: int = Field(..., ge=0)
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)
    SeniorCitizen: int = Field(0, ge=0, le=1)

    Contract: str = Field("Month-to-month")
    InternetService: str = Field("Fiber optic")
    PaymentMethod: str = Field("Electronic check")


# ==========================================
# 3. LOAD MODEL BUNDLE
# ==========================================

def _load_bundle() -> dict:
    """Load and cache the model bundle."""

    global _BUNDLE

    if _BUNDLE is not None:
        return _BUNDLE

    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {ARTIFACT_PATH}. "
            "Please run train.py first."
        )

    _BUNDLE = joblib.load(ARTIFACT_PATH)

    return _BUNDLE


# ==========================================
# 4. HEALTH CHECK API
# ==========================================

@app.get("/health")
def health():
    """Check whether API is running."""

    return {"status": "ok"}


# ==========================================
# 5. PREDICTION API
# ==========================================

@app.post("/predict")
def predict(customer: Customer):

    bundle = _load_bundle()

    pipe = bundle["pipeline"]
    cols = bundle["numeric"] + bundle["categorical"]

    row = pd.DataFrame([customer.model_dump()])[cols]

    proba = float(pipe.predict_proba(row)[0, 1])

    prediction = int(proba >= 0.5)

    label = "Churn" if prediction == 1 else "No Churn"

    return {
        "prediction": prediction,
        "label": label,
        "proba": round(proba, 4),
    }
# ==========================================
# 6. MODEL METRICS API
# ==========================================

@app.get("/metrics")
def get_metrics():
    """Return saved model evaluation metrics."""

    import json

    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {METRICS_PATH}. "
            "Please run train.py first."
        )

    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)

    return metrics

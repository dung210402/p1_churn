"""API contract tests using starlette's TestClient."""
from pathlib import Path

from starlette.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

def test_predict_schema():
    body = {
        "tenure": 2,
        "MonthlyCharges": 95.5,
        "TotalCharges": 190.0,
        "SeniorCitizen": 0,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
    }
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    data = r.json()
    assert "prediction" in data
    assert "label" in data
    assert "proba" in data
    assert data["prediction"] in (0, 1)
    assert data["label"] in ("Churn", "No Churn")
    assert isinstance(data["proba"], (int, float))
    assert 0.0 <= data["proba"] <= 1.0

def test_predict_loyal_customer():
    body = {
        "tenure": 70,
        "MonthlyCharges": 25.0,
        "TotalCharges": 1750.0,
        "SeniorCitizen": 0,
        "Contract": "Two year",
        "InternetService": "No",
        "PaymentMethod": "Credit card",
    }
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert r.json()["label"] in ("Churn", "No Churn")

def test_artifact_exists_after_predict():
    assert (Path(__file__).resolve().parent / "artifacts" / "model.pkl").exists()

# test kiểm tra thiếu trường
def test_predict_missing_field():
    body = {
        "MonthlyCharges": 70.35,
        "TotalCharges": 844.2,
        "SeniorCitizen": 0,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
    }

    r = client.post("/predict", json=body)
    assert r.status_code == 422

#kiểm tra giá trị thiếu thông tin 
def test_predict_invalid_value():
    body = {
        "tenure": 12,
        "MonthlyCharges": 70.35,
        "TotalCharges": 844.2,
        "SeniorCitizen": 5,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
    }

    r = client.post("/predict", json=body)
    assert r.status_code == 422

    body["SeniorCitizen"] = 0
    body["tenure"] = -3

    r = client.post("/predict", json=body)
    assert r.status_code == 422

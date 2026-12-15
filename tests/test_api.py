import joblib
import pandas as pd
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "online"

def test_high_risk_failure_prediction_and_shap():
    payload = {
        "machine_id": "TEST-01",
        "machine_type": "L",
        "air_temperature_k": 302.5,
        "process_temperature_k": 310.8,
        "rotational_speed_rpm": 1350.0,
        "torque_nm": 62.5,
        "tool_wear_min": 215.0,
    }
    res = client.post("/predict/machine", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["predicted_failure"] == 1
    assert body["failure_probability"] > 0.5
    assert len(body["top_shap_drivers"]) == 3

def test_rul_lstm_prediction():
    df = pd.read_csv("data/processed/test_FD001_processed.csv")
    features = joblib.load("models/fd001_features.pkl")
    window = df[df["unit_id"] == 1][features].values[-30:].tolist()

    res = client.post("/predict/rul", json={"unit_id": 1, "window": window, "already_scaled": True})
    assert res.status_code == 200
    body = res.json()
    assert 0 <= body["estimated_rul_cycles"] <= 125

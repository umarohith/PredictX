import json
import sqlite3
from typing import List, Optional
import joblib
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

DB_PATH = "data/predictx.db"

class RULLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

xgb_model = joblib.load("models/ai4i_xgb_model.pkl")
ai4i_features = joblib.load("models/ai4i_features.pkl")
iso_forest = joblib.load("models/ai4i_iso_forest.pkl")
shap_explainer = shap.TreeExplainer(xgb_model)

fd001_scaler = joblib.load("models/fd001_scaler.pkl")
fd001_features = joblib.load("models/fd001_features.pkl")
rul_lstm = RULLSTM(input_dim=len(fd001_features))
rul_lstm.load_state_dict(torch.load("models/rul_lstm.pt", map_location="cpu"))
rul_lstm.eval()

app = FastAPI(title="PredictX Predictive Maintenance API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class SensorReading(BaseModel):
    machine_id: str = "M-101"
    machine_type: str = "L"
    air_temperature_k: float
    process_temperature_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

class RULSequenceRequest(BaseModel):
    unit_id: int
    window: List[List[float]]
    already_scaled: Optional[bool] = True

@app.get("/health")
def health_check():
    return {"status": "online", "models_loaded": ["xgb", "iso_forest", "shap", "rul_lstm"]}

@app.post("/predict/machine")
def predict_machine_health(reading: SensorReading):
    try:
        type_map = {"L": 0, "M": 1, "H": 2}
        if reading.machine_type not in type_map:
            raise HTTPException(status_code=400, detail="machine_type must be L, M, or H")

        row = {
            "udi": 0, "air_temperature_k": reading.air_temperature_k,
            "process_temperature_k": reading.process_temperature_k,
            "rotational_speed_rpm": reading.rotational_speed_rpm,
            "torque_nm": reading.torque_nm,
            "tool_wear_min": reading.tool_wear_min,
            "temp_diff_k": reading.process_temperature_k - reading.air_temperature_k,
            "power_w": reading.torque_nm * (reading.rotational_speed_rpm * 2 * np.pi / 60.0),
            "overstrain_min_nm": reading.tool_wear_min * reading.torque_nm,
            "type_encoded": type_map[reading.machine_type],
        }

        X_df = pd.DataFrame([row])[ai4i_features]

        fail_prob = float(xgb_model.predict_proba(X_df)[0, 1])
        pred_fail = int(fail_prob >= 0.5)

        iso_pred = int(iso_forest.predict(X_df)[0])
        anomaly_score = float(iso_forest.decision_function(X_df)[0])
        is_anomaly = 1 if iso_pred == -1 else 0

        shap_vals = shap_explainer.shap_values(X_df)
        if isinstance(shap_vals, list):
            row_shap = np.asarray(shap_vals[1]).reshape(-1)
        else:
            arr_shap = np.asarray(shap_vals)
            row_shap = arr_shap[0, :, 1] if arr_shap.ndim == 3 else arr_shap.reshape(-1)

        top_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        top_drivers = [
            {
                "feature": ai4i_features[i],
                "value": round(float(X_df.iloc[0, i]), 4),
                "shap_impact": round(float(row_shap[i]), 4),
                "direction": "increases_risk" if row_shap[i] > 0 else "decreases_risk",
            }
            for i in top_idx
        ]

        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO telemetry_logs (machine_id, machine_type, air_temp_k, process_temp_k, rpm, torque_nm, tool_wear_min)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (reading.machine_id, reading.machine_type, reading.air_temperature_k, reading.process_temperature_k,
             reading.rotational_speed_rpm, reading.torque_nm, reading.tool_wear_min)
        )
        tel_id = cur.lastrowid
        cur.execute(
            """INSERT INTO prediction_logs (telemetry_id, machine_id, failure_probability, predicted_failure, is_anomaly, anomaly_score, shap_drivers_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (tel_id, reading.machine_id, round(fail_prob, 4), pred_fail, is_anomaly, round(anomaly_score, 4), json.dumps(top_drivers))
        )
        if pred_fail == 1 or is_anomaly == 1:
            severity = "CRITICAL" if pred_fail == 1 else "WARNING"
            cur.execute(
                "INSERT INTO maintenance_alerts (machine_id, severity, root_cause) VALUES (?, ?, ?)",
                (reading.machine_id, severity, top_drivers[0]["feature"])
            )
        conn.commit()
        conn.close()

        return {
            "machine_id": reading.machine_id,
            "failure_probability": round(fail_prob, 4),
            "predicted_failure": pred_fail,
            "is_anomaly": bool(is_anomaly),
            "anomaly_score": round(anomaly_score, 4),
            "top_shap_drivers": top_drivers,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/predict/rul")
def predict_rul(payload: RULSequenceRequest):
    arr = np.array(payload.window, dtype=np.float32)
    expected_cols = len(fd001_features)
    if arr.shape != (30, expected_cols):
        raise HTTPException(status_code=400, detail=f"Expected shape (30, {expected_cols}), got {arr.shape}")

    if not payload.already_scaled:
        arr = fd001_scaler.transform(arr).astype(np.float32)

    tensor_in = torch.tensor(arr).unsqueeze(0)
    with torch.no_grad():
        rul_pred = float(rul_lstm(tensor_in).item())

    return {
        "unit_id": payload.unit_id,
        "estimated_rul_cycles": round(max(0.0, rul_pred), 2),
        "status": "CRITICAL" if rul_pred < 25 else ("WARNING" if rul_pred < 60 else "HEALTHY"),
    }

@app.get("/dashboard/history")
def get_dashboard_history(limit: int = 25):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT t.id, t.machine_id, t.timestamp, t.air_temp_k, t.process_temp_k, t.rpm, t.torque_nm, t.tool_wear_min,
                  p.failure_probability, p.predicted_failure, p.is_anomaly, p.anomaly_score, p.shap_drivers_json
           FROM telemetry_logs t
           JOIN prediction_logs p ON t.id = p.telemetry_id
           ORDER BY t.id DESC LIMIT ?""",
        (limit,)
    ).fetchall()
    alerts = conn.execute(
        "SELECT * FROM maintenance_alerts ORDER BY id DESC LIMIT 10"
    ).fetchall()
    conn.close()

    history = []
    for r in rows:
        item = dict(r)
        item["shap_drivers"] = json.loads(item.pop("shap_drivers_json"))
        history.append(item)

    return {"telemetry": history[::-1], "alerts": [dict(a) for a in alerts]}

@app.get("/dashboard/rul/{unit_id}")
def get_unit_rul(unit_id: int = 1):
    df = pd.read_csv("data/processed/test_FD001_processed.csv")
    unit_data = df[df["unit_id"] == unit_id][fd001_features].values
    window = unit_data[-30:].astype(np.float32)
    with torch.no_grad():
        rul_pred = float(rul_lstm(torch.tensor(window).unsqueeze(0)).item())
    return {"unit_id": unit_id, "estimated_rul_cycles": round(max(0.0, rul_pred), 1)}

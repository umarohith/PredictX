import time
import joblib
import pandas as pd
import requests

API_URL = "http://127.0.0.1:8080"

def run_simulation():
    session = requests.Session()
    session.trust_env = False  # Bypass macOS proxy settings for localhost

    # Quick health check before streaming
    health = session.get(f"{API_URL}/health")
    print("API Health:", health.status_code, health.text)

    ai4i = pd.read_csv("data/raw/ai4i2020.csv")
    cmapss = pd.read_csv("data/processed/test_FD001_processed.csv")
    fd001_features = joblib.load("models/fd001_features.pkl")

    healthy_sample = ai4i[ai4i["Machine failure"] == 0].sample(15, random_state=42)
    failure_sample = ai4i[ai4i["Machine failure"] == 1].sample(5, random_state=42)
    stream_df = pd.concat([healthy_sample, failure_sample]).sample(frac=1, random_state=7).reset_index(drop=True)

    unit1_data = cmapss[cmapss["unit_id"] == 1][fd001_features].values

    print("Starting live telemetry stream to PredictX API (Ctrl+C to stop)...")
    for idx, row in stream_df.iterrows():
        payload = {
            "machine_id": f"CNC-0{(idx % 3) + 1}",
            "machine_type": row["Type"],
            "air_temperature_k": float(row["Air temperature [K]"]),
            "process_temperature_k": float(row["Process temperature [K]"]),
            "rotational_speed_rpm": float(row["Rotational speed [rpm]"]),
            "torque_nm": float(row["Torque [Nm]"]),
            "tool_wear_min": float(row["Tool wear [min]"]),
        }
        resp = session.post(f"{API_URL}/predict/machine", json=payload)
        if resp.status_code != 200:
            print(f"Error {resp.status_code}: {resp.text}")
            break
        res = resp.json()

        start = min(idx, len(unit1_data) - 30)
        window = unit1_data[start : start + 30].tolist()
        rul_resp = session.post(f"{API_URL}/predict/rul", json={"unit_id": 1, "window": window, "already_scaled": True})
        rul_res = rul_resp.json()

        print(
            f"[{payload['machine_id']}] FailProb={res['failure_probability']:.2f} | "
            f"Anomaly={res['is_anomaly']} | TopDriver={res['top_shap_drivers'][0]['feature']} | "
            f"Engine#1 RUL={rul_res['estimated_rul_cycles']} cycles"
        )
        time.sleep(2)

if __name__ == "__main__":
    run_simulation()

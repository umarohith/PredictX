import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def train_anomaly_detector():
    df = pd.read_csv("data/raw/ai4i2020.csv")
    df.columns = [col.replace("[", "").replace("]", "").replace(" ", "_").lower() for col in df.columns]

    df["temp_diff_k"] = df["process_temperature_k"] - df["air_temperature_k"]
    df["power_w"] = df["torque_nm"] * (df["rotational_speed_rpm"] * 2 * np.pi / 60.0)
    df["overstrain_min_nm"] = df["tool_wear_min"] * df["torque_nm"]
    df["type_encoded"] = df["type"].map({"L": 0, "M": 1, "H": 2})

    feature_cols = joblib.load("models/ai4i_features.pkl")
    healthy_X = df[df["machine_failure"] == 0][feature_cols]

    iso_forest = IsolationForest(n_estimators=150, contamination=0.035, random_state=42)
    iso_forest.fit(healthy_X)

    joblib.dump(iso_forest, "models/ai4i_iso_forest.pkl")
    print("Saved models/ai4i_iso_forest.pkl successfully.")

if __name__ == "__main__":
    train_anomaly_detector()

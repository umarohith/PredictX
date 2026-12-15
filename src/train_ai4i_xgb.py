import json
import os
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

def train_and_explain_ai4i(
    csv_path="data/raw/ai4i2020.csv",
    model_dir="models",
    output_dir="data/processed",
    top_k=3,
):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    df.columns = [col.replace("[", "").replace("]", "").replace(" ", "_").lower() for col in df.columns]

    df["temp_diff_k"] = df["process_temperature_k"] - df["air_temperature_k"]
    df["power_w"] = df["torque_nm"] * (df["rotational_speed_rpm"] * 2 * np.pi / 60.0)
    df["overstrain_min_nm"] = df["tool_wear_min"] * df["torque_nm"]
    df["type_encoded"] = df["type"].map({"L": 0, "M": 1, "H": 2})

    drop_cols = ["uid", "product_id", "type", "machine_failure", "twf", "hdf", "pwf", "osf", "rnf"]
    feature_cols = [col for col in df.columns if col not in drop_cols]

    X = df[feature_cols]
    y = df["machine_failure"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print(f"Test ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print(classification_report(y_test, y_pred, digits=4))

    joblib.dump(model, os.path.join(model_dir, "ai4i_xgb_model.pkl"))
    joblib.dump(feature_cols, os.path.join(model_dir, "ai4i_features.pkl"))

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    shap_matrix = shap_values[1] if isinstance(shap_values, list) else shap_values
    base_value = float(explainer.expected_value[1]) if isinstance(explainer.expected_value, (list, np.ndarray)) else float(explainer.expected_value)

    explanations = []
    for idx in range(len(X_test)):
        row_shap = shap_matrix[idx]
        row_features = X_test.iloc[idx]
        sorted_indices = np.argsort(np.abs(row_shap))[::-1][:top_k]

        top_drivers = [
            {
                "feature": feature_cols[feat_idx],
                "feature_value": round(float(row_features[feature_cols[feat_idx]]), 4),
                "shap_impact": round(float(row_shap[feat_idx]), 4),
                "direction": "increases_failure_risk" if row_shap[feat_idx] > 0 else "decreases_failure_risk",
            }
            for feat_idx in sorted_indices
        ]

        explanations.append({
            "sample_index": int(X_test.index[idx]),
            "failure_probability": round(float(y_prob[idx]), 4),
            "predicted_failure": int(y_pred[idx]),
            "actual_failure": int(y_test.iloc[idx]),
            "base_log_odds": round(base_value, 4),
            "top_feature_drivers": top_drivers,
        })

    with open(os.path.join(output_dir, "ai4i_shap_explanations.json"), "w") as f:
        json.dump(explanations, f, indent=2)

    print("Saved XGBoost model and SHAP explanations successfully.")

if __name__ == "__main__":
    train_and_explain_ai4i()

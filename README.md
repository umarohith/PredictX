# PredictX — Intelligent Predictive Maintenance System

![PredictX CI](https://github.com/umarohith/PredictX/actions/workflows/ci.yml/badge.svg)

End-to-end machine learning and deep learning system for equipment anomaly detection, failure prediction, Remaining Useful Life (RUL) estimation, and SHAP-based root-cause explainability.

## Architecture & Tech Stack
- **ML & Deep Learning:** XGBoost (Failure Classification), Isolation Forest (Anomaly Detection), PyTorch 2-Layer LSTM (RUL Time-Series Regression)
- **Explainability & MLOps:** SHAP (`TreeExplainer`), MLflow Experiment Tracking
- **Backend & Storage:** FastAPI, Uvicorn, SQLite (`data/predictx.db`)
- **Frontend:** Real-time JavaScript & Chart.js Monitoring Dashboard (`frontend/index.html`)

## Quick Start (macOS Apple Silicon)
1. **Activate Environment:** `source venv/bin/activate`
2. **Start FastAPI Server:** `OMP_NUM_THREADS=1 uvicorn api.main:app --host 127.0.0.1 --port 8080`
3. **Open Dashboard:** `open frontend/index.html`
4. **Stream Live Telemetry:** `python3 src/simulate_stream.py`
5. **Run Automated Tests:** `OMP_NUM_THREADS=1 python3 -m pytest -v`

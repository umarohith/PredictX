import os
import sqlite3

DB_PATH = "data/predictx.db"

def init_database():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.executescript("""
    CREATE TABLE IF NOT EXISTS telemetry_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        machine_id TEXT NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        machine_type TEXT,
        air_temp_k REAL,
        process_temp_k REAL,
        rpm REAL,
        torque_nm REAL,
        tool_wear_min REAL
    );

    CREATE TABLE IF NOT EXISTS prediction_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        telemetry_id INTEGER,
        machine_id TEXT NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        failure_probability REAL,
        predicted_failure INTEGER,
        is_anomaly INTEGER,
        anomaly_score REAL,
        estimated_rul REAL,
        shap_drivers_json TEXT,
        FOREIGN KEY (telemetry_id) REFERENCES telemetry_logs(id)
    );

    CREATE TABLE IF NOT EXISTS maintenance_alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        machine_id TEXT NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        severity TEXT,
        root_cause TEXT,
        status TEXT DEFAULT 'OPEN'
    );
    """)

    conn.commit()
    conn.close()
    print(f"Initialized SQLite database at {DB_PATH}")

if __name__ == "__main__":
    init_database()

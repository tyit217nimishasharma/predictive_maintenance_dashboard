import json
import logging
import os
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from app.schemas import SensorReading

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("predictive-maintenance")

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "failure_model.joblib"
FEATURES = ["temperature", "vibration", "pressure", "rpm", "current", "acoustic"]
THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.70"))

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    logger.warning("Could not load model at %s: %s", MODEL_PATH, exc)
    model = None

app = FastAPI(title="Predictive Maintenance API", version="1.0.0")
_lock = Lock()
_readings: list[dict[str, Any]] = []
_alerts: list[dict[str, Any]] = []

def send_alert(alert: dict[str, Any]) -> None:
    webhook = os.getenv("ALERT_WEBHOOK_URL", "").strip()
    if webhook:
        try:
            response = requests.post(webhook, json=alert, timeout=5)
            response.raise_for_status()
            logger.info("Webhook alert delivered for %s", alert["machine_id"])
        except requests.RequestException as exc:
            logger.exception("Webhook delivery failed: %s", exc)

    host = os.getenv("SMTP_HOST", "").strip()
    recipient = os.getenv("ALERT_EMAIL_TO", "").strip()
    sender = os.getenv("ALERT_EMAIL_FROM", "").strip()
    if host and recipient and sender:
        try:
            message = EmailMessage()
            message["Subject"] = f"Predictive maintenance alert: {alert['machine_id']}"
            message["From"] = sender
            message["To"] = recipient
            message.set_content(json.dumps(alert, indent=2))
            with smtplib.SMTP(host, int(os.getenv("SMTP_PORT", "587")), timeout=8) as smtp:
                smtp.starttls()
                user = os.getenv("SMTP_USER", "")
                password = os.getenv("SMTP_PASSWORD", "")
                if user:
                    smtp.login(user, password)
                smtp.send_message(message)
        except Exception as exc:
            logger.exception("Email alert delivery failed: %s", exc)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "threshold": THRESHOLD}

@app.post("/predict")
def predict(reading: SensorReading):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train_model.py first.")
    payload = reading.model_dump()
    row = {feature: payload.get(feature) for feature in FEATURES}
    # Pydantic rejects invalid ranges; sklearn pipeline imputes optional missing values.
    frame = pd.DataFrame([row], columns=FEATURES)
    if not np.isfinite(frame.to_numpy(dtype=float, na_value=np.nan)[~pd.isna(frame.to_numpy(dtype=float, na_value=np.nan))]).all():
        raise HTTPException(status_code=422, detail="Sensor values must be finite numbers.")
    probability = float(model.predict_proba(frame)[0][1])
    now = datetime.now(timezone.utc).isoformat()
    result = {
        **payload,
        "failure_probability": round(probability, 4),
        "threshold": THRESHOLD,
        "alert": probability >= THRESHOLD,
        "timestamp": now,
    }
    with _lock:
        _readings.append(result)
        del _readings[:-500]
    if result["alert"]:
        alert = {
            "machine_id": result["machine_id"],
            "failure_probability": result["failure_probability"],
            "threshold": THRESHOLD,
            "timestamp": now,
            "sensor_values": row,
            "message": "Predicted failure risk exceeded the configured threshold.",
        }
        with _lock:
            _alerts.append(alert)
            del _alerts[:-200]
        send_alert(alert)
    return result

@app.get("/latest")
def latest():
    with _lock:
        return _readings[-1] if _readings else {"message": "No readings received yet."}

@app.get("/readings")
def readings(limit: int = 100):
    with _lock:
        return _readings[-max(1, min(limit, 500)):]

@app.get("/alerts")
def alerts(limit: int = 50):
    with _lock:
        return _alerts[-max(1, min(limit, 200)):]

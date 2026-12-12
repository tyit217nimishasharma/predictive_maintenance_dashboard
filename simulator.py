import os
import random
import time
from datetime import datetime, timezone
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
INTERVAL = float(os.getenv("SIMULATOR_INTERVAL", "2"))

def generate_reading():
    # Occasional high-stress periods simulate a machine approaching failure.
    stressed = random.random() < 0.18
    reading = {
        "machine_id": random.choice(["PRESS-01", "PUMP-02", "MOTOR-03"]),
        "temperature": round(random.gauss(101 if stressed else 72, 7), 2),
        "vibration": round(max(0, random.gauss(8.5 if stressed else 2.2, 1.2)), 2),
        "pressure": round(max(0, random.gauss(4.2 if stressed else 6.6, 0.7)), 2),
        "rpm": round(random.gauss(1800, 220), 2),
        "current": round(max(0, random.gauss(22 if stressed else 14, 2.5)), 2),
        "acoustic": round(max(0, random.gauss(85 if stressed else 61, 7)), 2),
    }
    # Exercise missing-value imputation.
    if random.random() < 0.08:
        reading[random.choice(["temperature", "vibration", "pressure", "rpm", "current", "acoustic"])] = None
    return reading

if __name__ == "__main__":
    print(f"Sending simulated readings to {API_URL}/predict every {INTERVAL}s")
    while True:
        try:
            response = requests.post(f"{API_URL}/predict", json=generate_reading(), timeout=5)
            response.raise_for_status()
            result = response.json()
            print(datetime.now(timezone.utc).isoformat(), result["machine_id"],
                  "risk=", result["failure_probability"], "alert=", result["alert"])
        except requests.RequestException as exc:
            print("API request failed:", exc)
        time.sleep(INTERVAL)

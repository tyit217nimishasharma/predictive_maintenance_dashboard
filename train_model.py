from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

FEATURES = ["temperature", "vibration", "pressure", "rpm", "current", "acoustic"]

def make_dataset(n=12000, seed=42):
    rng = np.random.default_rng(seed)
    temperature = rng.normal(72, 13, n).clip(25, 140)
    vibration = rng.gamma(2.2, 1.4, n).clip(0, 20)
    pressure = rng.normal(6.5, 1.4, n).clip(1, 12)
    rpm = rng.normal(1750, 250, n).clip(500, 3000)
    current = rng.normal(14, 3.5, n).clip(2, 35)
    acoustic = rng.normal(62, 10, n).clip(25, 120)

    # Transparent synthetic risk signal for demonstration only.
    risk = (
        0.035 * (temperature - 70)
        + 0.30 * (vibration - 2.5)
        + 0.18 * (6 - pressure)
        + 0.045 * (current - 14)
        + 0.025 * (acoustic - 60)
        + 0.0008 * np.abs(rpm - 1750)
        - 1.5
    )
    probability = 1 / (1 + np.exp(-risk))
    labels = rng.binomial(1, probability)
    df = pd.DataFrame({
        "temperature": temperature, "vibration": vibration,
        "pressure": pressure, "rpm": rpm, "current": current,
        "acoustic": acoustic, "failure_within_24h": labels
    })
    # Introduce realistic missing sensor values.
    for col in FEATURES:
        mask = rng.random(n) < 0.025
        df.loc[mask, col] = np.nan
    return df

def main():
    df = make_dataset()
    df.to_csv(DATA_DIR / "synthetic_historical_sensor_data.csv", index=False)
    X, y = df[FEATURES], df["failure_within_24h"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "note": "Synthetic demonstration data; validate on time-separated plant data before operational use."
    }
    joblib.dump(pipeline, MODEL_DIR / "failure_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Model saved. Evaluation:")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

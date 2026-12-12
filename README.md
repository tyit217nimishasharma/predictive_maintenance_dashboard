# Predictive Maintenance Dashboard

An end-to-end, runnable predictive-maintenance demo using simulated industrial sensor streams, a Random Forest classifier, a FastAPI model-serving API, a Streamlit dashboard, threshold alerts, and Docker Compose.

> This project uses **simulated data**. Its model scores are for demonstration and must not be used to make real maintenance or safety decisions without validated plant data, testing, and operational approval.

## Features

- Simulated streaming data with six sensor metrics:
  - temperature (°C)
  - vibration (mm/s)
  - pressure (bar)
  - rotational speed (RPM)
  - current (A)
  - acoustic level (dB)
- Binary prediction: probability of failure within the next 24 hours.
- Random Forest model trained on generated historical labelled data.
- FastAPI endpoints for predictions, latest readings, and alert history.
- Streamlit dashboard with live sensor values, probability, status, and recent alerts.
- Webhook alert support; optional SMTP email support.
- Missing-value handling in the model pipeline and basic sensor-range validation.
- Docker Compose deployment.

## Architecture

```text
Historical labelled data
        |
        v
  train_model.py ---> models/failure_model.joblib
                              |
Sensor simulator              |
      |                       v
      +---- HTTP POST ----> FastAPI model service
                                  |
                    +-------------+-------------+
                    |                           |
             Prediction + store           Threshold check
                    |                      probability >= 0.70
                    v                           |
              Streamlit UI                 Webhook / email
```

## Quick start (local Python)

Python 3.10+ is recommended.

1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Train the model:

   ```bash
   python train_model.py
   ```

4. Start the API in terminal 1:

   ```bash
   uvicorn app.api:app --host 0.0.0.0 --port 8000
   ```

5. Start the dashboard in terminal 2:

   ```bash
   streamlit run dashboard.py
   ```

6. Start the simulator in terminal 3:

   ```bash
   python simulator.py
   ```

Open the dashboard at http://localhost:8501 and API docs at http://localhost:8000/docs.

## Docker deployment

```bash
docker compose up --build
```

Open:
- Dashboard: http://localhost:8501
- API health: http://localhost:8000/health
- API docs: http://localhost:8000/docs

The simulator runs as a separate Compose service and sends a reading every 2 seconds by default.

Stop the stack:

```bash
docker compose down
```

## API

- `GET /health` — service and model status
- `POST /predict` — score one sensor reading
- `GET /latest` — most recent prediction
- `GET /alerts` — recent alerts

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"machine_id":"PRESS-01","temperature":86,"vibration":8.2,"pressure":4.1,"rpm":1750,"current":19.5,"acoustic":83}'
```

## Alert configuration

Default threshold: `0.70`.

Webhook:
- Set `ALERT_WEBHOOK_URL` to an endpoint that accepts a JSON POST.
- The payload includes machine ID, probability, threshold, timestamp, and sensor values.

Email (optional):
- Set `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_EMAIL_FROM`, and `ALERT_EMAIL_TO`.
- For TLS SMTP, use port 587. Use an app password where your provider requires one.
- Email failures are logged and do not stop ingestion.

Example environment variables:

```bash
ALERT_THRESHOLD=0.70
ALERT_WEBHOOK_URL=https://your-webhook.example/maintenance
SMTP_HOST=
SMTP_PORT=587
SMTP_USER=
SMTP_PASSWORD=
ALERT_EMAIL_FROM=
ALERT_EMAIL_TO=
```

## Model and data notes

`train_model.py` creates a reproducible synthetic dataset with a binary target `failure_within_24h`, trains a preprocessing + Random Forest pipeline, and writes:
- `models/failure_model.joblib`
- `models/metrics.json`

The synthetic label is generated from a transparent risk function to make the example runnable without proprietary industrial data. Replace this generator with historical CMMS/SCADA-labelled data before real deployment. Evaluate precision, recall, PR-AUC, calibration, false-alert rate, and lead time on a time-based holdout split. Avoid random splits when data has temporal leakage.

## Robustness considerations

- Missing sensor values are imputed by the fitted median imputer.
- API rejects non-finite values and validates incoming fields.
- The simulator occasionally omits a sensor value to exercise missing-data handling.
- Sensor drift is not automatically corrected. Monitor rolling distributions and alert on sustained shifts; retrain only after investigating sensor calibration and process changes.
- For production, add authentication, TLS, durable storage, Kafka or a managed stream platform, schema registry, model/version tracking, retries/dead-letter queues, observability, and high-availability deployment.

## Project structure

```text
predictive_maintenance_dashboard/
├── app/
│   ├── __init__.py
│   ├── api.py
│   └── schemas.py
├── data/
├── models/
├── dashboard.py
├── simulator.py
├── train_model.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## Runbook

### First-time deployment
1. Install Docker Engine and the Docker Compose plugin.
2. Copy `.env.example` to `.env` and configure alert settings if required.
3. Run `docker compose up --build -d`.
4. Check `http://localhost:8000/health`.
5. Check dashboard at `http://localhost:8501`.
6. Inspect logs with `docker compose logs -f api simulator dashboard`.

### Operations
- Check API health and container status.
- Verify simulator readings are advancing in the dashboard.
- Review alert history and webhook/email delivery logs.
- Keep a copy of the trained model and its metrics with each release.

### Updating the model
1. Replace synthetic generation with a validated historical dataset.
2. Update `train_model.py` to load approved labelled data.
3. Train and evaluate using a time-based holdout.
4. Review recall, precision, calibration, and false-alert burden with maintenance stakeholders.
5. Deploy the versioned model in a controlled release and monitor performance.

### Troubleshooting
- **API reports model unavailable:** run `python train_model.py` or rebuild the image; confirm `models/failure_model.joblib` exists.
- **Dashboard cannot connect:** confirm API is healthy; Docker services use `http://api:8000` internally.
- **No alerts:** confirm probability exceeds `ALERT_THRESHOLD`; configure webhook/SMTP variables and inspect API logs.
- **Port conflict:** change host-side ports in `docker-compose.yml`.

import os
import time
import requests
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Predictive Maintenance", page_icon="🛠️", layout="wide")
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
st.title("🛠️ Predictive Maintenance Dashboard")
st.caption("Live simulated equipment telemetry • Failure prediction horizon: next 24 hours")

@st.cache_data(ttl=2)
def get_json(endpoint):
    try:
        response = requests.get(f"{API_URL}/{endpoint}", timeout=3)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None

latest = get_json("latest")
history = get_json("readings?limit=100") or []
alerts = get_json("alerts?limit=20") or []

if not latest or "failure_probability" not in latest:
    st.warning("Waiting for sensor readings. Ensure the API and simulator are running.")
    st.code("python simulator.py")
    st.stop()

prob = float(latest["failure_probability"])
threshold = float(latest.get("threshold", 0.70))
status = "HIGH RISK — ACTION REQUIRED" if prob >= threshold else "Normal monitoring"
c1, c2, c3 = st.columns(3)
c1.metric("Failure probability (24h)", f"{prob:.1%}", delta=f"Threshold {threshold:.0%}")
c2.metric("Machine", latest["machine_id"])
c3.metric("Alert status", "TRIGGERED" if latest["alert"] else "Normal")
if latest["alert"]:
    st.error(status)
else:
    st.success(status)

st.subheader("Latest sensor values")
sensor_cols = ["temperature", "vibration", "pressure", "rpm", "current", "acoustic"]
labels = ["Temperature (°C)", "Vibration (mm/s)", "Pressure (bar)", "Speed (RPM)", "Current (A)", "Acoustic (dB)"]
cols = st.columns(3)
for i, (key, label) in enumerate(zip(sensor_cols, labels)):
    value = latest.get(key)
    cols[i % 3].metric(label, "Missing" if value is None else f"{value:,.2f}")

st.subheader("Sensor and risk trends")
if history:
    df = pd.DataFrame(history)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    tab1, tab2 = st.tabs(["Failure probability", "Sensor metrics"])
    with tab1:
        fig = px.line(df, x="timestamp", y="failure_probability", color="machine_id",
                      range_y=[0, 1], title="Predicted failure probability")
        fig.add_hline(y=threshold, line_dash="dash", annotation_text="Alert threshold")
        st.plotly_chart(fig, use_container_width=True)
    with tab2:
        selected = st.selectbox("Select sensor", sensor_cols)
        fig = px.line(df, x="timestamp", y=selected, color="machine_id", title=f"{selected} over time")
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No trend data yet.")

st.subheader("Recent alerts")
if alerts:
    alert_df = pd.DataFrame(alerts).sort_values("timestamp", ascending=False)
    st.dataframe(alert_df[["timestamp", "machine_id", "failure_probability", "threshold", "message"]],
                 use_container_width=True, hide_index=True)
else:
    st.info("No threshold alerts recorded yet.")

st.caption("Demo only: synthetic sensor data and synthetic labels. Not validated for real equipment.")
time.sleep(2)
st.rerun()

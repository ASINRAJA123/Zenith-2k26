"""Store manager dashboard.

    streamlit run app.py

Reads outputs/ written by `python run_pipeline.py run ...`.
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Phantom Stock-Out Detector", layout="wide")
OUT = Path(st.sidebar.text_input("Outputs folder", "outputs"))


@st.cache_data
def load(out: str):
    alerts = pd.read_csv(Path(out) / "alerts_all_days.csv", parse_dates=["date"])
    panel = pd.read_csv(Path(out) / "scored_panel.csv.gz", parse_dates=["date"])
    metrics = json.loads((Path(out) / "metrics.json").read_text())
    return alerts, panel, metrics


if not (OUT / "alerts_all_days.csv").exists():
    st.error("No outputs found. Run: python run_pipeline.py run --data data/sample")
    st.stop()

alerts, panel, metrics = load(str(OUT))

st.title("Go check this shelf")
st.caption("Phantom Stock-Out Detector - Team FLYERS - Zenith'2k26 RT-01")

c = st.columns(4)
c[0].metric("Precision@20", metrics.get("precision_at_20", "n/a"))
c[1].metric("Phantom events caught", metrics.get("event_recall", "n/a"))
c[2].metric("Baseline (7 zero days)", metrics.get("baseline_7_zero_days_precision_at_20", "n/a"))
c[3].metric("Est. Rs recovered / year", f"{metrics.get('annual_margin_recovered_rupees', 0):,}")

store = st.sidebar.selectbox("Store", sorted(alerts["store_id"].unique()))
days = sorted(alerts.loc[alerts["store_id"] == store, "date"].dt.date.unique())
day = st.sidebar.selectbox("Morning of", days[::-1])

todays = alerts[(alerts["store_id"] == store) & (alerts["date"].dt.date == day)]
st.subheader(f"{store} - {day}: {len(todays)} shelves to check")
show = ["rank", "sku_id", "confidence", "value_at_risk", "signal", "reason"]
if "is_phantom" in todays.columns:
    show.append("is_phantom")
st.dataframe(todays[show], hide_index=True, use_container_width=True)

if len(todays):
    sku = st.selectbox("Why was this flagged? Pick a SKU", todays["sku_id"])
    s = panel[(panel["store_id"] == store) & (panel["sku_id"] == sku)]
    s = s[s["date"].dt.date <= day].tail(60)
    fig = go.Figure()
    fig.add_bar(x=s["date"], y=s["units_sold"], name="Units sold", marker_color="#1F4788")
    fig.add_scatter(x=s["date"], y=s["expected"], name="Expected demand",
                    line=dict(color="#0B7A75", dash="dot"))
    fig.add_scatter(x=s["date"], y=s["on_hand"], name="System stock",
                    line=dict(color="#C2410C", width=3), yaxis="y2")
    fig.update_layout(height=420, legend=dict(orientation="h"),
                      yaxis=dict(title="Units sold / expected"),
                      yaxis2=dict(title="System stock", overlaying="y", side="right"))
    st.plotly_chart(fig, use_container_width=True)
    st.info(todays.loc[todays["sku_id"] == sku, "reason"].iloc[0])

with st.expander("Model and evaluation details"):
    st.json(metrics)

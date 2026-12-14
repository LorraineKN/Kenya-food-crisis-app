# Streamlit web app: monthly IPC Phase 3+ risk for Kenya's ASAL sub-counties
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # makes ffi_models importable for unpickling
import ffi_models                       # noqa: F401

st.set_page_config(page_title="Kenya ASAL food-crisis early warning", layout="wide")
st.title("Kenya ASAL food-crisis early warning")
st.caption("Probability that each sub-county is in IPC Phase 3 (Crisis) or worse 3 and 6 months ahead. "
           "Model: see the accompanying article. Supports, and does not replace, the IPC consensus process.")

@st.cache_resource
def load():
    bundles = {int(p.stem.split("_h")[-1]): joblib.load(p) for p in sorted((ROOT / "models").glob("ipc3plus_h*.joblib"))}
    latest = pd.read_csv(ROOT / "deploy" / "latest_features.csv", parse_dates=["date"])
    return bundles, latest

def predict(bundle, d):
    if bundle["kind"] == "stack":
        return bundle["model"].predict_proba(d)[:, 1]
    return bundle["calibrator"].predict(bundle["model"].predict_proba(d[bundle["features"]])[:, 1])

bundles, latest = load()
uploaded = st.sidebar.file_uploader("Optional: upload a newer latest_features.csv", type="csv")
if uploaded is not None:
    latest = pd.read_csv(uploaded, parse_dates=["date"])
h = st.sidebar.radio("Forecast horizon (months)", sorted(bundles), horizontal=True)
b = bundles[h]
latest = latest.copy()
latest["probability"] = predict(b, latest).round(3)
latest["alert"] = np.where(latest["probability"] >= b["threshold"], "ALERT", "")
counties = sorted(latest["adm1_name"].unique())
pick = st.sidebar.multiselect("Counties", counties, default=counties)
view = latest[latest["adm1_name"].isin(pick)]

c1, c2, c3 = st.columns(3)
c1.metric("Issue month", str(view["date"].max().date()))
c2.metric("Sub-counties on alert", int((view["alert"] == "ALERT").sum()))
c3.metric("Model", f'{b["name"]} (trained to {b["trained_until"]})')

summary = (view.groupby("adm1_name").agg(max_probability=("probability", "max"),
                                         subcounties_on_alert=("alert", lambda s: int((s == "ALERT").sum())),
                                         subcounties=("adm2_pcode", "count"))
               .sort_values("max_probability", ascending=False))
st.subheader("County summary")
st.bar_chart(summary["max_probability"])
st.dataframe(summary, use_container_width=True)
st.subheader("Sub-county detail")
detail = view[["adm1_name", "adm2_name", "adm2_pcode", "probability", "alert"]].sort_values("probability", ascending=False)
st.dataframe(detail, use_container_width=True)
st.download_button("Download risk table (CSV)", detail.to_csv(index=False), file_name=f"risk_h{h}.csv")

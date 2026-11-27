"""Interactive exploratory dashboard; educational use only, not medical advice."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import plotly.express as px
import streamlit as st
from src.anomaly_rules import apply_rules
from src.anomaly_models import detect_anomalies
from src.data_generator import generate_sleep_data
from src.feature_engineering import engineer_features
from src.preprocessing import prepare_data

st.set_page_config(page_title="Sleep Pattern Analysis", page_icon="🌙", layout="wide")
st.title("🌙 Sleep Pattern Analysis")
st.caption("Educational and analytical tool only — not a medical diagnostic device. Review concerns with a healthcare professional.")
uploaded = st.sidebar.file_uploader("Upload sleep CSV", type="csv")
sample = st.sidebar.toggle("Use generated sample data", value=uploaded is None)
contamination = st.sidebar.slider("Model contamination", .01, .25, .08, .01)
if uploaded:
    raw = pd.read_csv(uploaded)
elif sample:
    raw = generate_sleep_data(users=12, nights_per_user=45)
else:
    st.info("Upload a CSV or select sample data."); st.stop()
data = engineer_features(prepare_data(raw, cap_outliers=False)); data = apply_rules(data)
try: data, _ = detect_anomalies(data, contamination=contamination)
except ValueError as exc: st.error(str(exc)); st.stop()
score_cols = [c for c in data if c.endswith("_score") and c.removesuffix("_score") in ("isolation_forest", "local_outlier_factor", "one_class_svm", "dbscan")]
data["ensemble_score"] = data[score_cols].mean(axis=1); data["flagged"] = data["rule_anomaly"] | data["ensemble_anomaly"]
c1,c2,c3=st.columns(3)
c1.metric("Average sleep", f"{data.sleep_duration.mean():.1f} h" if "sleep_duration" in data else "Unavailable")
c2.metric("Average quality", f"{data.quality_of_sleep.mean():.1f}/10" if "quality_of_sleep" in data else "Unavailable")
c3.metric("Flagged nights", f"{data.flagged.mean():.1%}")
methods=[c for c in data if c.endswith("_anomaly")]
method=st.selectbox("Anomaly method", methods, format_func=lambda x:x.removesuffix("_anomaly").replace("_"," ").title())
if "user_id" in data:
    users=["All users"]+sorted(data.user_id.dropna().astype(str).unique().tolist()); selected=st.selectbox("User drill-down",users)
    if selected!="All users": data=data[data.user_id.astype(str)==selected]
if "date" in data:
    data["date"]=pd.to_datetime(data["date"],errors="coerce")
    if "sleep_duration" in data:
        hover=[c for c in ["user_id","anomaly_reason"] if c in data]
        st.plotly_chart(px.scatter(data,x="date",y="sleep_duration",color=method,title="Sleep duration timeline",hover_data=hover),use_container_width=True)
if {"sleep_duration","sleep_efficiency"}.issubset(data.columns):
    st.plotly_chart(px.scatter(data,x="sleep_duration",y="sleep_efficiency",color=method,title="Duration vs efficiency"),use_container_width=True)
flagged=data[data[method].astype(bool)]
st.subheader("Flagged records"); st.dataframe(flagged, use_container_width=True)
st.download_button("Export flagged records CSV",flagged.to_csv(index=False).encode(),"flagged_sleep_records.csv","text/csv")

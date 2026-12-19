import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "electricity_theft_model.joblib"
DATA_PATH = ROOT / "data" / "electricity_consumption_synthetic.csv"

st.set_page_config(page_title="Electricity Anomaly Detection", page_icon="⚡", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

bundle = load_bundle()
model = bundle["model"]
features = bundle["features"]
metrics = bundle["metrics"]
data = pd.read_csv(DATA_PATH)

st.title("⚡ AI-Based Electricity Theft Detection")
st.caption("Machine-learning prototype for identifying unusual electricity-consumption patterns.")
st.warning("Educational prototype only: a flagged reading is an anomaly for investigation, not proof of electricity theft. The included dataset is synthetic.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Dataset records", f"{len(data):,}")
c2.metric("Model accuracy", f"{metrics['accuracy']*100:.1f}%")
c3.metric("Precision", f"{metrics['precision']*100:.1f}%")
c4.metric("Recall", f"{metrics['recall']*100:.1f}%")

tab1, tab2, tab3 = st.tabs(["🔎 Predict", "📊 Dataset insights", "ℹ️ About project"])

with tab1:
    st.subheader("Check a consumer's usage pattern")
    left, right = st.columns(2)
    with left:
        avg_usage = st.number_input("Average monthly usage (kWh)", min_value=10.0, max_value=2000.0, value=240.0, step=5.0)
        night_ratio = st.slider("Night usage ratio", 0.0, 1.0, 0.30, 0.01)
        weekend_ratio = st.slider("Weekend usage ratio", 0.1, 2.0, 1.0, 0.01)
    with right:
        monthly_change = st.slider("Monthly usage change (%)", -90.0, 150.0, 0.0, 1.0)
        voltage = st.number_input("Average voltage (V)", min_value=150.0, max_value=300.0, value=230.0, step=1.0)
        previous_usage = st.number_input("Previous month's usage (kWh)", min_value=10.0, max_value=3000.0, value=240.0, step=5.0)

    if st.button("Predict pattern", type="primary", use_container_width="stretch"):
        row = pd.DataFrame([{
            "Average_Usage_kWh": avg_usage,
            "Night_Usage_Ratio": night_ratio,
            "Weekend_Usage_Ratio": weekend_ratio,
            "Monthly_Change_Percent": monthly_change,
            "Average_Voltage_V": voltage,
            "Previous_Month_Usage_kWh": previous_usage
        }])[features]
        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0][1])
        st.progress(probability, text=f"Model anomaly score: {probability*100:.1f}%")
        if prediction == 1:
            st.error("Potentially unusual consumption pattern detected.")
            st.write("Recommended action: verify meter readings, billing history, and site conditions before drawing any conclusion.")
        else:
            st.success("No unusual pattern flagged by this prototype.")
        st.caption("The score is a model output, not a calibrated probability of theft.")

with tab2:
    st.subheader("Dataset overview")
    counts = data["Potential_Anomaly"].value_counts().rename(index={0:"No anomaly",1:"Potential anomaly"})
    st.bar_chart(counts)
    st.subheader("Average usage distribution")
    st.line_chart(data["Average_Usage_kWh"].head(100))
    st.subheader("Sample records")
    st.dataframe(data.head(20), use_container_width="stretch")
    st.download_button("Download sample dataset (CSV)", data=DATA_PATH.read_bytes(),
                       file_name="electricity_consumption_synthetic.csv", mime="text/csv")

with tab3:
    st.subheader("Project objectives")
    st.markdown("""
    - Explore electricity-consumption patterns.
    - Train a Random Forest classification model.
    - Flag records that resemble unusual patterns in the training data.
    - Display an interactive dashboard for demonstration.

    **Technology stack:** Python, Pandas, NumPy, Scikit-learn, Joblib, Streamlit.

    **Dataset note:** The bundled CSV is generated synthetic data. It is suitable for demonstrating the end-to-end workflow, but it cannot establish real-world detection performance. For a real deployment, use authorized, representative, labelled utility data and validate across customers and time periods.
    """)
    st.write("Model evaluation on held-out synthetic test data:")
    st.json({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items() if k != "features"})

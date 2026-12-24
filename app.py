"""ChurnIQ dashboard (Streamlit).

First run:  python train_model.py   # creates artifacts/model.joblib
Then:       streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "artifacts" / "model.joblib"
DATA_PATH = HERE / "data" / "Telco-Customer-Churn.csv"

CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def main() -> None:
    st.set_page_config(page_title="ChurnIQ", layout="wide")
    st.title("ChurnIQ — customer churn risk")
    st.caption(
        "Trained on the public IBM Telco Customer Churn sample (7,043 fictional "
        "customers, 26.5% churn). A portfolio project, not a production system."
    )

    df = load_data()
    churn_rate = (df["Churn"] == "Yes").mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Churn rate", f"{churn_rate:.1%}")
    c3.metric("Median tenure (months)", f"{df['tenure'].median():.0f}")

    st.subheader("Churn rate by contract type")
    by_contract = (
        df.assign(flag=(df["Churn"] == "Yes").astype(int))
        .groupby("Contract")["flag"]
        .mean()
        .reindex(["Month-to-month", "One year", "Two year"])
    )
    st.bar_chart(by_contract)

    st.subheader("Score one customer")
    if not MODEL_PATH.exists():
        st.warning("No trained model found. Run `python train_model.py` first, then reload.")
        return
    bundle = load_model()

    values: dict = {}
    left, right = st.columns(2)
    with left:
        values["SeniorCitizen"] = int(st.checkbox("Senior citizen"))
        values["tenure"] = st.slider("Tenure (months)", 0, 72, 12)
        values["MonthlyCharges"] = st.number_input("Monthly charges ($)", 0.0, 200.0, 65.0)
        values["TotalCharges"] = st.number_input(
            "Total charges ($)", 0.0, 10000.0, float(values["tenure"] * 65)
        )
    with right:
        for col, options in CATEGORICAL_OPTIONS.items():
            values[col] = st.selectbox(col, options)

    if st.button("Predict churn risk"):
        row = pd.DataFrame([{col: values[col] for col in bundle["features"]}])
        proba = float(bundle["pipeline"].predict_proba(row)[0, 1])
        threshold = bundle["threshold"]
        band = "High" if proba >= threshold else "Lower"
        st.metric("Churn probability", f"{proba:.1%}", help=f"Flag threshold: {threshold:.3f}")
        st.write(f"Risk band: **{band}** (threshold chosen on training data, F1-optimal).")
        st.caption(
            "Strongest drivers in this dataset: contract type, tenure, internet "
            "service and total charges. A probability is a ranking aid for "
            "retention outreach, not a certainty about one customer."
        )


if __name__ == "__main__":
    main()

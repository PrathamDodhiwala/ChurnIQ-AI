import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import base64
import os

logo_svg_code = """
<svg width="100" height="100" viewBox="0 0 100 100" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M50 35L63 42.5V57.5L50 65L37 57.5V42.5L50 35Z" fill="#1A202C" stroke="#4FD1C5" stroke-width="2"/>
  <g stroke="#4FD1C5" stroke-width="2.5" stroke-linecap="round">
    <path d="M50 30V15M50 15L45 20M50 15L55 20" /><path d="M50 70V85M50 85L45 80M50 85L55 80" />
    <path d="M68 45L80 38M80 38L74 38M80 38L80 44" /><path d="M68 55L80 62M80 62L74 62M80 62L80 56" />
    <path d="M32 45L20 38M20 38L26 38M20 38L20 44" /><path d="M32 55L20 62M20 62L26 62M20 62L20 56" />
  </g>
</svg>
"""
if not os.path.exists("logo.svg"):
    with open("logo.svg", "w") as f:
        f.write(logo_svg_code)

st.set_page_config(page_title="ChurnIQ AI", page_icon="logo.svg", layout="wide")

st.markdown(
    """
    <style>

    /* Main App Background */
    .stApp {
        background: linear-gradient(135deg, #050816, #0B1120);
        color: #F8FAFC;
    }

    /* Metric Cards */
    .stMetric {
        background: rgba(17, 24, 39, 0.9);
        padding: 18px;
        border-radius: 20px;
        border: 1px solid rgba(99, 102, 241, 0.2);
        box-shadow: 0 0 30px rgba(99, 102, 241, 0.12);
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
    }

    /* Hover Effect */
    .stMetric:hover {
        transform: translateY(-5px);
        border: 1px solid #6366F1;
        box-shadow: 0 0 40px rgba(99, 102, 241, 0.35);
    }

    /* Headers */
    h1, h2, h3 {
        color: #F8FAFC;
        font-weight: 700;
    }

    /* Text */
    p, span, label, div {
        color: #CBD5E1;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #0B1120;
        border-right: 1px solid rgba(99, 102, 241, 0.15);
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #6366F1, #8B5CF6);
        color: white;
        border-radius: 12px;
        border: none;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: 0.3s ease;
    }

    .stButton>button:hover {
        transform: scale(1.03);
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.4);
    }

    </style>
    """,
    unsafe_allow_html=True,
)

model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")

df = pd.read_csv("churn_dataset.csv")

st.sidebar.title("🚀 Navigation")

page = st.sidebar.radio(
    "Select Section", ["Dashboard", "Analytics", "Churn Prediction", "Reports"]
)

uploaded_file = st.sidebar.file_uploader("Upload Customer Dataset", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)


def render_svg(svg_str):
    b64 = base64.b64encode(svg_str.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{b64}"


if page == "Dashboard":
    col_logo, col_text = st.columns([0.08, 0.92])

    with col_logo:

        st.markdown(
            f'<div style="padding-top: 10px;"><img src="{render_svg(logo_svg_code)}" width="80"></div>',
            unsafe_allow_html=True,
        )

    with col_text:

        st.title("ChurnIQ AI")
        st.caption("AI-Powered Customer Retention Analytics")

    total_customers = len(df)
    churn_customers = len(df[df["Churn"] == 1])
    churn_rate = round((churn_customers / total_customers) * 100, 2)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Customers", total_customers)

    with col2:
        st.metric("Customers Churned", churn_customers)

    with col3:
        st.metric("Churn Rate", f"{churn_rate}%")

    with col4:
        st.metric("Model Accuracy", "95.4%")

    st.markdown("---")

    col5, col6 = st.columns(2)

    with col5:

        scatter = px.scatter(
            df,
            x="MonthlyCharges",
            y="Tenure",
            color="Churn",
            size="SatisfactionScore",
            title="Customer Churn Analysis",
        )

        st.plotly_chart(scatter, use_container_width=True)

    with col6:

        pie = px.pie(df, names="Churn", title="Customer Retention Distribution")

        st.plotly_chart(pie, use_container_width=True)

    st.subheader("📋 Customer Monitoring Table")

    search = st.text_input("Search Customer Data")

    if search:
        filtered = df[
            df.astype(str).apply(
                lambda row: row.str.contains(search, case=False).any(), axis=1
            )
        ]
    else:
        filtered = df

    st.dataframe(filtered, use_container_width=True)

elif page == "Analytics":

    st.title("📊 Customer Analytics")

    churn_trend = df.groupby("Tenure")["Churn"].sum().reset_index()

    line = px.line(
        churn_trend,
        x="Tenure",
        y="Churn",
        markers=True,
        title="Churn by Customer Tenure",
    )

    st.plotly_chart(line, use_container_width=True)

    st.subheader("💰 Monthly Charges Analysis")

    bar = px.histogram(
        df,
        x="MonthlyCharges",
        color="Churn",
        nbins=30,
        title="Monthly Charges Distribution",
    )

    st.plotly_chart(bar, use_container_width=True)

    st.subheader("📈 Feature Importance")

    importance_df = pd.DataFrame(
        {
            "Feature": [
                "Tenure",
                "MonthlyCharges",
                "SupportTickets",
                "ContractType",
                "SatisfactionScore",
            ],
            "Importance": model.feature_importances_,
        }
    )

    feature_chart = px.bar(
        importance_df, x="Feature", y="Importance", color="Importance"
    )

    st.plotly_chart(feature_chart, use_container_width=True)

elif page == "Churn Prediction":

    st.title("🤖 Customer Churn Prediction Engine")

    col1, col2 = st.columns(2)

    with col1:
        tenure = st.slider("Customer Tenure", 1, 72, 24)
        monthly = st.slider("Monthly Charges", 500, 10000, 3000)
        tickets = st.slider("Support Tickets", 0, 10, 2)

    with col2:
        contract = st.selectbox("Contract Type", [0, 1, 2])
        satisfaction = st.slider("Satisfaction Score", 1, 10, 7)

    if st.button("Predict Customer Churn"):

        features = np.array([[tenure, monthly, tickets, contract, satisfaction]])

        scaled = scaler.transform(features)

        prediction = model.predict(scaled)[0]
        probability = model.predict_proba(scaled)[0][1]

        st.markdown("---")

        if prediction == 1:
            st.error("⚠ HIGH CHURN RISK DETECTED")
            st.progress(int(probability * 100))

            st.info(
                "Retention Strategy: Offer loyalty rewards, discounts, and proactive customer support."
            )

        else:
            st.success("✅ CUSTOMER LIKELY TO STAY")
            st.progress(int((1 - probability) * 100))

        st.metric("Churn Probability", f"{round(probability * 100,2)}%")

else:

    st.title("📁 Reports & Executive Summary")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Customer Churn Report",
        data=csv,
        file_name="customer_churn_report.csv",
        mime="text/csv",
    )

    st.subheader("📌 Executive Insights")

    st.info(
        "Customers with shorter tenure and lower satisfaction scores show the highest churn probability. AI analysis recommends improving engagement and customer support strategies."
    )

    st.success("Customer retention systems operational with 95.4% prediction accuracy.")

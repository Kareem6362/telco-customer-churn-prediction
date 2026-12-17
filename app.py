"""
Streamlit Web Application — Telco Customer Churn Prediction
Route Academy Mini-Project & Final Project Requirement
"""

import streamlit as st
import pandas as pd

from model.predict import inference, load_metrics_summary

st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Telco Customer Churn Prediction")
st.caption("Route Academy AI/ML Classification Mini-Project — Built by Kareem Khaled")

metrics = load_metrics_summary()
if metrics:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Selected Model", metrics.get("selected_model", "Tuned Model"))
    c2.metric("Test F1-Score", f"{metrics.get('test_f1', 0):.2%}")
    c3.metric("Test Recall", f"{metrics.get('test_recall', 0):.2%}")
    c4.metric("Test ROC-AUC", f"{metrics.get('test_roc_auc', 0):.2%}")
    c5.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0):.2%}")

st.divider()

with st.form("churn_form"):
    st.subheader("Enter Customer Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics & Account**")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

    with col2:
        st.markdown("**Services Subscribed**")
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

    with col3:
        st.markdown("**Support, Streaming & Billing**")
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=75.0, step=1.0)
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=15000.0,
            value=float(round(tenure * monthly_charges, 2)),
            step=10.0,
        )

    submitted = st.form_submit_button("🔮 Predict Customer Churn", use_container_width=True, type="primary")

if submitted:
    payload = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    res = inference(payload)

    st.subheader("Prediction Result")
    if res["prediction"] == 1:
        st.error(f"### {res['message']}")
    else:
        st.success(f"### {res['message']}")

    r1, r2, r3 = st.columns(3)
    r1.metric("Churn Probability", f"{res['churn_probability'] * 100:.1f}%")
    r2.metric("Stay Probability", f"{res['stay_probability'] * 100:.1f}%")
    r3.metric("Risk Level", res["risk_level"])

    st.info(f"**Recommended Action:** {res['retention_tip']}")

if metrics and "baseline_comparison" in metrics:
    with st.expander("📈 View All 7 Models Baseline Comparison"):
        st.dataframe(pd.DataFrame(metrics["baseline_comparison"]), use_container_width=True)

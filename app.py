import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

# -------------------------
# Page Config
# -------------------------
st.set_page_config(page_title="UPI Fraud Detection System", layout="wide")

st.title("💳 UPI Fraud Detection System")
st.markdown("### Real-Time Transaction Fraud Risk Monitoring")

# -------------------------
# Load Model & Scaler
# -------------------------
model = joblib.load(os.path.join("models", "best_model.pkl"))
scaler = joblib.load(os.path.join("models", "scaler.pkl"))

# -------------------------
# Session State for History
# -------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -------------------------
# Sidebar Mode Selection
# -------------------------
mode = st.sidebar.radio("Select Mode", ["Transaction Analysis", "Dashboard"])

# ============================================================
# MODE 1: TRANSACTION ANALYSIS
# ============================================================
if mode == "Transaction Analysis":

    st.sidebar.header("Enter Transaction Details")

    amount = st.sidebar.number_input("Transaction Amount", min_value=1.0, value=5000.0)
    hour_of_day = st.sidebar.slider("Hour of Transaction", 0, 23, 14)
    transaction_count_1h = st.sidebar.slider("Transactions in Last 1 Hour", 0, 20, 1)
    transaction_count_24h = st.sidebar.slider("Transactions in Last 24 Hours", 0, 50, 3)
    failed_attempts_24h = st.sidebar.slider("Failed Attempts (24h)", 0, 10, 0)
    new_device = st.sidebar.selectbox("New Device Used?", [0, 1])
    location_change = st.sidebar.selectbox("Location Changed?", [0, 1])
    distance_from_last_txn = st.sidebar.number_input("Distance from Last Transaction (km)", 0.0, 2000.0, 50.0)
    ip_risk_score = st.sidebar.slider("IP Risk Score", 0.0, 1.0, 0.2)
    account_age_days = st.sidebar.number_input("Account Age (days)", 1, 3000, 365)
    is_foreign_ip = st.sidebar.selectbox("Foreign IP?", [0, 1])
    kyc_verified = st.sidebar.selectbox("KYC Verified?", [0, 1])
    new_receiver = st.sidebar.selectbox("New Receiver?", [0, 1])
    is_weekend = st.sidebar.selectbox("Weekend Transaction?", [0, 1])
    transaction_type = st.sidebar.selectbox("Transaction Type", ["P2P", "Merchant"])
    device_type = st.sidebar.selectbox("Device Type", ["Android", "iOS"])

    # -------------------------
    # Create Input DataFrame
    # -------------------------
    input_dict = {
        "amount": amount,
        "hour_of_day": hour_of_day,
        "day_of_week": 3,
        "is_weekend": is_weekend,
        "transaction_count_1h": transaction_count_1h,
        "transaction_count_24h": transaction_count_24h,
        "avg_amount_7d": amount,
        "failed_attempts_24h": failed_attempts_24h,
        "new_receiver": new_receiver,
        "new_device": new_device,
        "location_change": location_change,
        "distance_from_last_txn": distance_from_last_txn,
        "time_since_last_txn": 30,
        "is_foreign_ip": is_foreign_ip,
        "ip_risk_score": ip_risk_score,
        "account_age_days": account_age_days,
        "kyc_verified": kyc_verified,
        "transaction_type": transaction_type,
        "device_type": device_type
    }

    input_df = pd.DataFrame([input_dict])
    input_df = pd.get_dummies(input_df)

    model_columns = scaler.feature_names_in_
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    input_scaled = scaler.transform(input_df)

    # -------------------------
    # Prediction
    # -------------------------
    probability = model.predict_proba(input_scaled)[0][1]
    risk_score = round(probability * 100, 2)

    st.subheader("🔍 Fraud Risk Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Fraud Probability", f"{risk_score}%")

    with col2:
        if risk_score > 70:
            risk_label = "High Risk"
            st.error("🚨 High Risk Transaction")
        elif risk_score > 40:
            risk_label = "Medium Risk"
            st.warning("⚠️ Medium Risk Transaction")
        else:
            risk_label = "Low Risk"
            st.success("✅ Low Risk Transaction")

    st.progress(int(risk_score))

    # -------------------------
    # Save to History
    # -------------------------
    record = input_dict.copy()
    record["risk_score"] = risk_score
    record["risk_level"] = risk_label

    st.session_state.history.append(record)

    st.markdown("---")
    st.subheader("📜 Recent Transactions")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df.tail(10), use_container_width=True)

    # -------------------------
    # Feature Importance
    # -------------------------
    st.sidebar.markdown("### 🔎 Model Insights")
    if st.sidebar.checkbox("Show Feature Importance"):
        importances = model.feature_importances_
        feature_names = model.feature_names_in_

        imp_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False).head(10)

        fig, ax = plt.subplots()
        ax.barh(imp_df["Feature"], imp_df["Importance"])
        ax.invert_yaxis()
        st.pyplot(fig)

# ============================================================
# MODE 2: DASHBOARD
# ============================================================
elif mode == "Dashboard":

    st.subheader("📊 Fraud Monitoring Dashboard")

    if st.session_state.history:

        hist_df = pd.DataFrame(st.session_state.history)

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Transactions", len(hist_df))
        col2.metric("High Risk Count", (hist_df["risk_level"] == "High Risk").sum())
        col3.metric("Average Risk Score", round(hist_df["risk_score"].mean(), 2))

        st.markdown("### Risk Score Distribution")
        st.bar_chart(hist_df["risk_score"])

    else:
        st.info("No transactions recorded yet. Analyze some transactions first.")
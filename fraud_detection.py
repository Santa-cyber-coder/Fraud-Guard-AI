import streamlit as st
import pandas as pd
import joblib

# Set page configuration for a professional dashboard look
st.set_page_config(
    page_title="Fraud Guard AI",
    page_icon="🛡️",
    layout="centered"
)

# Load the pre-trained model
model = joblib.load("fraud_detection_pipeline.pkl")

# --- UI Header ---
st.markdown("<h1 style='text-align: center; color: #1E3A8A;'>🛡️ Fraud Guard AI</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #6B7280;'>Real-time Machine Learning Financial Transaction Risk Assessment</p>", unsafe_allow_html=True)
st.divider()

st.subheader("💡 Transaction Details")
st.caption("Please fill out the financial information below to evaluate risk assessment factors.")

# --- UI Input Layout ---
# Split inputs into two beautiful parallel columns
col1, col2 = st.columns(2)

with col1:
    transaction_type = st.selectbox(
        "Transaction Type", 
        ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN"],
        help="Select the classification of financial movement."
    )
    oldbalanceOrg = st.number_input("Sender Starting Balance ($)", min_value=0.0, value=10000.0, step=500.0)
    oldbalanceDest = st.number_input("Receiver Starting Balance ($)", min_value=0.0, value=0.0, step=500.0)

with col2:
    amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=1000.0, step=100.0)
    newbalanceOrig = st.number_input("Sender Ending Balance ($)", min_value=0.0, value=9000.0, step=500.0)
    newbalanceDest = st.number_input("Receiver Ending Balance ($)", min_value=0.0, value=0.0, step=500.0)

st.divider()

# --- Center the Predict Button ---
_, btn_col, _ = st.columns([1, 2, 1])

with btn_col:
    predict_clicked = st.button("🔍 Analyze Transaction Risk", use_container_width=True)

# --- Prediction & Results Output ---
if predict_clicked:
    input_data = pd.DataFrame([{
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest
    }])

    # Add a smooth loading spinner during prediction execution
    with st.spinner("Running fraud evaluation models..."):
        prediction = model.predict(input_data)[0]
    
    st.subheader("📊 Assessment Result")
    
    if prediction == 1:
        st.error("🚨 **High Risk Detected:** This transaction displays strong patterns matching historical fraud templates.")
        st.warning("Action Recommended: Suspend transaction transfer immediately and trigger an active account freeze request.")
    else:
        st.success("✅ **Clear / Low Risk:** This transaction matches normal consumer account behavioral profiles.")
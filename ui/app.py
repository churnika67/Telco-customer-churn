import streamlit as st
import requests
import json

st.set_page_config(page_title="Telco Churn Predictor", page_icon="🔮")

st.title("🔮 Telco Customer Churn Predictor")
st.markdown("Enter customer details to predict the likelihood of churn.")

# API URL
# When running in docker, using service name 'churn-api'
# When running locally, localhost
API_URL = "http://churn-api:8000/predict" 
# Fallback for local run if not in docker network (user might run streamlit locally)
# We can check env var or just try
if st.checkbox("Running Locally? (Check if not using Docker Compose)"):
    API_URL = "http://localhost:8000/predict"

with st.form("prediction_form"):
    st.header("Customer Demographics")
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
        Partner = st.selectbox("Partner", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["Yes", "No"])
    with col2:
        tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=1)

    st.header("Services")
    col3, col4 = st.columns(2)
    with col3:
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
        InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        OnlineBackup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    with col4:
        DeviceProtection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        TechSupport = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        StreamingMovies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    st.header("Account Info")
    col5, col6 = st.columns(2)
    with col5:
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
        PaymentMethod = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    with col6:
        MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, value=0.0)
        TotalCharges = st.number_input("Total Charges", min_value=0.0, value=0.0)

    submit = st.form_submit_button("Predict Churn")

if submit:
    data = {
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }
    
    try:
        response = requests.post(API_URL, json=data)
        if response.status_code == 200:
            result = response.json()
            churn = result["Churn_Prediction"]
            prob = result["Churn_Probability"]
            
            if churn == "Yes":
                st.error(f"Prediction: **Churn** (Probability: {prob:.2f})")
            else:
                st.success(f"Prediction: **No Churn** (Probability: {prob:.2f})")
        else:
            st.error(f"Error: {response.text}")
    except Exception as e:
        st.error(f"Connection Error: {e}")

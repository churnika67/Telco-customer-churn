from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn
import os

app = FastAPI(title="Telco Customer Churn Prediction API")

# Path to model
MODEL_PATH = os.getenv("MODEL_PATH", "../best_model.pkl")

model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        model = joblib.load(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model from {MODEL_PATH}: {e}")
        model = None

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def read_root():
    return {"message": "Churn Prediction API is running. use /predict endpoint for predictions."}

@app.post("/predict")
def predict(data: CustomerData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please ensure training has run/completed.")
    
    # Convert input to DataFrame
    input_dict = data.dict()
    df = pd.DataFrame([input_dict])
    
    # The pipeline expects specific types and handling
    # The pipeline handles preprocessing (OneHot, Scaling, etc.)
    # Ensure correct types if needed (pydantic handles most)
    
    try:
        prediction = model.predict(df)
        probability = model.predict_proba(df)[0][1] if hasattr(model, "predict_proba") else None
        
        result = {
            "Churn_Prediction": "Yes" if prediction[0] == 1 else "No",
            "Churn_Probability": float(probability) if probability is not None else "N/A"
        }
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

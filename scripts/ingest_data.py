import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
import os

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
DB_PATH = os.path.join(BASE_DIR, "churn_data.db")
DB_CONNECTION_STR = f"sqlite:///{DB_PATH}"

def ingest_data():
    print(f"Reading CSV from {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)

    # Data Cleaning: TotalCharges to numeric
    # ' ' (space) causes error, coerce to NaNs
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Fill missing TotalCharges with 0 or median? 
    # Logic: If tenure is 0, TotalCharges is probably 0. Let's check.
    # For now, let's just drop them or fill with 0 since it's likely very few rows (usually 11 rows in this dataset).
    # We will fill with 0 to be safe for DB ingestion.
    df['TotalCharges'] = df['TotalCharges'].fillna(0.0)

    print("Normalizing data into 3 tables...")

    # 1. Demographics
    demographics_cols = ['customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents']
    df_demographics = df[demographics_cols].copy()

    # 2. Services
    services_cols = ['customerID', 'PhoneService', 'MultipleLines', 'InternetService', 
                     'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                     'StreamingTV', 'StreamingMovies']
    df_services = df[services_cols].copy()

    # 3. Account
    account_cols = ['customerID', 'tenure', 'Contract', 'PaperlessBilling', 
                    'PaymentMethod', 'MonthlyCharges', 'TotalCharges', 'Churn']
    df_account = df[account_cols].copy()

    print(f"Connecting to database at {DB_CONNECTION_STR}...")
    engine = create_engine(DB_CONNECTION_STR)

    # Write tables
    # if_exists='replace' to allow re-running ingestion
    print("Writing 'demographics' table...")
    df_demographics.to_sql('demographics', engine, index=False, if_exists='replace')

    print("Writing 'services' table...")
    df_services.to_sql('services', engine, index=False, if_exists='replace')

    print("Writing 'account' table...")
    df_account.to_sql('account', engine, index=False, if_exists='replace')
    
    # Create indices for better join performance
    with engine.connect() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_demo_id ON demographics(customerID)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_services_id ON services(customerID)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_account_id ON account(customerID)"))

    print("Ingestion complete!")

if __name__ == "__main__":
    ingest_data()

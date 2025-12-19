import pandas as pd
from sqlalchemy import create_engine
import os

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "churn_data.db")
DB_CONNECTION_STR = f"sqlite:///{DB_PATH}"

def load_data_from_db():
    """
    Loads data from SQLite database using SQL JOINS to reconstruct the full dataset.
    Returns: pd.DataFrame
    """
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Database not found at {DB_PATH}. Run scripts/ingest_data.py first.")

    engine = create_engine(DB_CONNECTION_STR)

    query = """
    SELECT 
        d.customerID, d.gender, d.SeniorCitizen, d.Partner, d.Dependents,
        s.PhoneService, s.MultipleLines, s.InternetService, s.OnlineSecurity, 
        s.OnlineBackup, s.DeviceProtection, s.TechSupport, s.StreamingTV, s.StreamingMovies,
        a.tenure, a.Contract, a.PaperlessBilling, a.PaymentMethod, a.MonthlyCharges, 
        a.TotalCharges, a.Churn
    FROM demographics d
    JOIN services s ON d.customerID = s.customerID
    JOIN account a ON d.customerID = a.customerID
    """
    
    # print("Executing SQL JOIN query...")
    df = pd.read_sql(query, engine)
    return df

if __name__ == "__main__":
    df = load_data_from_db()
    print(f"Successfully loaded {len(df)} rows and {len(df.columns)} columns.")
    print("Columns:", df.columns.tolist())
    print("Sample:\n", df.head())

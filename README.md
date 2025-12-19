# Telco Customer Churn Classification

An end-to-end Machine Learning project to predict Telco customer churn, featuring a normalized database, extensive experiment tracking (MLflow/Dagshub), and a deployed API + UI.

## Project Architecture
1.  **Data**: CSV -> Ingested to SQLite (Normalized) -> Loaded to DataFrame.
2.  **Model**: Classification (Logistic Regression, Random Forest, SVC, XGBoost).
3.  **Tracking**: MLflow & Dagshub.
4.  **Deployment**: FastAPI (Backend) + Streamlit (Frontend) via Docker.

## Prerequisites
- Python 3.8+
- Docker & Docker Compose
- Dagshub Account (for experiment tracking)

## Setup Instructions

### 1. Environment Variables
You **MUST** set your Dagshub credentials for the notebook to log experiments.
```bash
export MLFLOW_TRACKING_USERNAME="churireddy2003"
export MLFLOW_TRACKING_PASSWORD="<YOUR_DAGSHUB_TOKEN>"
```

### 2. Local Setup
1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Run Data Ingestion (creates `churn_data.db`):
    ```bash
    python scripts/ingest_data.py
    ```
3.  Open the Notebook:
    ```bash
    jupyter notebook end_to_end_classification.ipynb
    ```
    - Run all cells to execute the 16 experiments and **generate `best_model.pkl`**.
    - **Crucial**: The `best_model.pkl` file is required for the Docker build.

### 3. Docker Deployment
Once `best_model.pkl` is generated in the project root:

1.  Build and Run:
    ```bash
    docker-compose up --build
    ```
2.  Access Services:
    - **API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
    - **Streamlit UI**: [http://localhost:8501](http://localhost:8501)

## Experiment Details
We run 16 experiments combining:
- **Algorithms**: LR, RF, SVC, XGB.
- **PCA**: With and Without TruncatedSVD.
- **Tuning**: Default params vs Optuna optimization.

Check the results in the `end_to_end_classification.ipynb` or your Dagshub MLflow UI.

import json
import os

NOTEBOOK_PATH = "end_to_end_classification.ipynb"

def create_notebook():
    cells = []

    # Helper to add markdown
    def add_markdown(source):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.split("\n")]
        })

    # Helper to add code
    def add_code(source):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.split("\n")]
        })

    # --- Notebook Content ---

    add_markdown("# Telco Customer Churn Classification Project\n\nThis notebook demonstrates an end-to-end classification pipeline using the Telco Customer Churn dataset. It covers data ingestion, EDA, preprocessing, extensive experimentation (16 runs) with MLflow/Dagshub tracking, and model selection.")

    add_markdown("## 1. Project Outline\n1. **Load Data**: Ingest CSV into a normalized SQLite database, then join back to a DataFrame.\n2. **EDA**: Explore class balance and correlations.\n3. **Preprocessing**: specific handling for numeric/categorical features.\n4. **Experimentation**: Run 16 experiments (4 algorithms x 4 conditions).\n5. **Evaluation**: Compare by F1-score.\n6. **Deployment**: Export the best model.")

    add_code("""# Setup
import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import mlflow
import dagshub
import optuna
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
# from xgboost import XGBClassifier # Removed due to missing libomp
import joblib

# Set random seed
np.random.seed(42)

# Initialize Dagshub
DAGSHUB_REPO_OWNER = "churireddy2003"
DAGSHUB_REPO_NAME = "my-first-repo"
try:
    dagshub.init(repo_owner=DAGSHUB_REPO_OWNER, repo_name=DAGSHUB_REPO_NAME, mlflow=True)
except Exception as e:
    print(f"Dagshub init warning: {e}")

# Check MLflow tracking URI
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "https://dagshub.com/churireddy2003/my-first-repo.mlflow")
mlflow.set_tracking_uri(tracking_uri)
print(f"MLflow Tracking URI: {tracking_uri}")
""")

    add_markdown("## 2. Load Data\nWe rely on `scripts/ingest_data.py` to create the DB and `scripts/load_data.py` to load it. Here we simulate that flow or directly import the logic.")

    add_code("""# Ensure scripts are in path
sys.path.append(os.path.abspath("scripts"))
from ingest_data import ingest_data
from load_data import load_data_from_db

# Run ingestion (idempotent-ish, or skip if DB exists)
if not os.path.exists("churn_data.db"):
    print("Ingesting data...")
    ingest_data()
else:
    print("Database found. Loading data...")

df = load_data_from_db()

# Pre-cleaning specific to this dataset (already handled partly in ingestion, but good to ensure)
# Drop customerID for ML
if 'customerID' in df.columns:
    df.drop(columns=['customerID'], inplace=True)

# Encode Target
df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

print(f"Data Shape: {df.shape}")
df.head()
""")

    add_markdown("## 3. Exploratory Data Analysis (EDA)")

    add_code("""# Class Balance
sns.countplot(x='Churn', data=df)
plt.title("Class Distribution")
plt.show()

print(df['Churn'].value_counts(normalize=True))
""")

    add_code("""# Correlations (Numeric)
numeric_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(10, 8))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix")
plt.show()
""")

    add_markdown("## 4. Preprocessing Pipeline\n- Numerical: Fill NaNs (median), Standard Scale.\n- Categorical: One-Hot Encode (handle unknown).\n- PCA condition: applied dynamically in experiments.")

    add_code("""# Define Features
X = df.drop(columns=['Churn'])
y = df['Churn']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Identify columns
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

print(f"Numeric: {numeric_features}")
print(f"Categorical: {categorical_features}")

# Base Transformations
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) # sparse=False for PCA compatibility later if needed, or TruncatedSVD
])

# Base Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])
""")

    add_markdown("## 5. Experiment Runner (16 Runs)\nWe run 4 Algorithms x 4 Conditions.\n\nConditions:\n1. PCA + No Tune\n2. PCA + Tune (Optuna)\n3. No PCA + No Tune\n4. No PCA + Tune (Optuna)")

    add_code("""mlflow.set_experiment("Telco_Churn_Classification")

algorithms = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42),
    "SVC": SVC(probability=True, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42)
}

conditions = [
    {"pca": True, "tune": False},
    {"pca": True, "tune": True},
    {"pca": False, "tune": False},
    {"pca": False, "tune": True}
]

def obj_pca_tune(trial, algo_name, pipeline_base, X_tr, y_tr):
    # Suggest params based on algo
    if algo_name == "LogisticRegression":
        C = trial.suggest_float("C", 0.01, 10.0, log=True)
        model = LogisticRegression(C=C, max_iter=1000, random_state=42)
    elif algo_name == "RandomForest":
        n_estimators = trial.suggest_int("n_estimators", 10, 200)
        max_depth = trial.suggest_int("max_depth", 2, 20)
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    elif algo_name == "SVC":
        C = trial.suggest_float("C", 0.1, 10.0, log=True)
        model = SVC(C=C, probability=True, random_state=42)
    elif algo_name == "GradientBoosting":
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3)
        n_estimators = trial.suggest_int("n_estimators", 50, 300)
        model = GradientBoostingClassifier(learning_rate=learning_rate, n_estimators=n_estimators, random_state=42)
    
    # Create temp pipeline to eval
    # Determine step name for clf
    steps = list(pipeline_base.steps)
    steps.append(('clf', model))
    pipe = Pipeline(steps)
    
    # Simple CV proxy: just fit/score on train or use cross_val_score. 
    # For speed in this demo, we'll split X_tr again or just use cross_val
    from sklearn.model_selection import cross_val_score
    scores = cross_val_score(pipe, X_tr, y_tr, cv=3, scoring='f1')
    return scores.mean()

results = []

for algo_name, base_model in algorithms.items():
    for cond in conditions:
        run_name = f"{algo_name}_PCA-{cond['pca']}_Tune-{cond['tune']}"
        print(f"Running: {run_name}")
        
        with mlflow.start_run(run_name=run_name):
            # 1. Build Pipeline Steps
            steps = [('preprocessor', preprocessor)]
            
            if cond['pca']:
                # Use TruncatedSVD for sparse handling
                steps.append(('pca', TruncatedSVD(n_components=10, random_state=42)))
            
            # 2. Hyperparameter Tuning
            if cond['tune']:
                # Run Optuna
                pipeline_base = Pipeline(steps) # Steps before classifier
                study = optuna.create_study(direction="maximize")
                study.optimize(lambda trial: obj_pca_tune(trial, algo_name, pipeline_base, X_train, y_train), n_trials=5)
                best_params = study.best_params
                mlflow.log_params(best_params)
                
                # Re-instantiate model with best params
                if algo_name == "LogisticRegression":
                    model = LogisticRegression(C=best_params.get("C", 1.0), max_iter=1000, random_state=42)
                elif algo_name == "RandomForest":
                    model = RandomForestClassifier(n_estimators=best_params.get("n_estimators", 100), max_depth=best_params.get("max_depth", None), random_state=42)
                elif algo_name == "SVC":
                    model = SVC(C=best_params.get("C", 1.0), probability=True, random_state=42)
                elif algo_name == "GradientBoosting":
                    model = GradientBoostingClassifier(learning_rate=best_params.get("learning_rate", 0.1), n_estimators=best_params.get("n_estimators", 100), random_state=42)
            else:
                model = base_model
                
            steps.append(('clf', model))
            
            # 3. Train
            full_pipeline = Pipeline(steps)
            full_pipeline.fit(X_train, y_train)
            
            # 4. Predict & Eval
            y_pred = full_pipeline.predict(X_test)
            score = f1_score(y_test, y_pred)
            
            # 5. Log
            mlflow.log_param("algorithm", algo_name)
            mlflow.log_param("use_pca", cond['pca'])
            mlflow.log_param("tuned", cond['tune'])
            mlflow.log_metric("f1_score", score)
            
            # Save Model
            mlflow.sklearn.log_model(full_pipeline, "model")
            
            # Save Metrics
            metrics = {"f1_score": score, "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()}
            with open("metrics.json", "w") as f:
                json.dump(metrics, f)
            mlflow.log_artifact("metrics.json")
            
            results.append({
                "run_name": run_name,
                "f1_score": score,
                "pipeline": full_pipeline
            })
            print(f"Done {run_name}: F1={score:.4f}")

""")

    add_markdown("## 6. Results & Model Selection")

    add_code("""results_df = pd.DataFrame(results).sort_values(by="f1_score", ascending=False)
display(results_df)

best_run = results_df.iloc[0]
best_model = best_run['pipeline']

print(f"Best Model: {best_run['run_name']} with F1: {best_run['f1_score']:.4f}")

# Save best model locally for API
joblib.dump(best_model, "best_model.pkl")
print("Saved best_model.pkl")
""")

    # --- Write File ---
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.5"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open(NOTEBOOK_PATH, 'w') as f:
        json.dump(notebook, f, indent=2)
    
    print(f"Notebook generated at {NOTEBOOK_PATH}")

if __name__ == "__main__":
    create_notebook()

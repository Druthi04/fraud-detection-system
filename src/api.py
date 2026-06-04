import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time fraud detection using XGBoost — by Druthi",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and get feature names
with open("src/models/fraud_detection_model.pkl", "rb") as f:
    model = pickle.load(f)

feature_names = model.get_booster().feature_names

class Transaction(BaseModel):
    TransactionAmt: float = 100.0
    card1: int = 1000
    card2: float = 111.0
    card3: float = 150.0
    card5: float = 226.0
    addr1: float = 299.0
    addr2: float = 87.0
    dist1: float = 0.0
    Transaction_hour: int = 12
    Transaction_day: int = 3

@app.get("/")
def root():
    return {
        "message": "Fraud Detection API is running!",
        "author": "Druthi",
        "model": "XGBoost",
        "roc_auc": 0.9243,
        "pr_auc": 0.6106
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict")
def predict(transaction: Transaction):
    # Create a row of zeros for all 222 features
    row = pd.DataFrame([[0.0] * len(feature_names)], columns=feature_names)

    # Fill in the fields we know
    for field, value in transaction.model_dump().items():
        if field in row.columns:
            row[field] = value

    # Add engineered features
    if "TransactionAmt_log" in row.columns:
        row["TransactionAmt_log"] = np.log1p(transaction.TransactionAmt)
    if "TransactionAmt_zscore" in row.columns:
        row["TransactionAmt_zscore"] = (transaction.TransactionAmt - 134.0) / 213.0
    if "Transaction_hour" in row.columns:
        row["Transaction_hour"] = transaction.Transaction_hour
    if "Transaction_day" in row.columns:
        row["Transaction_day"] = transaction.Transaction_day

    fraud_prob = model.predict_proba(row)[0][1]
    is_fraud = bool(fraud_prob >= 0.5)

    return {
        "transaction_amount": transaction.TransactionAmt,
        "fraud_probability": round(float(fraud_prob), 4),
        "is_fraud": is_fraud,
        "risk_level": "HIGH" if fraud_prob >= 0.7 else "MEDIUM" if fraud_prob >= 0.4 else "LOW",
        "action": "BLOCK" if is_fraud else "APPROVE"
    }

@app.get("/model/info")
def model_info():
    return {
        "model_type": "XGBoost Classifier",
        "author": "Druthi",
        "dataset": "IEEE-CIS Fraud Detection (590k transactions)",
        "features": 222,
        "roc_auc": 0.9243,
        "pr_auc": 0.6106,
        "accuracy": 0.96,
        "fraud_rate_in_training": "3.5%"
    }
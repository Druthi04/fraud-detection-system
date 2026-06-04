"""
Real-time transaction streaming demo
Reads IEEE-CIS transactions and streams them through Kafka
Consumer calls FastAPI and prints live fraud alerts
By Druthi
"""

import json
import time
import random
import requests
import pandas as pd
import numpy as np
from kafka import KafkaProducer, KafkaConsumer
from threading import Thread
from datetime import datetime

KAFKA_BROKER = "localhost:9092"
TOPIC = "transactions"
API_URL = "http://localhost:8000/predict"

print("Loading transaction data...")
df = pd.read_csv("src/data/train_transaction.csv")
fraud_df = df[df["isFraud"] == 1].head(50)
legit_df = df[df["isFraud"] == 0].head(200)
sample_df = pd.concat([fraud_df, legit_df]).sample(frac=1, random_state=42).reset_index(drop=True)
print(f"Loaded {len(sample_df)} transactions ({len(fraud_df)} fraud, {len(legit_df)} legitimate)")

def make_transaction(row):
    return {
        "TransactionID": int(row.get("TransactionID", random.randint(1000000, 9999999))),
        "TransactionAmt": float(row.get("TransactionAmt", 100.0)),
        "card1": int(row.get("card1", 0) if not pd.isna(row.get("card1", 0)) else 0),
        "card2": float(row.get("card2", 0) if not pd.isna(row.get("card2", 0)) else 0),
        "card3": float(row.get("card3", 0) if not pd.isna(row.get("card3", 0)) else 0),
        "card5": float(row.get("card5", 0) if not pd.isna(row.get("card5", 0)) else 0),
        "addr1": float(row.get("addr1", 0) if not pd.isna(row.get("addr1", 0)) else 0),
        "addr2": float(row.get("addr2", 0) if not pd.isna(row.get("addr2", 0)) else 0),
        "dist1": float(row.get("dist1", 0) if not pd.isna(row.get("dist1", 0)) else 0),
        "Transaction_hour": int((row.get("TransactionDT", 0) / 3600) % 24),
        "Transaction_day": int((row.get("TransactionDT", 0) / (3600 * 24)) % 7),
        "actual_fraud": int(row.get("isFraud", 0)),
        "timestamp": datetime.now().isoformat()
    }

def call_api(transaction):
    try:
        payload = {k: v for k, v in transaction.items()
                   if k not in ["TransactionID", "actual_fraud", "timestamp"]}
        response = requests.post(API_URL, json=payload, timeout=5)
        return response.json()
    except Exception as e:
        return {"error": str(e)}

def producer_thread():
    try:
        producer = KafkaProducer(
            bootstrap_servers=KAFKA_BROKER,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            request_timeout_ms=5000
        )
        print(f"\nProducer started — sending to topic '{TOPIC}'")
        print("=" * 65)

        for i, (_, row) in enumerate(sample_df.iterrows()):
            txn = make_transaction(row)
            producer.send(TOPIC, txn)

            result = call_api(txn)
            actual = "FRAUD" if txn["actual_fraud"] == 1 else "LEGIT"

            if "error" not in result:
                predicted = "FRAUD" if result.get("is_fraud") else "LEGIT"
                prob = result.get("fraud_probability", 0)
                risk = result.get("risk_level", "?")
                action = result.get("action", "?")
                match = "✓" if actual == predicted else "✗"

                if result.get("is_fraud"):
                    print(f"[{i+1:3d}] 🚨 FRAUD ALERT! "
                          f"${txn['TransactionAmt']:>8.2f} | "
                          f"Prob: {prob:.3f} | Risk: {risk} | "
                          f"Action: {action} | Actual: {actual} {match}")
                else:
                    print(f"[{i+1:3d}] ✅ Approved    "
                          f"${txn['TransactionAmt']:>8.2f} | "
                          f"Prob: {prob:.3f} | Risk: {risk} | "
                          f"Action: {action} | Actual: {actual} {match}")
            else:
                print(f"[{i+1:3d}] ⚠️  API Error: {result['error']}")

            time.sleep(0.5)

        producer.flush()
        print("\n" + "=" * 65)
        print("All transactions processed!")

    except Exception as e:
        print(f"\nKafka not available — running in API-only mode")
        print("=" * 65)
        for i, (_, row) in enumerate(sample_df.iterrows()):
            txn = make_transaction(row)
            result = call_api(txn)
            actual = "FRAUD" if txn["actual_fraud"] == 1 else "LEGIT"

            if "error" not in result:
                predicted = "FRAUD" if result.get("is_fraud") else "LEGIT"
                prob = result.get("fraud_probability", 0)
                risk = result.get("risk_level", "?")
                action = result.get("action", "?")
                match = "✓" if actual == predicted else "✗"

                if result.get("is_fraud"):
                    print(f"[{i+1:3d}] 🚨 FRAUD ALERT! "
                          f"${txn['TransactionAmt']:>8.2f} | "
                          f"Prob: {prob:.3f} | Risk: {risk} | "
                          f"Actual: {actual} {match}")
                else:
                    print(f"[{i+1:3d}] ✅ Approved    "
                          f"${txn['TransactionAmt']:>8.2f} | "
                          f"Prob: {prob:.3f} | Risk: {risk} | "
                          f"Actual: {actual} {match}")
            time.sleep(0.3)

        print("\n" + "=" * 65)
        print("All transactions processed!")

if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("   REAL-TIME FRAUD DETECTION — LIVE STREAMING DEMO")
    print("   By Druthi | XGBoost Model | IEEE-CIS Dataset")
    print("=" * 65)
    print(f"Kafka broker: {KAFKA_BROKER}")
    print(f"API endpoint: {API_URL}")
    print(f"Speed: 1 transaction per 0.5 seconds")
    producer_thread()
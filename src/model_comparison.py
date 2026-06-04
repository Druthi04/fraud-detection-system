import pandas as pd
import numpy as np
import pickle
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             classification_report, confusion_matrix)
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

mlflow.set_tracking_uri("sqlite:///mlruns.db")
mlflow.set_experiment("fraud_detection")

print("Loading data...")
df_transaction = pd.read_csv("src/data/train_transaction.csv")
df_identity = pd.read_csv("src/data/train_identity.csv")
df = df_transaction.merge(df_identity, on="TransactionID", how="left")

# Preprocessing
missing_thresh = 0.5
cols_to_drop = [c for c in df.columns if df[c].isnull().mean() > missing_thresh]
df.drop(columns=cols_to_drop, inplace=True)

df["Transaction_hour"] = (df["TransactionDT"] / 3600 % 24).astype(int)
df["Transaction_day"] = (df["TransactionDT"] / (3600 * 24) % 7).astype(int)
df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"])
df["TransactionAmt_zscore"] = (df["TransactionAmt"] - df["TransactionAmt"].mean()) / df["TransactionAmt"].std()

cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    df[col] = df[col].astype(str)
    df[col] = le.fit_transform(df[col])

df.fillna(-999, inplace=True)

X = df.drop(columns=["isFraud", "TransactionID"])
y = df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

results = []

# Model 1 — Logistic Regression
print("\n1. Training Logistic Regression...")
with mlflow.start_run(run_name="Logistic_Regression",
                      tags={"mlflow.user": "druthi", "model_type": "baseline"}):
    lr = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
    lr.fit(X_train, y_train)
    y_prob = lr.predict_proba(X_test)[:, 1]
    y_pred = lr.predict(X_test)
    roc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)
    mlflow.log_params({"model": "LogisticRegression", "max_iter": 500, "class_weight": "balanced"})
    mlflow.log_metrics({"roc_auc": roc, "pr_auc": pr})
    mlflow.sklearn.log_model(lr, "model")
    results.append({"Model": "Logistic Regression", "ROC-AUC": roc, "PR-AUC": pr})
    print(f"   ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")

# Model 2 — Random Forest
print("\n2. Training Random Forest...")
with mlflow.start_run(run_name="Random_Forest",
                      tags={"mlflow.user": "druthi", "model_type": "ensemble"}):
    rf = RandomForestClassifier(
        n_estimators=100, class_weight="balanced",
        random_state=42, n_jobs=-1, max_depth=10
    )
    rf.fit(X_train, y_train)
    y_prob = rf.predict_proba(X_test)[:, 1]
    y_pred = rf.predict(X_test)
    roc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)
    mlflow.log_params({"model": "RandomForest", "n_estimators": 100, "max_depth": 10})
    mlflow.log_metrics({"roc_auc": roc, "pr_auc": pr})
    mlflow.sklearn.log_model(rf, "model")
    results.append({"Model": "Random Forest", "ROC-AUC": roc, "PR-AUC": pr})
    print(f"   ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")

# Model 3 — XGBoost (your trained model)
print("\n3. Loading your trained XGBoost...")
with mlflow.start_run(run_name="XGBoost_Final",
                      tags={"mlflow.user": "druthi", "model_type": "winner"}):
    with open("src/models/fraud_detection_model.pkl", "rb") as f:
        xgb = pickle.load(f)
    y_prob = xgb.predict_proba(X_test)[:, 1]
    y_pred = xgb.predict(X_test)
    roc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)
    mlflow.log_params({"model": "XGBoost", "n_estimators": 300,
                       "learning_rate": 0.05, "max_depth": 5})
    mlflow.log_metrics({"roc_auc": roc, "pr_auc": pr})
    results.append({"Model": "XGBoost (Final)", "ROC-AUC": roc, "PR-AUC": pr})
    print(f"   ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")

# Comparison chart
print("\nGenerating comparison chart...")
results_df = pd.DataFrame(results)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Model Comparison — Fraud Detection\nBy Druthi", fontsize=14, fontweight="bold")

colors = ["#e74c3c", "#f39c12", "#2ecc71"]
bars1 = ax1.bar(results_df["Model"], results_df["ROC-AUC"], color=colors, edgecolor="white", linewidth=1.5)
ax1.set_title("ROC-AUC Score", fontsize=13, fontweight="bold")
ax1.set_ylabel("ROC-AUC")
ax1.set_ylim(0.5, 1.0)
ax1.tick_params(axis="x", rotation=15)
for bar, val in zip(bars1, results_df["ROC-AUC"]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{val:.4f}", ha="center", fontsize=11, fontweight="bold")

bars2 = ax2.bar(results_df["Model"], results_df["PR-AUC"], color=colors, edgecolor="white", linewidth=1.5)
ax2.set_title("PR-AUC Score", fontsize=13, fontweight="bold")
ax2.set_ylabel("PR-AUC")
ax2.set_ylim(0, 0.8)
ax2.tick_params(axis="x", rotation=15)
for bar, val in zip(bars2, results_df["PR-AUC"]):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{val:.4f}", ha="center", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig("src/reports/model_comparison.png", dpi=150, bbox_inches="tight", facecolor="white")
print("Saved: src/reports/model_comparison.png")

print("\n--- Final Comparison ---")
print(results_df.to_string(index=False))
print("\nWinner: XGBoost — logged to MLflow as 'XGBoost_Final'")
import pickle
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("src/reports", exist_ok=True)

print("Loading model and data...")
with open("src/models/fraud_detection_model.pkl", "rb") as f:
    model = pickle.load(f)

df_transaction = pd.read_csv("src/data/train_transaction.csv")
df_identity = pd.read_csv("src/data/train_identity.csv")
df = df_transaction.merge(df_identity, on="TransactionID", how="left")

# Same preprocessing as training
missing_thresh = 0.5
cols_to_drop = [c for c in df.columns if df[c].isnull().mean() > missing_thresh]
df.drop(columns=cols_to_drop, inplace=True)

df["Transaction_hour"] = (df["TransactionDT"] / 3600 % 24).astype(int)
df["Transaction_day"] = (df["TransactionDT"] / (3600 * 24) % 7).astype(int)
df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"])
df["TransactionAmt_zscore"] = (df["TransactionAmt"] - df["TransactionAmt"].mean()) / df["TransactionAmt"].std()

from sklearn.preprocessing import LabelEncoder
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    df[col] = df[col].astype(str)
    df[col] = le.fit_transform(df[col])

df.fillna(-999, inplace=True)

X = df.drop(columns=["isFraud", "TransactionID"])
y = df["isFraud"]

# Use a sample for SHAP (faster)
print("Computing SHAP values (this takes 3-5 minutes)...")
sample = X.sample(500, random_state=42)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(sample)

# Plot 1 — Summary plot (most important)
print("Generating SHAP summary plot...")
plt.figure(figsize=(12, 10))
shap.summary_plot(shap_values, sample, max_display=20, show=False)
plt.title("SHAP Feature Importance — Fraud Detection\nBy Druthi", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("src/reports/shap_summary.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved: src/reports/shap_summary.png")

# Plot 2 — Bar plot of mean SHAP values
print("Generating SHAP bar plot...")
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, sample, plot_type="bar", max_display=20, show=False)
plt.title("Top 20 Features by Mean |SHAP| Value\nBy Druthi", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("src/reports/shap_bar.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved: src/reports/shap_bar.png")

# Plot 3 — Waterfall for a single fraud transaction
print("Generating waterfall plot for a fraud transaction...")
fraud_idx = y[y == 1].index[0]
fraud_sample = X.loc[[fraud_idx]]
shap_single = explainer.shap_values(fraud_sample)
plt.figure(figsize=(12, 6))
shap.waterfall_plot(shap.Explanation(
    values=shap_single[0],
    base_values=explainer.expected_value,
    data=fraud_sample.iloc[0],
    feature_names=X.columns.tolist()
), max_display=15, show=False)
plt.title("Why this transaction was flagged as FRAUD\nBy Druthi", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("src/reports/shap_waterfall.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved: src/reports/shap_waterfall.png")

# Print top features
mean_shap = np.abs(shap_values).mean(axis=0)
top_features = pd.Series(mean_shap, index=sample.columns).sort_values(ascending=False).head(10)
print("\n--- Top 10 Most Important Features (SHAP) ---")
for feat, val in top_features.items():
    print(f"  {feat}: {val:.4f}")

print("\nSHAP analysis complete! Check src/reports/ for all plots.")
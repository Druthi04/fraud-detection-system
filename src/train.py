import pandas as pd
import numpy as np
import pickle
import yaml
import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from sklearn.preprocessing import LabelEncoder

# Load config
with open("src/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# MLflow setup
mlflow.set_tracking_uri("sqlite:///mlruns.db")
mlflow.set_experiment(config["mlflow"]["experiment_name"])

print("Loading data...")
train_transaction = pd.read_csv(config["data"]["train_path"])
train_identity = pd.read_csv(config["data"]["identity_path"])

print("Merging datasets...")
df = train_transaction.merge(train_identity, on="TransactionID", how="left")

print(f"Dataset shape: {df.shape}")
print(f"Fraud rate: {df['isFraud'].mean()*100:.2f}%")

# Drop high missing value columns
missing_thresh = 0.5
cols_to_drop = [c for c in df.columns if df[c].isnull().mean() > missing_thresh]
df.drop(columns=cols_to_drop, inplace=True)
print(f"Dropped {len(cols_to_drop)} high-missing columns")

# Feature engineering
print("Engineering features...")
df["Transaction_hour"] = (df["TransactionDT"] / 3600 % 24).astype(int)
df["Transaction_day"] = (df["TransactionDT"] / (3600 * 24) % 7).astype(int)
df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"])
df["TransactionAmt_zscore"] = (
    df["TransactionAmt"] - df["TransactionAmt"].mean()
) / df["TransactionAmt"].std()

# Encode categorical columns
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    df[col] = df[col].astype(str)
    df[col] = le.fit_transform(df[col])

# Fill remaining missing values
df.fillna(-999, inplace=True)

# Split features and target
X = df.drop(columns=["isFraud", "TransactionID"])
y = df["isFraud"]

print(f"Training on {X.shape[1]} features")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=config["model"]["test_size"],
    random_state=config["model"]["seed"],
    stratify=y
)

# Train model
params = config["model"]["params"]
print("Training XGBoost model...")

with mlflow.start_run(tags={"mlflow.user": "druthi"}):
    model = XGBClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        scale_pos_weight=params["scale_pos_weight"],
        tree_method=params["tree_method"],
        random_state=config["model"]["seed"],
        eval_metric="aucpr",
        early_stopping_rounds=20,
        verbosity=1
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50
    )

    # Evaluate
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    print("\n--- Results ---")
    print(f"ROC-AUC:  {roc_auc:.4f}")
    print(f"PR-AUC:   {pr_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Log to MLflow
    mlflow.log_params(params)
    mlflow.log_metric("roc_auc", roc_auc)
    mlflow.log_metric("pr_auc", pr_auc)
    mlflow.xgboost.log_model(model, "model")

    # Save model locally
    model_path = config["model"]["path"]
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {model_path}")

print("Training complete!")
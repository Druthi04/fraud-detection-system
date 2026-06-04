import streamlit as st
import pickle
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide"
)

@st.cache_resource
def load_model():
    with open("src/models/fraud_detection_model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)

model = load_model()
explainer = load_explainer(model)
feature_names = model.get_booster().feature_names

st.title("🔍 Real-Time Fraud Detection System")
st.markdown("**By Druthi** | XGBoost Model | ROC-AUC: 0.9243 | Trained on IEEE-CIS Dataset (590k transactions)")
st.markdown("---")

# Sidebar
st.sidebar.title("📊 Model Info")
st.sidebar.metric("ROC-AUC", "0.9243")
st.sidebar.metric("PR-AUC", "0.6106")
st.sidebar.metric("Accuracy", "96%")
st.sidebar.metric("Training samples", "590,540")
st.sidebar.metric("Features", "222")
st.sidebar.markdown("---")
st.sidebar.markdown("**Top Features (SHAP)**")
st.sidebar.markdown("1. C14 — Count feature\n2. C1 — Count feature\n3. card6 — Card type\n4. TransactionAmt\n5. C13 — Count feature")

# Main layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📝 Transaction Details")
    TransactionAmt = st.slider("Transaction Amount ($)", 0.0, 5000.0, 100.0, step=10.0)
    card1 = st.number_input("Card 1 (card identifier)", value=1000, step=100)
    card2 = st.number_input("Card 2", value=111.0, step=10.0)
    card3 = st.number_input("Card 3", value=150.0, step=10.0)
    card5 = st.number_input("Card 5", value=226.0, step=10.0)
    addr1 = st.number_input("Address 1", value=299.0, step=10.0)
    Transaction_hour = st.slider("Transaction Hour", 0, 23, 12)
    Transaction_day = st.slider("Transaction Day (0=Mon)", 0, 6, 3)

    predict_btn = st.button("🔎 Analyse Transaction", type="primary", use_container_width=True)

with col2:
    st.subheader("🎯 Fraud Prediction")

    if predict_btn:
        # Build feature vector
        row = pd.DataFrame([[0.0] * len(feature_names)], columns=feature_names)
        inputs = {
            "TransactionAmt": TransactionAmt,
            "card1": card1, "card2": card2,
            "card3": card3, "card5": card5,
            "addr1": addr1,
            "Transaction_hour": Transaction_hour,
            "Transaction_day": Transaction_day,
            "TransactionAmt_log": np.log1p(TransactionAmt),
            "TransactionAmt_zscore": (TransactionAmt - 134.0) / 213.0
        }
        for k, v in inputs.items():
            if k in row.columns:
                row[k] = v

        prob = model.predict_proba(row)[0][1]
        is_fraud = prob >= 0.5
        risk = "🔴 HIGH" if prob >= 0.7 else "🟡 MEDIUM" if prob >= 0.4 else "🟢 LOW"
        action = "🚫 BLOCK" if is_fraud else "✅ APPROVE"

        # Big metric display
        st.metric("Fraud Probability", f"{prob*100:.1f}%")

        if is_fraud:
            st.error(f"**{action}** — This transaction appears FRAUDULENT")
        else:
            st.success(f"**{action}** — This transaction appears LEGITIMATE")

        col_a, col_b = st.columns(2)
        col_a.metric("Risk Level", risk)
        col_b.metric("Decision", action)

        # Probability gauge
        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.barh(["Risk"], [prob], color="#e74c3c" if is_fraud else "#2ecc71", height=0.4)
        ax.barh(["Risk"], [1-prob], left=[prob], color="#ecf0f1", height=0.4)
        ax.set_xlim(0, 1)
        ax.axvline(x=0.5, color="orange", linestyle="--", linewidth=2, label="Threshold")
        ax.set_xlabel("Fraud Probability")
        ax.text(prob/2, 0, f"{prob*100:.1f}%", ha="center", va="center",
                color="white", fontweight="bold", fontsize=12)
        ax.legend(loc="upper right")
        ax.set_title("Fraud Probability Gauge")
        st.pyplot(fig)
        plt.close()

        # SHAP explanation
        st.subheader("🔬 Why this decision?")
        shap_vals = explainer.shap_values(row)
        top_idx = np.argsort(np.abs(shap_vals[0]))[-10:][::-1]
        top_features = [feature_names[i] for i in top_idx]
        top_values = [shap_vals[0][i] for i in top_idx]

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in top_values]
        ax2.barh(top_features[::-1], top_values[::-1], color=colors[::-1])
        ax2.axvline(x=0, color="black", linewidth=0.8)
        ax2.set_xlabel("SHAP Value (impact on fraud probability)")
        ax2.set_title("Top Features Driving This Prediction")
        st.pyplot(fig2)
        plt.close()

    else:
        st.info("👈 Fill in transaction details and click **Analyse Transaction**")
        st.image("src/reports/eda_report.png", caption="EDA Report — IEEE-CIS Fraud Dataset")

# Bottom section
st.markdown("---")
st.subheader("📈 Project Summary")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Dataset", "590K txns")
c2.metric("Fraud Rate", "3.50%")
c3.metric("ROC-AUC", "0.9243")
c4.metric("PR-AUC", "0.6106")
c5.metric("Models Compared", "3")

col_img1, col_img2 = st.columns(2)
with col_img1:
    st.image("src/reports/shap_bar.png", caption="SHAP Feature Importance")
with col_img2:
    st.image("src/reports/model_comparison.png", caption="Model Comparison")
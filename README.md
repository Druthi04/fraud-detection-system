# Real-Time Fraud Detection System
**By Druthi** | MS Data Science Final Year Project

A production-grade real-time fraud detection system using machine learning, 
stream processing, and modern MLOps tools.

---

## Results

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.9243** |
| PR-AUC | **0.6106** |
| Accuracy | **96%** |
| Training samples | 590,540 |
| Features | 222 |
| Fraud rate in data | 3.50% |

## Model Comparison

| Model | ROC-AUC | PR-AUC |
|-------|---------|--------|
| Logistic Regression | 0.7537 | 0.1212 |
| Random Forest | 0.8921 | 0.5292 |
| **XGBoost (selected)** | **0.9243** | **0.6106** |

---

## System Architecture
IEEE-CIS Dataset (590k transactions)
↓
Feature Engineering (222 features)
↓
XGBoost Classifier (trained locally)
↓
┌──────────────────────────────────┐
│   FastAPI Inference Server       │ → REST API (port 8000)
│   Kafka Streaming Pipeline       │ → Live transaction alerts
│   MLflow Experiment Tracking     │ → Model registry (port 5500)
│   Apache Airflow Orchestration   │ → Pipeline scheduling (port 8080)
│   MinIO Object Storage           │ → Artifact storage (port 9001)
│   PostgreSQL + Redis             │ → Data persistence & caching
└──────────────────────────────────┘
↓
Streamlit Dashboard (port 8501)
SHAP Explainability Reports
---

## Project Structure
FraudDetection-main/
├── src/
│   ├── data/                    # IEEE-CIS dataset (not tracked)
│   │   ├── train_transaction.csv
│   │   └── train_identity.csv
│   ├── models/
│   │   └── fraud_detection_model.pkl   # Trained XGBoost model
│   ├── reports/                 # Generated charts and reports
│   │   ├── eda_report.png       # 6-panel EDA analysis
│   │   ├── shap_summary.png     # SHAP feature importance
│   │   ├── shap_bar.png         # SHAP bar chart
│   │   ├── shap_waterfall.png   # Single prediction explanation
│   │   └── model_comparison.png # 3-model comparison chart
│   ├── train.py                 # Model training script
│   ├── eda.py                   # Exploratory data analysis
│   ├── shap_analysis.py         # SHAP explainability
│   ├── model_comparison.py      # Multi-model comparison
│   ├── kafka_producer.py        # Live streaming demo
│   ├── dashboard.py             # Streamlit interactive dashboard
│   ├── api.py                   # FastAPI inference server
│   ├── config.yaml              # Project configuration
│   └── docker-compose.yml       # All services
├── mlruns.db                    # MLflow experiment database
└── README.md
---

## Setup & Run

### 1. Install dependencies
```bash
python -m venv venv
venv\Scripts\activate
pip install -r src\inference\requirements.txt
pip install shap streamlit evidently kafka-python seaborn jupyter plotly
```

### 2. Download data
Download from [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection):
- `train_transaction.csv`
- `train_identity.csv`

Place both in `src/data/`

### 3. Train your own model
```bash
python src\train.py
```

### 4. Start Docker services
```bash
cd src
docker compose up -d
```

### 5. Start FastAPI server
```bash
uvicorn src.api:app --reload --port 8000
```

### 6. Launch Streamlit dashboard
```bash
streamlit run src\dashboard.py
```

### 7. Run live streaming demo
```bash
python src\kafka_producer.py
```

---

## Key Findings from EDA

- Fraud rate is only **3.50%** — severe class imbalance handled with `scale_pos_weight`
- **Peak fraud hour: 7am** — fraudsters are early risers
- **Avg fraud amount ($149)** > legitimate ($134) — fraudsters spend more
- **Top features (SHAP):** C14, C1, card6, TransactionAmt, C13

## Services & Ports

| Service | URL | Purpose |
|---------|-----|---------|
| Fraud Detection API | http://localhost:8000/docs | Live predictions |
| Streamlit Dashboard | http://localhost:8501 | Interactive demo |
| MLflow Tracking | http://localhost:5500 | Experiment tracking |
| Airflow | http://localhost:8080 | Pipeline orchestration |
| MinIO | http://localhost:9001 | Object storage |

## Technologies Used

- **ML:** XGBoost, scikit-learn, SHAP
- **API:** FastAPI, Uvicorn
- **Streaming:** Apache Kafka
- **Tracking:** MLflow
- **Orchestration:** Apache Airflow
- **Storage:** PostgreSQL, Redis, MinIO
- **Dashboard:** Streamlit
- **Infrastructure:** Docker, Docker Compose
- **Data:** IEEE-CIS Fraud Detection (Kaggle)

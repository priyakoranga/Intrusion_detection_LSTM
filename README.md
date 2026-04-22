# 🛡️ AI Intrusion Detection System (IDS)

Real-time network traffic classifier using Machine Learning + Deep Learning, with a Streamlit dashboard, auto-blocking, and threat intelligence.

---

## Features

- Classifies traffic as **Normal / Suspicious / Malicious**
- **4 AI models**: Random Forest, XGBoost, Isolation Forest, LSTM
- **Ensemble voting** for best accuracy
- **Auto-blocks** malicious IPs above confidence threshold
- **Live simulation** with real-time gauge and log
- **Batch analysis** — upload any CSV
- **Threat alerts log** with export
- **Feature importance** visualization
- Optional **AbuseIPDB + VirusTotal** API integration

---

## Project Structure

```
ids/
├── app.py                  ← Streamlit dashboard (run this)
├── train.py                ← Train all models
├── engine.py               ← Inference engine
├── requirements.txt
├── .env                    ← API keys
├── data/
│   ├── generator.py        ← Synthetic traffic generator
│   └── network_traffic.csv ← Auto-generated
├── models/
│   ├── models.py           ← RF, XGBoost, IF, LSTM, Ensemble
│   ├── rf_model.pkl        ← Saved after training
│   ├── xgb_model.pkl
│   ├── if_model.pkl
│   └── lstm_model.keras    ← If TensorFlow installed
├── utils/
│   ├── preprocessor.py     ← Feature scaling + PCA
│   └── threat_intel.py     ← IP reputation, blocking, alerts
└── notebooks/
    └── colab_training.ipynb
```

---

## Setup

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Train models (required first time)

```bash
python train.py
# With LSTM (needs TensorFlow):
python train.py --lstm --samples 10000
```

### 3. Run dashboard

```bash
streamlit run app.py
```

---

## Environment Variables (optional)

Create `.env` in project root:

```
ABUSEIPDB_API_KEY=your_key_here
VIRUSTOTAL_API_KEY=your_key_here
```

Get free keys at:
- AbuseIPDB: https://www.abuseipdb.com (1000 req/day free)
- VirusTotal: https://www.virustotal.com (4 req/min free)

---

## Dashboard Pages

| Page | What it does |
|---|---|
| Live Monitor | Simulates live traffic, classifies in real time |
| Batch Analysis | Upload CSV or generate synthetic batch |
| Threat Alerts | Log of all suspicious/malicious events |
| Blocked IPs | View and manage auto-blocked IPs |
| Analytics | Charts, top IPs, risk trends |
| Model Info | Feature importances, retrain button |

---

## AI Models

| Model | Type | Strength |
|---|---|---|
| Random Forest | Supervised | Fast, interpretable |
| XGBoost | Supervised | High accuracy |
| Isolation Forest | Unsupervised | No labels needed |
| LSTM | Deep Learning | Sequential patterns |
| Ensemble | Combined | Best overall accuracy |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit + Plotly |
| ML Models | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow / Keras (LSTM) |
| Data | Pandas, NumPy |
| Threat Intel | AbuseIPDB, VirusTotal, ip-api.com |
| Deployment | Streamlit Cloud / Google Colab |

---

## Google Colab

Open `notebooks/colab_training.ipynb` in Colab to train on free GPU, then download the model files and use them locally.

---

## Resume Summary

> Developed an AI-based Intrusion Detection System using Python and Streamlit that analyzes network traffic in real-time using an ensemble of Random Forest, XGBoost, Isolation Forest, and LSTM models. The system classifies traffic into normal, suspicious, and malicious categories, integrates threat intelligence APIs, provides automated alerting and IP blocking, with an interactive Streamlit dashboard.

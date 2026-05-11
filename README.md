# 💳 Financial Fraud Detection Project

A complete end-to-end fraud detection system using **Python + SQL (SQLite)** with machine learning, covering:

- 🏭 Synthetic transaction data generation (~50,000 rows)
- 🗄️ SQL fraud detection with **CTEs + CASE WHEN** (10 queries)
- 📊 11 visualizations & charts
- 🤖 3 ML models (Logistic Regression, Random Forest, Gradient Boosting)

---

## 📁 Project Structure

```
fraud_detection/
├── data/
│   └── transactions.csv          ← auto-generated
├── outputs/
│   ├── *.png                     ← 11 charts
│   └── sql_results/*.csv         ← SQL query outputs
├── models/
│   └── best_fraud_model.pkl      ← trained ML model
├── sql/
│   └── fraud_queries.sql         ← all SQL queries
├── generate_data.py              ← synthetic data generator
├── sql_runner.py                 ← runs all SQL queries via SQLite
├── fraud_visualizations.py       ← all charts
├── fraud_ml_model.py             ← ML training & evaluation
├── run_all.py                    ← master pipeline runner
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full pipeline
python run_all.py

# Skip ML training (faster)
python run_all.py --skip-ml
```

---

## 🗄️ SQL Features (fraud_queries.sql)

| Query | Technique | What it detects |
|-------|-----------|-----------------|
| Risk Score | `CASE WHEN` | Multi-flag weighted scoring |
| Suspicious Accounts | `CTE` | Accounts with multiple risk flags |
| Unusual Amounts | `CTE + STDDEV` | Statistical outliers (z-score) |
| Odd Hour Analysis | `CTE + CASE WHEN` | 12AM–4AM transactions |
| Country Risk | `CASE WHEN` | High-risk geographies |
| Merchant Category | `CASE WHEN` | Blacklisted merchant types |
| Round Numbers | `CASE WHEN + MOD` | Money laundering proxy |
| Monthly Trend | `CTE + SUBSTR` | Temporal fraud patterns |
| Fraud Alert Report | `Full pipeline` | Complete alert dashboard |

---

## 📊 Charts Generated

1. Fraud vs Normal distribution
2. Amount distribution (normal vs log scale)
3. Hourly fraud rate
4. Country risk heatmap
5. Merchant category fraud rates
6. Hour × Day of week fraud heatmap
7. Monthly fraud trend
8. Risk score distribution
9. Transaction type breakdown
10. Top fraud accounts
11. Fraud type breakdown

---

## 🤖 ML Models

| Model | Focus |
|-------|-------|
| Logistic Regression | Baseline, interpretable |
| Random Forest | Best accuracy + feature importance |
| Gradient Boosting | Best AUC-ROC |

Key metrics: **Recall** (catch fraud), **ROC-AUC**, **F1-Score**

---

## 🚨 Fraud Patterns Detected

- **Odd-hour transactions** — 12AM to 4AM activity
- **Large unusual amounts** — > ₹50,000 threshold
- **Risky countries** — Nigeria, Russia, Unknown origin
- **High-risk merchants** — Crypto Exchange, Casino, Wire Transfer
- **Round numbers** — ₹10K, ₹25K, ₹50K, ₹1L, ₹2L
- **Overdraft attempts** — balance_after < 0

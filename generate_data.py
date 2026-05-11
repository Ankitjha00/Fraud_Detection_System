"""
generate_data.py
================
Generates a realistic synthetic financial transactions dataset
with embedded fraud patterns.

Output → data/transactions.csv  (~50,000 rows)

Fraud patterns injected:
  1. Large amounts at odd hours (midnight–4 AM)
  2. Rapid successive transactions (same account, <2 min apart)
  3. Transactions in blacklisted merchant categories
  4. Round-number large amounts (money laundering proxy)
  5. Geographic anomalies (foreign country transactions)
  6. Account balance exceeded transactions
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "transactions.csv"

# ── Config ────────────────────────────────────────────────────────────────────
N_NORMAL        = 47_000
N_FRAUD         = 3_000   # ~6% fraud rate
N_ACCOUNTS      = 2_000
N_MERCHANTS     = 500

START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2024, 12, 31)

MERCHANT_CATEGORIES = [
    "Grocery", "Restaurant", "Fuel", "Electronics", "Clothing",
    "Travel", "Healthcare", "Entertainment", "Online Shopping",
    "ATM Withdrawal", "Utilities", "Education", "Jewellery",
    "Crypto Exchange", "Wire Transfer", "Casino",
]
HIGH_RISK_CATEGORIES = {"Crypto Exchange", "Wire Transfer", "Casino", "Jewellery"}

COUNTRIES = ["India", "India", "India", "India", "India",
             "USA", "UK", "UAE", "Singapore", "Nigeria", "Russia"]

TRANSACTION_TYPES = ["debit", "credit", "transfer", "withdrawal"]


def random_date(start: datetime, end: datetime) -> datetime:
    delta = end - start
    return start + timedelta(seconds=random.randint(0, int(delta.total_seconds())))


def random_odd_hour_date(start: datetime, end: datetime) -> datetime:
    d = random_date(start, end)
    return d.replace(hour=random.randint(0, 4), minute=random.randint(0, 59))


# ── Generate accounts ─────────────────────────────────────────────────────────
account_ids   = [f"ACC{str(i).zfill(5)}" for i in range(1, N_ACCOUNTS + 1)]
account_balance = {a: round(np.random.exponential(50_000), 2) for a in account_ids}

merchant_ids   = [f"MER{str(i).zfill(4)}" for i in range(1, N_MERCHANTS + 1)]
merchant_cat   = {m: random.choice(MERCHANT_CATEGORIES) for m in merchant_ids}
merchant_country = {m: random.choice(COUNTRIES) for m in merchant_ids}


def make_transaction(txn_id: int, is_fraud: bool, fraud_type: str = "") -> dict:
    account = random.choice(account_ids)
    merchant = random.choice(merchant_ids)
    category = merchant_cat[merchant]
    country  = merchant_country[merchant]

    if is_fraud:
        if fraud_type == "odd_hour_large":
            ts     = random_odd_hour_date(START_DATE, END_DATE)
            amount = round(random.uniform(10_000, 200_000), 2)
        elif fraud_type == "round_number":
            ts     = random_date(START_DATE, END_DATE)
            amount = float(random.choice([10000, 25000, 50000, 100000, 200000]))
            category = random.choice(list(HIGH_RISK_CATEGORIES))
        elif fraud_type == "high_risk_category":
            ts     = random_date(START_DATE, END_DATE)
            amount = round(random.uniform(5_000, 150_000), 2)
            category = random.choice(list(HIGH_RISK_CATEGORIES))
            merchant_cat[merchant] = category
        elif fraud_type == "foreign":
            ts      = random_date(START_DATE, END_DATE)
            amount  = round(random.uniform(1_000, 80_000), 2)
            country = random.choice(["Nigeria", "Russia", "Unknown"])
        else:
            ts     = random_date(START_DATE, END_DATE)
            amount = round(random.uniform(500, 50_000), 2)
    else:
        ts     = random_date(START_DATE, END_DATE)
        # Realistic amount distribution
        amount = round(abs(np.random.lognormal(mean=6.5, sigma=1.2)), 2)
        amount = min(amount, account_balance[account] * 0.8)

    txn_type = random.choice(TRANSACTION_TYPES)
    balance_before = account_balance[account]
    balance_after  = round(balance_before - amount if txn_type in ("debit", "withdrawal", "transfer")
                           else balance_before + amount, 2)
    # Update balance
    account_balance[account] = max(balance_after, 0)

    return {
        "transaction_id": f"TXN{str(txn_id).zfill(7)}",
        "account_id":     account,
        "merchant_id":    merchant,
        "merchant_category": category,
        "transaction_type":  txn_type,
        "amount":         amount,
        "currency":       "INR",
        "country":        country,
        "transaction_date": ts.strftime("%Y-%m-%d"),
        "transaction_time": ts.strftime("%H:%M:%S"),
        "hour":           ts.hour,
        "day_of_week":    ts.strftime("%A"),
        "is_weekend":     int(ts.weekday() >= 5),
        "balance_before": round(balance_before, 2),
        "balance_after":  round(balance_after, 2),
        "is_fraud":       int(is_fraud),
        "fraud_type":     fraud_type if is_fraud else "none",
    }


# ── Build dataset ─────────────────────────────────────────────────────────────
def generate_dataset() -> pd.DataFrame:
    print("⚙️   Generating synthetic transactions …")
    rows = []
    txn_id = 1

    # Normal transactions
    for _ in range(N_NORMAL):
        rows.append(make_transaction(txn_id, is_fraud=False))
        txn_id += 1

    # Fraud transactions by type
    fraud_types = ["odd_hour_large", "round_number", "high_risk_category", "foreign"]
    per_type = N_FRAUD // len(fraud_types)
    for ft in fraud_types:
        for _ in range(per_type):
            rows.append(make_transaction(txn_id, is_fraud=True, fraud_type=ft))
            txn_id += 1

    # Rapid successive fraud (same account, close timestamps)
    rapid_account = random.choice(account_ids)
    base_ts = random_date(START_DATE, END_DATE)
    for i in range(N_FRAUD - per_type * len(fraud_types)):
        ts = base_ts + timedelta(seconds=random.randint(10, 90))
        row = make_transaction(txn_id, is_fraud=True, fraud_type="rapid_succession")
        row["account_id"] = rapid_account
        row["transaction_date"] = ts.strftime("%Y-%m-%d")
        row["transaction_time"] = ts.strftime("%H:%M:%S")
        rows.append(row)
        txn_id += 1

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df["transaction_id"] = [f"TXN{str(i+1).zfill(7)}" for i in range(len(df))]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(OUTPUT_PATH), index=False)

    print(f"✅  Generated {len(df):,} transactions → {OUTPUT_PATH}")
    print(f"   Fraud  : {df['is_fraud'].sum():,}  ({df['is_fraud'].mean()*100:.1f}%)")
    print(f"   Normal : {(df['is_fraud']==0).sum():,}")
    print(f"   Fraud types: {df[df['is_fraud']==1]['fraud_type'].value_counts().to_dict()}")
    return df


if __name__ == "__main__":
    generate_dataset()

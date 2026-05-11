"""
sql_runner.py
=============
Loads transactions.csv into an in-memory SQLite database,
runs all fraud detection SQL queries, and saves results to
outputs/sql_results/.

Usage:
    python sql_runner.py
"""

import sqlite3
import pandas as pd
from pathlib import Path
import textwrap

BASE_DIR    = Path(__file__).resolve().parent
DATA_PATH   = BASE_DIR / "data" / "transactions.csv"
SQL_PATH    = BASE_DIR / "sql" / "fraud_queries.sql"
OUTPUT_DIR  = BASE_DIR / "outputs" / "sql_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_db() -> sqlite3.Connection:
    """Load CSV into SQLite in-memory DB."""
    df = pd.read_csv(str(DATA_PATH))
    conn = sqlite3.connect(":memory:")
    df.to_sql("transactions", conn, index=False, if_exists="replace")
    print(f"✅  Loaded {len(df):,} transactions into SQLite")
    return conn, df


def split_queries(sql_text: str) -> list[tuple[str, str]]:
    """Split SQL file into named queries."""
    queries = []
    current_name = "query"
    current_sql  = []

    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("-- QUERY") or stripped.startswith("-- Final"):
            if current_sql:
                queries.append((current_name, "\n".join(current_sql).strip()))
            current_name = stripped.lstrip("- ").strip()
            current_sql  = []
        elif stripped.startswith("-- ──") or stripped.startswith("-- =="):
            continue
        else:
            current_sql.append(line)

    if current_sql:
        queries.append((current_name, "\n".join(current_sql).strip()))

    # Filter out empty or comment-only blocks
    return [(n, s) for n, s in queries if any(
        kw in s.upper() for kw in ("SELECT", "WITH")
    )]


NAMED_QUERIES = {
    "01_overview": (
        "Dataset Overview",
        """
        SELECT
            COUNT(*)                                        AS total_transactions,
            SUM(is_fraud)                                   AS total_fraud,
            ROUND(SUM(is_fraud) * 100.0 / COUNT(*), 2)     AS fraud_rate_pct,
            ROUND(SUM(amount), 2)                           AS total_amount,
            ROUND(AVG(amount), 2)                           AS avg_amount,
            ROUND(MAX(amount), 2)                           AS max_amount
        FROM transactions
        """
    ),
    "02_risk_scores": (
        "Risk Scores per Transaction (Top 100)",
        """
        SELECT
            transaction_id, account_id, amount, hour, country,
            merchant_category, is_fraud,
            CASE WHEN hour BETWEEN 0 AND 4                      THEN 1 ELSE 0 END AS flag_odd_hour,
            CASE WHEN amount > 50000                            THEN 1 ELSE 0 END AS flag_large_amount,
            CASE WHEN country IN ('Nigeria','Russia','Unknown') THEN 1 ELSE 0 END AS flag_risky_country,
            CASE WHEN merchant_category IN
                ('Crypto Exchange','Wire Transfer','Casino','Jewellery')
                                                                THEN 1 ELSE 0 END AS flag_high_risk_cat,
            CASE WHEN amount IN (10000,25000,50000,100000,200000) THEN 1 ELSE 0 END AS flag_round_amount,
            (CASE WHEN hour BETWEEN 0 AND 4                     THEN 25 ELSE 0 END
           + CASE WHEN amount > 50000                           THEN 20 ELSE 0 END
           + CASE WHEN amount > 100000                         THEN 15 ELSE 0 END
           + CASE WHEN country IN ('Nigeria','Russia','Unknown') THEN 25 ELSE 0 END
           + CASE WHEN merchant_category IN
                ('Crypto Exchange','Wire Transfer','Casino','Jewellery') THEN 15 ELSE 0 END
           + CASE WHEN amount IN (10000,25000,50000,100000,200000) THEN 10 ELSE 0 END
           + CASE WHEN balance_after < 0                        THEN 20 ELSE 0 END) AS risk_score,
            CASE
                WHEN (CASE WHEN hour BETWEEN 0 AND 4 THEN 25 ELSE 0 END
                    + CASE WHEN amount > 50000 THEN 20 ELSE 0 END
                    + CASE WHEN amount > 100000 THEN 15 ELSE 0 END
                    + CASE WHEN country IN ('Nigeria','Russia','Unknown') THEN 25 ELSE 0 END
                    + CASE WHEN merchant_category IN ('Crypto Exchange','Wire Transfer','Casino','Jewellery') THEN 15 ELSE 0 END
                    + CASE WHEN amount IN (10000,25000,50000,100000,200000) THEN 10 ELSE 0 END
                    + CASE WHEN balance_after < 0 THEN 20 ELSE 0 END) >= 50 THEN 'HIGH RISK'
                WHEN (CASE WHEN hour BETWEEN 0 AND 4 THEN 25 ELSE 0 END
                    + CASE WHEN amount > 50000 THEN 20 ELSE 0 END
                    + CASE WHEN country IN ('Nigeria','Russia','Unknown') THEN 25 ELSE 0 END
                    + CASE WHEN merchant_category IN ('Crypto Exchange','Wire Transfer','Casino','Jewellery') THEN 15 ELSE 0 END
                    + CASE WHEN amount IN (10000,25000,50000,100000,200000) THEN 10 ELSE 0 END
                    + CASE WHEN balance_after < 0 THEN 20 ELSE 0 END) >= 25 THEN 'MEDIUM RISK'
                ELSE 'LOW RISK'
            END AS risk_label
        FROM transactions
        ORDER BY risk_score DESC
        LIMIT 100
        """
    ),
    "03_suspicious_accounts": (
        "Suspicious Accounts",
        """
        WITH account_stats AS (
            SELECT account_id,
                COUNT(*)                                    AS total_txns,
                SUM(is_fraud)                               AS fraud_txns,
                ROUND(SUM(amount), 2)                       AS total_spent,
                ROUND(AVG(amount), 2)                       AS avg_txn_amount,
                MAX(amount)                                 AS max_txn_amount,
                SUM(CASE WHEN hour BETWEEN 0 AND 4 THEN 1 ELSE 0 END) AS odd_hour_txns,
                SUM(CASE WHEN country IN ('Nigeria','Russia','Unknown') THEN 1 ELSE 0 END) AS foreign_txns,
                SUM(CASE WHEN merchant_category IN
                    ('Crypto Exchange','Wire Transfer','Casino','Jewellery') THEN 1 ELSE 0 END)
                                                            AS high_risk_txns
            FROM transactions GROUP BY account_id
        ),
        flagged AS (
            SELECT *,
                ROUND(fraud_txns * 100.0 / NULLIF(total_txns,0), 1) AS fraud_rate_pct,
                (CASE WHEN fraud_txns > 0         THEN 1 ELSE 0 END
               + CASE WHEN odd_hour_txns > 2      THEN 1 ELSE 0 END
               + CASE WHEN foreign_txns > 0       THEN 1 ELSE 0 END
               + CASE WHEN high_risk_txns > 2     THEN 1 ELSE 0 END
               + CASE WHEN avg_txn_amount > 30000 THEN 1 ELSE 0 END) AS suspicion_score
            FROM account_stats
        )
        SELECT * FROM flagged WHERE suspicion_score >= 2
        ORDER BY suspicion_score DESC, fraud_txns DESC
        """
    ),
    "04_odd_hour_analysis": (
        "Odd Hour Transactions",
        """
        WITH hourly AS (
            SELECT hour,
                COUNT(*)                                    AS total_txns,
                SUM(is_fraud)                               AS fraud_txns,
                ROUND(SUM(is_fraud)*100.0/COUNT(*), 2)     AS fraud_rate_pct,
                ROUND(AVG(amount), 2)                       AS avg_amount,
                CASE
                    WHEN hour BETWEEN 0 AND 4   THEN 'Odd Hours (12AM-4AM)'
                    WHEN hour BETWEEN 5 AND 8   THEN 'Early Morning'
                    WHEN hour BETWEEN 9 AND 17  THEN 'Business Hours'
                    WHEN hour BETWEEN 18 AND 21 THEN 'Evening'
                    ELSE 'Late Night'
                END AS hour_bucket
            FROM transactions GROUP BY hour
        )
        SELECT * FROM hourly ORDER BY hour
        """
    ),
    "05_country_risk": (
        "Country Risk Analysis",
        """
        SELECT country,
            COUNT(*)                                        AS total_txns,
            SUM(is_fraud)                                   AS fraud_txns,
            ROUND(SUM(is_fraud)*100.0/COUNT(*), 2)         AS fraud_rate_pct,
            ROUND(SUM(amount), 2)                           AS total_amount,
            CASE
                WHEN ROUND(SUM(is_fraud)*100.0/COUNT(*),2) >= 30 THEN 'VERY HIGH RISK'
                WHEN ROUND(SUM(is_fraud)*100.0/COUNT(*),2) >= 15 THEN 'HIGH RISK'
                WHEN ROUND(SUM(is_fraud)*100.0/COUNT(*),2) >= 5  THEN 'MEDIUM RISK'
                ELSE 'LOW RISK'
            END AS risk_level
        FROM transactions
        GROUP BY country
        ORDER BY fraud_rate_pct DESC
        """
    ),
    "06_merchant_category_fraud": (
        "Merchant Category Fraud Breakdown",
        """
        SELECT merchant_category,
            COUNT(*)                                        AS total_txns,
            SUM(is_fraud)                                   AS fraud_txns,
            ROUND(SUM(is_fraud)*100.0/COUNT(*), 2)         AS fraud_rate_pct,
            ROUND(AVG(CASE WHEN is_fraud=1 THEN amount END), 2) AS avg_fraud_amount,
            ROUND(SUM(CASE WHEN is_fraud=1 THEN amount ELSE 0 END), 2) AS total_fraud_amount,
            CASE
                WHEN ROUND(SUM(is_fraud)*100.0/COUNT(*),2) >= 25 THEN 'BLACKLISTED'
                WHEN ROUND(SUM(is_fraud)*100.0/COUNT(*),2) >= 10 THEN 'WATCHLIST'
                WHEN ROUND(SUM(is_fraud)*100.0/COUNT(*),2) >= 5  THEN 'MONITOR'
                ELSE 'NORMAL'
            END AS category_status
        FROM transactions
        GROUP BY merchant_category
        ORDER BY fraud_rate_pct DESC
        """
    ),
    "07_round_number_detection": (
        "Round Number Transaction Detection",
        """
        SELECT
            CASE WHEN CAST(amount AS INTEGER) % 1000 = 0 AND amount >= 1000 THEN 'Exact 1000s'
                 WHEN CAST(amount AS INTEGER) % 500  = 0 AND amount >= 500  THEN 'Exact 500s'
                 WHEN CAST(amount AS INTEGER) % 100  = 0 AND amount >= 100  THEN 'Exact 100s'
                 ELSE 'Non-round'
            END AS amount_pattern,
            COUNT(*)                                        AS total_txns,
            SUM(is_fraud)                                   AS fraud_txns,
            ROUND(SUM(is_fraud)*100.0/COUNT(*), 2)         AS fraud_rate_pct,
            ROUND(AVG(amount), 2)                           AS avg_amount
        FROM transactions
        GROUP BY amount_pattern
        ORDER BY fraud_rate_pct DESC
        """
    ),
    "08_monthly_trend": (
        "Monthly Fraud Trend",
        """
        SELECT
            SUBSTR(transaction_date,1,7)                    AS month,
            COUNT(*)                                        AS total_txns,
            SUM(is_fraud)                                   AS fraud_txns,
            ROUND(SUM(is_fraud)*100.0/COUNT(*), 2)         AS fraud_rate_pct,
            ROUND(SUM(CASE WHEN is_fraud=1 THEN amount ELSE 0 END), 2) AS fraud_amount
        FROM transactions
        GROUP BY SUBSTR(transaction_date,1,7)
        ORDER BY month
        """
    ),
    "09_fraud_alert_report": (
        "Fraud Alert Report (High + Medium Risk)",
        """
        SELECT
            transaction_id, account_id, amount, merchant_category, country,
            transaction_date, transaction_time, hour, day_of_week,
            (CASE WHEN hour BETWEEN 0 AND 4                     THEN 25 ELSE 0 END
           + CASE WHEN amount > 50000                           THEN 20 ELSE 0 END
           + CASE WHEN amount > 100000                         THEN 15 ELSE 0 END
           + CASE WHEN country IN ('Nigeria','Russia','Unknown') THEN 25 ELSE 0 END
           + CASE WHEN merchant_category IN
                ('Crypto Exchange','Wire Transfer','Casino','Jewellery') THEN 15 ELSE 0 END
           + CASE WHEN amount IN (10000,25000,50000,100000,200000) THEN 10 ELSE 0 END
           + CASE WHEN balance_after < 0                        THEN 20 ELSE 0 END) AS risk_score,
            CASE WHEN hour BETWEEN 0 AND 4                      THEN 1 ELSE 0 END AS flag_odd_hour,
            CASE WHEN amount > 50000                            THEN 1 ELSE 0 END AS flag_large_amount,
            CASE WHEN country IN ('Nigeria','Russia','Unknown') THEN 1 ELSE 0 END AS flag_risky_country,
            is_fraud
        FROM transactions
        WHERE (CASE WHEN hour BETWEEN 0 AND 4 THEN 25 ELSE 0 END
             + CASE WHEN amount > 50000 THEN 20 ELSE 0 END
             + CASE WHEN amount > 100000 THEN 15 ELSE 0 END
             + CASE WHEN country IN ('Nigeria','Russia','Unknown') THEN 25 ELSE 0 END
             + CASE WHEN merchant_category IN ('Crypto Exchange','Wire Transfer','Casino','Jewellery') THEN 15 ELSE 0 END
             + CASE WHEN amount IN (10000,25000,50000,100000,200000) THEN 10 ELSE 0 END
             + CASE WHEN balance_after < 0 THEN 20 ELSE 0 END) >= 25
        ORDER BY risk_score DESC
        LIMIT 500
        """
    ),
}


def run_all_queries(conn: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    results = {}
    print("\n🔍  Running SQL queries …\n")
    for key, (title, sql) in NAMED_QUERIES.items():
        try:
            df = pd.read_sql_query(textwrap.dedent(sql), conn)
            out_path = OUTPUT_DIR / f"{key}.csv"
            df.to_csv(str(out_path), index=False)
            results[key] = df
            print(f"  ✅  {title:45s} → {len(df):>6,} rows  → {out_path.name}")
        except Exception as e:
            print(f"  ❌  {title}: {e}")
    return results


def run_sql(df: pd.DataFrame | None = None) -> dict:
    conn, df = load_db()
    results = run_all_queries(conn)
    conn.close()
    print(f"\n✅  All SQL results saved to {OUTPUT_DIR}\n")
    return results


if __name__ == "__main__":
    run_sql()

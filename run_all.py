"""
run_all.py
==========
Master pipeline for Financial Fraud Detection project.

Steps:
  1. Generate synthetic transactions data
  2. Run SQL fraud queries (via SQLite)
  3. Generate visualizations & charts
  4. Train ML models
  5. Print final summary

Usage:
    python run_all.py              # full pipeline
    python run_all.py --skip-ml   # skip ML training
"""

import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def banner(title: str, emoji: str = "🔍"):
    print("\n" + "=" * 62)
    print(f"  {emoji}  {title}")
    print("=" * 62)


def main():
    skip_ml = "--skip-ml" in sys.argv
    start   = time.time()

    banner("Financial Fraud Detection — Full Pipeline", "💳")

    # ── Step 1: Generate Data ─────────────────────────────────────────────────
    banner("Step 1/4 — Generating Synthetic Transaction Data", "⚙️")
    from generate_data import generate_dataset
    df = generate_dataset()

    # ── Step 2: SQL Analysis ──────────────────────────────────────────────────
    banner("Step 2/4 — Running SQL Fraud Queries", "🗄️")
    from sql_runner import run_sql
    sql_results = run_sql(df)

    # ── Step 3: Visualizations ────────────────────────────────────────────────
    banner("Step 3/4 — Generating Charts & Visualizations", "📊")
    from fraud_visualizations import run_visualizations
    run_visualizations()

    # ── Step 4: ML Models ─────────────────────────────────────────────────────
    if not skip_ml:
        banner("Step 4/4 — Training ML Models (may take ~1 min…)", "🤖")
        from fraud_ml_model import run_ml
        run_ml()
    else:
        print("\n  ⏭️   ML step skipped (--skip-ml flag).")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    banner(f"✅  Pipeline Complete  ({elapsed:.1f}s)", "🎉")

    fraud_count = df["is_fraud"].sum()
    total       = len(df)
    print(f"""
  📁  Project Summary
  ───────────────────────────────────────────
  Dataset        : {total:,} transactions
  Fraud cases    : {fraud_count:,} ({fraud_count/total*100:.1f}%)
  
  📂  Outputs
  ───────────────────────────────────────────
  Charts (11)    → outputs/*.png
  SQL Results    → outputs/sql_results/*.csv
  SQL Queries    → sql/fraud_queries.sql
  ML Model       → models/best_fraud_model.pkl

  🔑  Key Fraud Patterns Detected
  ───────────────────────────────────────────
  • Odd-hour transactions  (12AM – 4AM)
  • Large unusual amounts  (> ₹50,000)
  • High-risk countries    (Nigeria, Russia)
  • Risky merchant types   (Crypto, Casino, Wire)
  • Round-number amounts   (money laundering)
  • Overdraft attempts     (balance_after < 0)
    """)


if __name__ == "__main__":
    main()

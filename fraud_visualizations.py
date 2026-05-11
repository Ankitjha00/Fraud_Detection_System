"""
fraud_visualizations.py
========================
All charts & visualizations for the fraud detection project.

Charts saved to outputs/:
  01_fraud_vs_normal.png          – pie chart
  02_amount_distribution.png      – KDE / histogram
  03_hourly_fraud_rate.png        – line + bar
  04_country_risk.png             – horizontal bar
  05_merchant_category_fraud.png  – bar chart
  06_fraud_heatmap.png            – hour × day_of_week heatmap
  07_monthly_trend.png            – line chart
  08_risk_score_distribution.png  – histogram
  09_transaction_type_fraud.png   – grouped bar
  10_top_fraud_accounts.png       – bar chart

Usage:
    python fraud_visualizations.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR   = Path(__file__).resolve().parent
DATA_PATH  = BASE_DIR / "data" / "transactions.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
FRAUD_COLOR  = "#e74c3c"
NORMAL_COLOR = "#3498db"
ACCENT       = "#8e44ad"  # purple theme


def _save(fig, name: str):
    path = OUTPUT_DIR / name
    fig.savefig(str(path), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  💾  {name}")


def load_df() -> pd.DataFrame:
    df = pd.read_csv(str(DATA_PATH))
    # Compute risk score
    df["risk_score"] = (
        df["hour"].between(0, 4).astype(int) * 25 +
        (df["amount"] > 50000).astype(int) * 20 +
        (df["amount"] > 100000).astype(int) * 15 +
        df["country"].isin(["Nigeria", "Russia", "Unknown"]).astype(int) * 25 +
        df["merchant_category"].isin(
            ["Crypto Exchange", "Wire Transfer", "Casino", "Jewellery"]
        ).astype(int) * 15 +
        df["amount"].isin([10000, 25000, 50000, 100000, 200000]).astype(int) * 10 +
        (df["balance_after"] < 0).astype(int) * 20
    )
    df["risk_label"] = pd.cut(
        df["risk_score"],
        bins=[-1, 24, 49, 200],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )
    return df


# ── 1. Fraud vs Normal pie ─────────────────────────────────────────────────────
def plot_fraud_pie(df: pd.DataFrame):
    counts = df["is_fraud"].value_counts().rename({0: "Normal", 1: "Fraud"})
    fig, ax = plt.subplots(figsize=(7, 7))
    wedge_props = {"edgecolor": "white", "linewidth": 3}
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%",
           colors=[NORMAL_COLOR, FRAUD_COLOR],
           startangle=140, wedgeprops=wedge_props,
           textprops={"fontsize": 13})
    ax.set_title("Fraud vs Normal Transactions", fontsize=15, fontweight="bold", pad=20)
    fig.text(0.5, 0.02, f"Total: {len(df):,} transactions", ha="center", fontsize=10, color="gray")
    _save(fig, "01_fraud_vs_normal.png")


# ── 2. Amount distribution ─────────────────────────────────────────────────────
def plot_amount_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, log in zip(axes, [False, True]):
        data_normal = df[df["is_fraud"] == 0]["amount"].clip(upper=200_000)
        data_fraud  = df[df["is_fraud"] == 1]["amount"].clip(upper=200_000)
        if log:
            data_normal = np.log1p(data_normal)
            data_fraud  = np.log1p(data_fraud)
        ax.hist(data_normal, bins=60, color=NORMAL_COLOR, alpha=0.6, label="Normal", density=True)
        ax.hist(data_fraud,  bins=60, color=FRAUD_COLOR,  alpha=0.7, label="Fraud",  density=True)
        ax.set_title(f"Transaction Amount Distribution {'(Log Scale)' if log else ''}", fontweight="bold")
        ax.set_xlabel("log(Amount + 1)" if log else "Amount (INR)")
        ax.set_ylabel("Density")
        ax.legend()
    plt.tight_layout()
    _save(fig, "02_amount_distribution.png")


# ── 3. Hourly fraud rate ───────────────────────────────────────────────────────
def plot_hourly(df: pd.DataFrame):
    hourly = df.groupby("hour").agg(
        total=("is_fraud", "count"),
        fraud=("is_fraud", "sum")
    ).reset_index()
    hourly["fraud_rate"] = hourly["fraud"] / hourly["total"] * 100

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()

    ax1.bar(hourly["hour"], hourly["total"], color="#bdc3c7", alpha=0.6, label="Total Txns")
    ax2.plot(hourly["hour"], hourly["fraud_rate"], color=FRAUD_COLOR,
             marker="o", linewidth=2.5, label="Fraud Rate %")
    ax2.axvspan(-0.5, 4.5, color=FRAUD_COLOR, alpha=0.08, label="Odd Hours Zone")

    ax1.set_xlabel("Hour of Day")
    ax1.set_ylabel("Total Transactions", color="#7f8c8d")
    ax2.set_ylabel("Fraud Rate (%)", color=FRAUD_COLOR)
    ax1.set_xticks(range(24))
    ax1.set_title("Hourly Transaction Volume vs Fraud Rate", fontsize=14, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    _save(fig, "03_hourly_fraud_rate.png")


# ── 4. Country risk ────────────────────────────────────────────────────────────
def plot_country_risk(df: pd.DataFrame):
    country_stats = df.groupby("country").agg(
        total=("is_fraud", "count"),
        fraud=("is_fraud", "sum")
    ).reset_index()
    country_stats["fraud_rate"] = (country_stats["fraud"] / country_stats["total"] * 100).round(1)
    country_stats = country_stats.sort_values("fraud_rate", ascending=True)

    colors = [FRAUD_COLOR if r >= 15 else "#e67e22" if r >= 5 else NORMAL_COLOR
              for r in country_stats["fraud_rate"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(country_stats["country"], country_stats["fraud_rate"], color=colors)
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_title("Fraud Rate by Country", fontsize=14, fontweight="bold")
    ax.set_xlabel("Fraud Rate (%)")
    ax.axvline(15, color=FRAUD_COLOR, linestyle="--", alpha=0.5, label="High Risk Threshold (15%)")
    ax.legend()
    _save(fig, "04_country_risk.png")


# ── 5. Merchant category fraud ─────────────────────────────────────────────────
def plot_merchant_fraud(df: pd.DataFrame):
    cat_stats = df.groupby("merchant_category").agg(
        fraud_rate=("is_fraud", "mean"),
        count=("is_fraud", "count")
    ).reset_index()
    cat_stats["fraud_rate"] *= 100
    cat_stats = cat_stats.sort_values("fraud_rate", ascending=False)

    colors = [FRAUD_COLOR if r >= 25 else "#e67e22" if r >= 10 else "#f39c12" if r >= 5 else NORMAL_COLOR
              for r in cat_stats["fraud_rate"]]

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(cat_stats["merchant_category"], cat_stats["fraud_rate"], color=colors)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax.set_title("Fraud Rate by Merchant Category", fontsize=14, fontweight="bold")
    ax.set_ylabel("Fraud Rate (%)")
    plt.xticks(rotation=35, ha="right")
    ax.axhline(25, color=FRAUD_COLOR, linestyle="--", alpha=0.6, label="Blacklist threshold")
    ax.legend()
    plt.tight_layout()
    _save(fig, "05_merchant_category_fraud.png")


# ── 6. Heatmap: hour × day of week ────────────────────────────────────────────
def plot_fraud_heatmap(df: pd.DataFrame):
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = (
        df[df["is_fraud"] == 1]
        .groupby(["day_of_week", "hour"])
        .size()
        .unstack(fill_value=0)
        .reindex(day_order)
    )
    fig, ax = plt.subplots(figsize=(16, 6))
    sns.heatmap(pivot, cmap="Reds", annot=False, linewidths=0.3,
                ax=ax, cbar_kws={"label": "Fraud Count"})
    ax.set_title("Fraud Heatmap: Hour of Day × Day of Week", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Day of Week")
    plt.tight_layout()
    _save(fig, "06_fraud_heatmap.png")


# ── 7. Monthly fraud trend ─────────────────────────────────────────────────────
def plot_monthly_trend(df: pd.DataFrame):
    df["month"] = df["transaction_date"].astype(str).str[:7]
    monthly = df.groupby("month").agg(
        total=("is_fraud", "count"),
        fraud=("is_fraud", "sum"),
        fraud_amount=("amount", lambda x: x[df.loc[x.index, "is_fraud"] == 1].sum())
    ).reset_index()
    monthly["fraud_rate"] = (monthly["fraud"] / monthly["total"] * 100).round(2)

    fig, ax1 = plt.subplots(figsize=(16, 5))
    ax2 = ax1.twinx()
    ax1.bar(monthly["month"], monthly["fraud"], color=FRAUD_COLOR, alpha=0.7, label="Fraud Count")
    ax2.plot(monthly["month"], monthly["fraud_rate"], color=ACCENT,
             marker="o", linewidth=2.5, label="Fraud Rate %")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Fraud Count", color=FRAUD_COLOR)
    ax2.set_ylabel("Fraud Rate (%)", color=ACCENT)
    ax1.set_title("Monthly Fraud Trend", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    lines1, l1 = ax1.get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, l1 + l2, loc="upper left")
    plt.tight_layout()
    _save(fig, "07_monthly_trend.png")


# ── 8. Risk score distribution ─────────────────────────────────────────────────
def plot_risk_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(df["risk_score"], bins=20, color=ACCENT, edgecolor="white")
    axes[0].set_title("Risk Score Distribution (All Transactions)", fontweight="bold")
    axes[0].set_xlabel("Risk Score")
    axes[0].set_ylabel("Count")

    # Risk label breakdown
    label_counts = df["risk_label"].value_counts()
    colors_map = {"Low Risk": NORMAL_COLOR, "Medium Risk": "#e67e22", "High Risk": FRAUD_COLOR}
    colors = [colors_map.get(str(l), "gray") for l in label_counts.index]
    axes[1].bar(label_counts.index.astype(str), label_counts.values, color=colors, edgecolor="white")
    for i, v in enumerate(label_counts.values):
        axes[1].text(i, v + 50, f"{v:,}", ha="center", fontsize=10)
    axes[1].set_title("Transactions by Risk Level", fontweight="bold")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    _save(fig, "08_risk_score_distribution.png")


# ── 9. Transaction type fraud rate ────────────────────────────────────────────
def plot_txn_type_fraud(df: pd.DataFrame):
    type_stats = df.groupby("transaction_type").agg(
        total=("is_fraud", "count"),
        fraud=("is_fraud", "sum")
    ).reset_index()
    type_stats["normal"] = type_stats["total"] - type_stats["fraud"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(type_stats))
    w = 0.35
    ax.bar([i - w/2 for i in x], type_stats["normal"], w, label="Normal", color=NORMAL_COLOR)
    ax.bar([i + w/2 for i in x], type_stats["fraud"],  w, label="Fraud",  color=FRAUD_COLOR)
    ax.set_xticks(list(x))
    ax.set_xticklabels(type_stats["transaction_type"])
    ax.set_title("Normal vs Fraud by Transaction Type", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    ax.legend()
    _save(fig, "09_transaction_type_fraud.png")


# ── 10. Top fraud accounts ─────────────────────────────────────────────────────
def plot_top_fraud_accounts(df: pd.DataFrame):
    top = (
        df[df["is_fraud"] == 1]
        .groupby("account_id")
        .agg(fraud_count=("is_fraud", "sum"), fraud_amount=("amount", "sum"))
        .nlargest(15, "fraud_count")
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    axes[0].barh(top["account_id"], top["fraud_count"], color=FRAUD_COLOR)
    axes[0].set_title("Top 15 Accounts by Fraud Count", fontweight="bold")
    axes[0].set_xlabel("Number of Fraudulent Transactions")
    axes[0].invert_yaxis()

    axes[1].barh(top["account_id"], top["fraud_amount"] / 1e5, color=ACCENT)
    axes[1].set_title("Top 15 Accounts by Fraud Amount", fontweight="bold")
    axes[1].set_xlabel("Fraud Amount (Lakhs INR)")
    axes[1].invert_yaxis()

    plt.tight_layout()
    _save(fig, "10_top_fraud_accounts.png")


# ── 11. Fraud type breakdown ───────────────────────────────────────────────────
def plot_fraud_types(df: pd.DataFrame):
    types = df[df["is_fraud"] == 1]["fraud_type"].value_counts()
    colors = sns.color_palette("Set2", len(types))
    fig, ax = plt.subplots(figsize=(8, 6))
    wedge_props = {"edgecolor": "white", "linewidth": 2}
    ax.pie(types, labels=types.index, autopct="%1.1f%%",
           colors=colors, startangle=140, wedgeprops=wedge_props)
    ax.set_title("Fraud Transactions by Fraud Type", fontsize=13, fontweight="bold")
    _save(fig, "11_fraud_type_breakdown.png")


# ── Main ──────────────────────────────────────────────────────────────────────
def run_visualizations() -> pd.DataFrame:
    print("\n📊  Generating Visualizations …")
    df = load_df()
    plot_fraud_pie(df)
    plot_amount_distribution(df)
    plot_hourly(df)
    plot_country_risk(df)
    plot_merchant_fraud(df)
    plot_fraud_heatmap(df)
    plot_monthly_trend(df)
    plot_risk_distribution(df)
    plot_txn_type_fraud(df)
    plot_top_fraud_accounts(df)
    plot_fraud_types(df)
    print(f"\n✅  All 11 charts saved to {OUTPUT_DIR}/\n")
    return df


if __name__ == "__main__":
    run_visualizations()

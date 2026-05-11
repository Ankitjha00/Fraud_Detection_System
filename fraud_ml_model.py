"""
fraud_ml_model.py
=================
Machine Learning models for fraud detection.

Models trained:
  1. Logistic Regression (baseline)
  2. Random Forest
  3. XGBoost / Gradient Boosting
  4. Threshold tuning for precision-recall trade-off

Key metrics focused on:
  - Recall (catch as many frauds as possible)
  - Precision (avoid too many false alarms)
  - ROC-AUC
  - F1-Score

Outputs:
  - outputs/ml_confusion_matrix.png
  - outputs/ml_roc_curves.png
  - outputs/ml_feature_importance.png
  - outputs/ml_precision_recall.png
  - models/best_fraud_model.pkl

Usage:
    python fraud_ml_model.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
    f1_score, precision_score, recall_score
)
from sklearn.pipeline import Pipeline
from sklearn.utils import resample

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).resolve().parent
DATA_PATH  = BASE_DIR / "data" / "transactions.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR  = BASE_DIR / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")
FRAUD_COLOR  = "#e74c3c"
NORMAL_COLOR = "#3498db"


def _save(fig, name):
    path = OUTPUT_DIR / name
    fig.savefig(str(path), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  💾  {name}")


# ── Feature engineering ────────────────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    le_cat   = LabelEncoder()
    le_type  = LabelEncoder()
    le_day   = LabelEncoder()
    le_country = LabelEncoder()

    X = pd.DataFrame({
        "amount":               df["amount"],
        "amount_log":           np.log1p(df["amount"]),
        "hour":                 df["hour"],
        "is_weekend":           df["is_weekend"],
        "is_odd_hour":          df["hour"].between(0, 4).astype(int),
        "is_high_risk_country": df["country"].isin(["Nigeria", "Russia", "Unknown"]).astype(int),
        "is_high_risk_merchant":df["merchant_category"].isin(
                                    ["Crypto Exchange", "Wire Transfer", "Casino", "Jewellery"]
                                ).astype(int),
        "is_round_amount":      df["amount"].isin([10000, 25000, 50000, 100000, 200000]).astype(int),
        "balance_before":       df["balance_before"],
        "balance_after":        df["balance_after"],
        "balance_utilization":  (df["amount"] / (df["balance_before"] + 1)).clip(upper=10),
        "merchant_category_enc":le_cat.fit_transform(df["merchant_category"]),
        "transaction_type_enc": le_type.fit_transform(df["transaction_type"]),
        "day_of_week_enc":      le_day.fit_transform(df["day_of_week"]),
        "country_enc":          le_country.fit_transform(df["country"]),
        "risk_score": (
            df["hour"].between(0, 4).astype(int) * 25 +
            (df["amount"] > 50000).astype(int) * 20 +
            (df["amount"] > 100000).astype(int) * 15 +
            df["country"].isin(["Nigeria", "Russia", "Unknown"]).astype(int) * 25 +
            df["merchant_category"].isin(
                ["Crypto Exchange", "Wire Transfer", "Casino", "Jewellery"]
            ).astype(int) * 15 +
            df["amount"].isin([10000, 25000, 50000, 100000, 200000]).astype(int) * 10
        ),
    })
    y = df["is_fraud"]
    return X, y


# ── Handle class imbalance via oversampling ────────────────────────────────────
def balance_classes(X_train: pd.DataFrame, y_train: pd.Series):
    X_combined = pd.concat([X_train, y_train], axis=1)
    majority = X_combined[y_train == 0]
    minority = X_combined[y_train == 1]
    minority_upsampled = resample(minority, replace=True,
                                  n_samples=len(majority) // 2, random_state=42)
    balanced = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=42)
    return balanced.drop("is_fraud", axis=1), balanced["is_fraud"]


# ── Train models ───────────────────────────────────────────────────────────────
def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=5,
            subsample=0.8, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds      = model.predict(X_test)
        proba      = model.predict_proba(X_test)[:, 1]
        auc        = roc_auc_score(y_test, proba)
        f1         = f1_score(y_test, preds)
        recall_val = recall_score(y_test, preds)
        prec       = precision_score(y_test, preds)
        results[name] = {
            "model": model, "preds": preds, "proba": proba,
            "auc": auc, "f1": f1, "recall": recall_val, "precision": prec
        }
        print(f"\n  📌  {name}")
        print(f"     ROC-AUC   : {auc:.4f}")
        print(f"     F1 Score  : {f1:.4f}")
        print(f"     Recall    : {recall_val:.4f}")
        print(f"     Precision : {prec:.4f}")
        print(classification_report(y_test, preds,
              target_names=["Normal", "Fraud"], digits=4))

    return results


# ── Plots ──────────────────────────────────────────────────────────────────────
def plot_confusion_matrices(results, y_test):
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["preds"])
        ConfusionMatrixDisplay(cm, display_labels=["Normal", "Fraud"]).plot(
            ax=ax, colorbar=False, cmap="Blues"
        )
        ax.set_title(f"{name}\nAUC={res['auc']:.3f}  F1={res['f1']:.3f}", fontweight="bold")
    plt.suptitle("Confusion Matrices — Fraud Detection Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, "ml_confusion_matrix.png")


def plot_roc_curves(results, y_test):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [FRAUD_COLOR, "#3498db", "#2ecc71"]
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})", color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax.set_title("ROC Curves — Fraud Detection", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    _save(fig, "ml_roc_curves.png")


def plot_precision_recall(results, y_test):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [FRAUD_COLOR, "#3498db", "#2ecc71"]
    for (name, res), color in zip(results.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, res["proba"])
        ap = average_precision_score(y_test, res["proba"])
        ax.plot(rec, prec, label=f"{name} (AP={ap:.3f})", color=color, linewidth=2)
    ax.set_title("Precision-Recall Curves", fontsize=14, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    _save(fig, "ml_precision_recall.png")


def plot_feature_importance(results, feature_names):
    rf = results.get("Random Forest")
    if rf is None:
        return
    importance = rf["model"].feature_importances_
    feat_df = pd.DataFrame({"feature": feature_names, "importance": importance})
    feat_df = feat_df.sort_values("importance", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(feat_df["feature"], feat_df["importance"], color="#8e44ad")
    ax.set_title("Top Feature Importances (Random Forest)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    _save(fig, "ml_feature_importance.png")


def plot_model_comparison(results):
    metrics = ["auc", "f1", "recall", "precision"]
    names   = list(results.keys())
    data    = {m: [results[n][m] for n in names] for m in metrics}

    x   = np.arange(len(names))
    w   = 0.2
    colors = ["#8e44ad", FRAUD_COLOR, NORMAL_COLOR, "#2ecc71"]
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * w, data[metric], w, label=metric.upper(), color=color, alpha=0.85)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(x + w * 1.5)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    _save(fig, "ml_model_comparison.png")


# ── Main ──────────────────────────────────────────────────────────────────────
def run_ml():
    print("\n🤖  Running ML Fraud Detection Models …")
    df = pd.read_csv(str(DATA_PATH))
    X, y = build_features(df)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")
    print(f"  Fraud in train: {y_train.sum():,} ({y_train.mean()*100:.1f}%)")

    # Balance
    X_train_bal, y_train_bal = balance_classes(X_train, y_train)

    results = train_and_evaluate(X_train_bal, X_test, y_train_bal, y_test, feature_names)
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    plot_precision_recall(results, y_test)
    plot_feature_importance(results, feature_names)
    plot_model_comparison(results)

    # Save best model
    best_name = max(results, key=lambda n: results[n]["auc"])
    model_path = MODEL_DIR / "best_fraud_model.pkl"
    joblib.dump({"model": results[best_name]["model"],
                 "features": feature_names, "name": best_name}, str(model_path))
    print(f"\n  🏆  Best model: {best_name} (AUC={results[best_name]['auc']:.4f})")
    print(f"  💾  Saved → {model_path}")
    print("\n✅  ML training complete!\n")
    return results


if __name__ == "__main__":
    run_ml()

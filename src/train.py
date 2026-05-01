"""
src/train.py
============
Model training, evaluation, and persistence.

Models trained (with SMOTE oversampling):
  1. Logistic Regression   – interpretable baseline
  2. Random Forest         – ensemble, feature importance
  3. XGBoost               – best performer, gradient boosting

Each model is evaluated with:
  Accuracy, Precision, Recall, F1, ROC-AUC

The best model (by ROC-AUC) is saved as  models/best_model.pkl
All results are written to               outputs/model_results.csv
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)
from imblearn.over_sampling import SMOTE

SEED = 42
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("images", exist_ok=True)


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=SEED, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=SEED, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _apply_smote(X_train, y_train):
    sm = SMOTE(random_state=SEED)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"   SMOTE: {y_train.sum()} → {y_res.sum()} churn samples (balanced)")
    return X_res, y_res


def _evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

PALETTE = {"bg": "#0f1117", "accent": "#7c3aed", "green": "#10b981", "red": "#ef4444"}


def _plot_confusion(cm, name, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        ax=ax,
        linewidths=0.5,
        linecolor="#333",
        annot_kws={"size": 14, "color": "white"},
        cbar=False,
    )
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("Actual", color="white")
    ax.set_title(f"Confusion Matrix – {name}", color="white", pad=12)
    ax.tick_params(colors="white")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()


def _plot_roc(roc_data: dict, path: str):
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    colors = ["#7c3aed", "#10b981", "#f59e0b"]
    for (name, (fpr, tpr, auc_val)), color in zip(roc_data.items(), colors):
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "w--", lw=1, alpha=0.4)
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate", color="white")
    ax.set_title("ROC Curves – All Models", color="white", pad=12)
    ax.legend(facecolor="#1a1d2e", labelcolor="white", framealpha=0.8)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"   ROC plot saved → {path}")


def _plot_feature_importance(model, feature_names: list, path: str):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        return

    indices = np.argsort(importances)[-20:]  # top 20
    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    bars = ax.barh(
        [feature_names[i] for i in indices],
        importances[indices],
        color=PALETTE["accent"],
        alpha=0.85,
        edgecolor="none",
    )
    ax.set_xlabel("Importance", color="white")
    ax.set_title("Feature Importances (Top 20)", color="white", pad=12)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"   Feature importance plot saved → {path}")


def _plot_metrics_comparison(results_df: pd.DataFrame, path: str):
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    x = np.arange(len(results_df))
    width = 0.15
    colors = ["#7c3aed", "#10b981", "#f59e0b", "#ef4444", "#06b6d4"]

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, results_df[metric], width, label=metric.upper(), color=color, alpha=0.85)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df["model"], color="white")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", color="white")
    ax.set_title("Model Comparison – All Metrics", color="white", pad=12)
    ax.legend(facecolor="#1a1d2e", labelcolor="white", framealpha=0.8, ncol=5)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"   Metrics comparison plot saved → {path}")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_all(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    use_smote: bool = True,
) -> dict:
    if use_smote:
        print("\n🔄 Applying SMOTE …")
        X_tr, y_tr = _apply_smote(X_train, y_train)
    else:
        X_tr, y_tr = X_train.copy(), y_train.copy()

    feature_names = list(X_train.columns)
    results = []
    roc_data = {}
    trained_models = {}

    for name, model in MODELS.items():
        print(f"\n🤖 Training {name} …")
        model.fit(X_tr, y_tr)
        ev = _evaluate(model, X_test, y_test)

        print(
            f"   Accuracy={ev['accuracy']:.4f}  Precision={ev['precision']:.4f}"
            f"  Recall={ev['recall']:.4f}  F1={ev['f1']:.4f}  AUC={ev['roc_auc']:.4f}"
        )
        print(f"\n{classification_report(y_test, ev['y_pred'], target_names=['No Churn', 'Churn'])}")

        # Confusion matrix
        cm = confusion_matrix(y_test, ev["y_pred"])
        safe_name = name.replace(" ", "_")
        _plot_confusion(cm, name, f"images/cm_{safe_name}.png")

        # ROC data
        fpr, tpr, _ = roc_curve(y_test, ev["y_prob"])
        roc_data[name] = (fpr, tpr, ev["roc_auc"])

        # Save model
        joblib.dump(model, f"models/{safe_name}.pkl")

        results.append({"model": name, **{k: v for k, v in ev.items() if k not in ("y_pred", "y_prob")}})
        trained_models[name] = model

    # Combined ROC plot
    _plot_roc(roc_data, "images/roc_curves.png")

    # Metrics comparison
    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/model_results.csv", index=False)
    _plot_metrics_comparison(results_df, "images/metrics_comparison.png")

    # Best model by AUC
    best_row = results_df.loc[results_df["roc_auc"].idxmax()]
    best_name = best_row["model"]
    best_model = trained_models[best_name]
    joblib.dump(best_model, "models/best_model.pkl")

    # Feature importance for best model
    _plot_feature_importance(best_model, feature_names, "images/feature_importance.png")

    # Save metadata
    meta = {
        "best_model": best_name,
        "roc_auc": float(best_row["roc_auc"]),
        "f1": float(best_row["f1"]),
        "feature_names": feature_names,
    }
    with open("models/model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n🏆 Best model: {best_name}  (AUC={best_row['roc_auc']:.4f})")
    print("✅ All models saved to models/  |  Plots saved to images/")
    return trained_models


if __name__ == "__main__":
    from preprocess import build_splits
    X_train, X_test, y_train, y_test = build_splits()
    train_all(X_train, X_test, y_train, y_test)

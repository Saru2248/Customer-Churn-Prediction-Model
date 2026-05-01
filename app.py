"""
app.py
======
Flask web dashboard for the Customer Churn Prediction Model.

Routes:
  GET  /              → Dashboard with summary stats & charts
  POST /predict       → Single customer prediction (JSON API)
  GET  /batch         → Batch prediction on full dataset

Run:
  python app.py
  Then open  http://localhost:5000
"""

import os
import sys
import json
import base64
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

app = Flask(__name__)

# ── Load artefacts ──────────────────────────────────────────────────────────

def load_model_meta():
    try:
        with open("models/model_meta.json") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def load_results():
    try:
        return pd.read_csv("outputs/model_results.csv").to_dict(orient="records")
    except FileNotFoundError:
        return []


def load_dataset_stats():
    try:
        df = pd.read_csv("data/customers.csv")
        return {
            "total": len(df),
            "churned": int(df["churn"].sum()),
            "retained": int((df["churn"] == 0).sum()),
            "churn_rate": round(df["churn"].mean() * 100, 1),
            "avg_tenure": round(df["tenure"].mean(), 1),
            "avg_monthly": round(df["monthly_charges"].mean(), 2),
        }
    except FileNotFoundError:
        return {}


def img_b64(path: str) -> str:
    """Read an image file and return base64 string for embedding in HTML."""
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# HTML Template now loaded from templates/index.html


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    stats = load_dataset_stats()
    meta  = load_model_meta()
    results = load_results()

    # Load available plot images
    image_map = {
        "images/01_churn_distribution.png": "Churn Distribution",
        "images/02_numeric_distributions.png": "Feature Distributions by Churn",
        "images/03_tenure_vs_charges.png": "Tenure vs Monthly Charges",
        "images/04_correlation_heatmap.png": "Correlation Heatmap",
        "images/05_categorical_churn_rates.png": "Churn Rates by Category",
        "images/06_tenure_violin.png": "Tenure Violin Plot",
        "images/roc_curves.png": "ROC Curves – All Models",
        "images/feature_importance.png": "Feature Importances",
        "images/metrics_comparison.png": "Metrics Comparison",
    }
    plots = []
    for path, title in image_map.items():
        b64 = img_b64(path)
        if b64:
            plots.append({"b64": b64, "title": title})

    return render_template(
        "index.html",
        stats=stats,
        meta=meta,
        results=results,
        plots=plots,
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        from predict import predict_single
        customer = request.get_json()
        result = predict_single(customer)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/batch")
def batch():
    try:
        from predict import predict_batch
        df = predict_batch("data/customers.csv", "outputs/predictions.csv")
        return jsonify({
            "total": len(df),
            "churners": int(df["churn_predicted"].sum()),
            "churn_rate": round(df["churn_predicted"].mean() * 100, 1),
            "message": "Batch prediction complete. Saved to outputs/predictions.csv"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🚀 Starting Customer Churn Dashboard on http://localhost:5000")
    app.run(debug=True, port=5000)

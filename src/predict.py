"""
src/predict.py
==============
Inference module: accepts a new customer record (dict or DataFrame),
applies the same preprocessing pipeline, and returns:
  - churn label (0 / 1)
  - churn probability (0–100 %)
  - risk tier (Low / Medium / High)
  - top contributing features (for explainability)
"""

import json
import joblib
import numpy as np
import pandas as pd
import os
import sys

# When called from project root, resolve src imports
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import clean, engineer_features, encode_and_scale

MODEL_PATH = "models/best_model.pkl"
META_PATH = "models/model_meta.json"
SCALER_PATH = "models/scaler.pkl"


def _load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return model, meta


def _risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "🔴 HIGH RISK"
    elif prob >= 0.40:
        return "🟡 MEDIUM RISK"
    return "🟢 LOW RISK"


def predict_single(customer: dict) -> dict:
    """
    Predict churn for a single customer record.

    Parameters
    ----------
    customer : dict with the same keys as the raw dataset

    Returns
    -------
    dict with keys: churn, probability, risk_tier, top_features
    """
    model, meta = _load_artifacts()

    df = pd.DataFrame([customer])

    # Ensure customer_id exists for clean()
    if "customer_id" not in df.columns:
        df["customer_id"] = "TEMP_001"
    if "churn" not in df.columns:
        df["churn"] = 0  # placeholder so encode_and_scale can pop it

    df = clean(df)
    df = engineer_features(df)
    X, _ = encode_and_scale(df, fit=False, scaler_path=SCALER_PATH)

    # Align columns with training features
    train_features = meta["feature_names"]
    for col in train_features:
        if col not in X.columns:
            X[col] = 0
    X = X[train_features]

    prob = model.predict_proba(X)[0, 1]
    label = int(prob >= 0.5)

    # Feature importances (if available)
    top_features = []
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        idx = np.argsort(importances)[::-1][:5]
        top_features = [(train_features[i], round(float(importances[i]), 4)) for i in idx]

    return {
        "churn": label,
        "probability": round(float(prob) * 100, 2),
        "risk_tier": _risk_tier(prob),
        "top_features": top_features,
    }


def predict_batch(csv_path: str, output_path: str = "outputs/predictions.csv") -> pd.DataFrame:
    """
    Predict churn for all customers in a CSV file.

    Parameters
    ----------
    csv_path    : path to raw customer CSV (same schema as training data)
    output_path : where to write predictions

    Returns
    -------
    DataFrame with predictions appended
    """
    model, meta = _load_artifacts()

    df = pd.read_csv(csv_path)
    original_ids = df["customer_id"].copy() if "customer_id" in df.columns else pd.Series(range(len(df)))

    if "churn" not in df.columns:
        df["churn"] = 0  # placeholder

    df = clean(df)
    df = engineer_features(df)
    X, _ = encode_and_scale(df, fit=False, scaler_path=SCALER_PATH)

    train_features = meta["feature_names"]
    for col in train_features:
        if col not in X.columns:
            X[col] = 0
    X = X[train_features]

    probs = model.predict_proba(X)[:, 1]
    labels = (probs >= 0.5).astype(int)

    out = pd.DataFrame({
        "customer_id": original_ids.values,
        "churn_predicted": labels,
        "churn_probability_%": (probs * 100).round(2),
        "risk_tier": [_risk_tier(p) for p in probs],
    })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"✅ Batch predictions saved → {output_path}  |  Churners: {labels.sum()} / {len(labels)}")
    return out


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_customer = {
        "age": 34,
        "gender": "Female",
        "senior_citizen": 0,
        "tenure": 3,
        "contract": "Month-to-month",
        "payment_method": "Electronic check",
        "paperless_billing": "Yes",
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "Yes",
        "monthly_charges": 95.75,
        "total_charges": 287.25,
    }

    result = predict_single(sample_customer)
    print("\n" + "=" * 50)
    print("🔮 CHURN PREDICTION RESULT")
    print("=" * 50)
    print(f"  Churn Label   : {'YES – Will Churn' if result['churn'] else 'NO – Will Stay'}")
    print(f"  Probability   : {result['probability']}%")
    print(f"  Risk Tier     : {result['risk_tier']}")
    print(f"\n  Top 5 Drivers :")
    for feat, imp in result["top_features"]:
        print(f"    • {feat:35s} {imp:.4f}")
    print("=" * 50)

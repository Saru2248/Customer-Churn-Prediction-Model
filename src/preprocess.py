"""
src/preprocess.py
=================
Data loading, cleaning, encoding, and feature engineering pipeline.

Steps:
  1. Load CSV
  2. Drop duplicates / handle missing values
  3. Feature engineering (tenure groups, charge ratios, etc.)
  4. Encode categorical variables (Label + One-Hot)
  5. Scale numeric features (StandardScaler)
  6. Return train/test splits
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

SEED = 42

# Columns that need binary label-encoding (Yes/No → 1/0)
BINARY_COLS = [
    "gender",
    "paperless_billing",
    "phone_service",
]

# Columns for one-hot encoding
OHE_COLS = [
    "contract",
    "payment_method",
    "internet_service",
    "multiple_lines",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]

NUMERIC_COLS = ["age", "tenure", "monthly_charges", "total_charges"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_raw(path: str = "data/customers.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"📂 Loaded  {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop duplicates, coerce types, fill rare NaN."""
    df = df.copy()
    before = len(df)
    df.drop_duplicates(subset="customer_id", inplace=True)
    after = len(df)
    if before != after:
        print(f"⚠️  Dropped {before - after} duplicate customer_id rows")

    # Coerce numeric columns
    for col in ["total_charges", "monthly_charges"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill NaN in numeric with median
    for col in NUMERIC_COLS:
        if df[col].isna().any():
            df[col].fillna(df[col].median(), inplace=True)
            print(f"   Filled NaN in '{col}' with median")

    print(f"✅ Clean    {df.shape[0]:,} rows remain")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that boost model signal."""
    df = df.copy()

    # Tenure buckets
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 6, 12, 24, 48, 72],
        labels=["0-6m", "6-12m", "1-2yr", "2-4yr", "4+yr"],
    )

    # Charge ratio (monthly vs total — captures billing irregularities)
    df["charge_ratio"] = (df["monthly_charges"] / (df["total_charges"] + 1)).round(4)

    # Number of streaming services subscribed
    df["num_streaming"] = (
        (df["streaming_tv"] == "Yes").astype(int)
        + (df["streaming_movies"] == "Yes").astype(int)
    )

    # Number of security/support add-ons
    df["num_addons"] = (
        (df["online_security"] == "Yes").astype(int)
        + (df["online_backup"] == "Yes").astype(int)
        + (df["device_protection"] == "Yes").astype(int)
        + (df["tech_support"] == "Yes").astype(int)
    )

    # Average monthly spend per tenure month
    df["avg_monthly_spend"] = (df["total_charges"] / (df["tenure"] + 1)).round(2)

    print("✅ Features  charge_ratio, tenure_group, num_streaming, num_addons, avg_monthly_spend added")
    return df


def encode_and_scale(
    df: pd.DataFrame,
    fit: bool = True,
    scaler_path: str = "models/scaler.pkl",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Encode categoricals, scale numerics.

    Parameters
    ----------
    df        : cleaned + feature-engineered DataFrame
    fit       : if True, fit+save the scaler (training); else load+transform (inference)
    scaler_path: where to persist the StandardScaler

    Returns
    -------
    X : feature DataFrame
    y : target Series (or None during inference)
    """
    df = df.copy()

    # --- Target ---
    y = df.pop("churn") if "churn" in df.columns else None

    # --- Drop non-feature columns ---
    df.drop(columns=["customer_id"], inplace=True, errors="ignore")

    # --- Binary encoding ---
    le = LabelEncoder()
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    # --- tenure_group (ordinal) ---
    if "tenure_group" in df.columns:
        tg_map = {"0-6m": 0, "6-12m": 1, "1-2yr": 2, "2-4yr": 3, "4+yr": 4}
        df["tenure_group"] = df["tenure_group"].map(tg_map).fillna(0).astype(int)

    # --- One-hot encode ---
    existing_ohe = [c for c in OHE_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=existing_ohe, drop_first=False)

    # --- Scale numeric ---
    existing_num = [c for c in NUMERIC_COLS + ["charge_ratio", "avg_monthly_spend"] if c in df.columns]

    if fit:
        scaler = StandardScaler()
        df[existing_num] = scaler.fit_transform(df[existing_num])
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
        print(f"✅ Scaler saved → {scaler_path}")
    else:
        scaler = joblib.load(scaler_path)
        df[existing_num] = scaler.transform(df[existing_num])

    # Ensure all bool columns → int
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    print(f"✅ Encode/Scale  X shape: {df.shape}")
    return df, y


def build_splits(
    path: str = "data/customers.csv",
    test_size: float = 0.20,
    save_path: str = "data/",
) -> tuple:
    """End-to-end: load → clean → engineer → encode → split → save."""
    df = load_raw(path)
    df = clean(df)
    df = engineer_features(df)
    X, y = encode_and_scale(df, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )

    # Persist splits for reproducibility
    X_train.to_csv(f"{save_path}X_train.csv", index=False)
    X_test.to_csv(f"{save_path}X_test.csv", index=False)
    y_train.to_csv(f"{save_path}y_train.csv", index=False)
    y_test.to_csv(f"{save_path}y_test.csv", index=False)

    print(
        f"✅ Splits saved | Train: {X_train.shape[0]:,}  Test: {X_test.shape[0]:,}"
        f"  |  Churn% Train: {y_train.mean()*100:.1f}%  Test: {y_test.mean()*100:.1f}%"
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    build_splits()

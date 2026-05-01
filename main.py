"""
main.py
=======
Master orchestrator - runs the complete pipeline:

  Step 1: Generate synthetic dataset
  Step 2: Run EDA
  Step 3: Preprocess & split data
  Step 4: Train & evaluate all models
  Step 5: Run demo prediction

Usage:
  python main.py              # full pipeline
  python main.py --predict    # prediction demo only (models must exist)
"""

import sys
import os
import argparse

# Make src/ importable from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def banner():
    print("""
+============================================================+
|       CUSTOMER CHURN PREDICTION MODEL  v1.0               |
|       Industry-Grade ML Pipeline | Python + XGBoost       |
+============================================================+
    """)


def run_full_pipeline():
    banner()

    # ── Step 1: Data Generation ────────────────────────────────────────────
    print("-" * 60)
    print("STEP 1 | Generating Synthetic Dataset (5000 customers)")
    print("-" * 60)
    from data_generator import generate_dataset
    df = generate_dataset(n=5000, save_path="data/customers.csv")

    # ── Step 2: EDA ────────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print("STEP 2 | Exploratory Data Analysis")
    print("-" * 60)
    from eda import run_eda
    run_eda(df)

    # ── Step 3: Preprocessing ──────────────────────────────────────────────
    print("\n" + "-" * 60)
    print("STEP 3 | Preprocessing: Clean -> Engineer -> Encode -> Split")
    print("-" * 60)
    from preprocess import build_splits
    X_train, X_test, y_train, y_test = build_splits(
        path="data/customers.csv",
        test_size=0.20,
        save_path="data/",
    )

    # ── Step 4: Training ───────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print("STEP 4 | Training Models (Logistic Regression, RF, XGBoost)")
    print("-" * 60)
    from train import train_all
    train_all(X_train, X_test, y_train, y_test, use_smote=True)

    # ── Step 5: Demo Prediction ────────────────────────────────────────────
    print("\n" + "-" * 60)
    print("STEP 5 | Demo Prediction")
    print("-" * 60)
    run_demo_prediction()

    print("\n" + "-" * 60)
    print("[DONE] PIPELINE COMPLETE!")
    print("   data/        -> datasets & splits")
    print("   images/      -> EDA & model plots")
    print("   models/      -> trained models & scaler")
    print("   outputs/     -> model metrics & predictions")
    print("-" * 60)


def run_demo_prediction():
    from predict import predict_single

    customers = [
        {
            "label": "High-Risk Customer (short tenure, M2M, Fiber)",
            "data": {
                "age": 29, "gender": "Female", "senior_citizen": 0,
                "tenure": 2, "contract": "Month-to-month",
                "payment_method": "Electronic check", "paperless_billing": "Yes",
                "phone_service": "Yes", "multiple_lines": "No",
                "internet_service": "Fiber optic", "online_security": "No",
                "online_backup": "No", "device_protection": "No", "tech_support": "No",
                "streaming_tv": "Yes", "streaming_movies": "Yes",
                "monthly_charges": 99.50, "total_charges": 199.00,
            },
        },
        {
            "label": "Low-Risk Customer (long tenure, 2-year, DSL)",
            "data": {
                "age": 52, "gender": "Male", "senior_citizen": 0,
                "tenure": 60, "contract": "Two year",
                "payment_method": "Bank transfer", "paperless_billing": "No",
                "phone_service": "Yes", "multiple_lines": "Yes",
                "internet_service": "DSL", "online_security": "Yes",
                "online_backup": "Yes", "device_protection": "Yes", "tech_support": "Yes",
                "streaming_tv": "No", "streaming_movies": "No",
                "monthly_charges": 55.80, "total_charges": 3348.00,
            },
        },
    ]

    for c in customers:
        print(f"\n[Customer] {c['label']}")
        result = predict_single(c["data"])
        print(f"   Churn?      -> {'YES' if result['churn'] else 'NO'}")
        print(f"   Probability -> {result['probability']}%")
        print(f"   Risk Tier   -> {result['risk_tier']}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Churn Prediction Pipeline")
    parser.add_argument("--predict", action="store_true", help="Run prediction demo only")
    args = parser.parse_args()

    if args.predict:
        banner()
        run_demo_prediction()
    else:
        run_full_pipeline()

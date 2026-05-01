"""
src/data_generator.py
=====================
Synthetic Customer Churn Dataset Generator.

Simulates realistic telecom customer behaviour:
  - Demographics      (age, gender, senior citizen flag)
  - Account info      (tenure, contract type, payment method)
  - Service usage     (internet, streaming, tech support …)
  - Billing           (monthly charges, total charges)
  - Churn label       (derived from rule-based probability model)

Run standalone:
    python src/data_generator.py
"""

import numpy as np
import pandas as pd
import os

SEED = 42
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Helper samplers
# ---------------------------------------------------------------------------

def _sample_tenure(n: int) -> np.ndarray:
    """Tenure in months: bimodal – many new & many long-term customers."""
    new_customers = np.random.exponential(scale=6, size=n // 2).clip(1, 12)
    old_customers = np.random.normal(loc=48, scale=18, size=n - n // 2).clip(1, 72)
    tenures = np.concatenate([new_customers, old_customers])
    np.random.shuffle(tenures)
    return tenures.astype(int).clip(1, 72)


def _churn_probability(row: pd.Series) -> float:
    """
    Rule-based churn probability used to label synthetic data.
    Mirrors real-world drivers:
      • Short tenure          → higher risk
      • Month-to-month        → higher risk
      • High monthly charges  → higher risk
      • No tech support       → higher risk
      • Senior citizen        → slightly higher risk
    """
    p = 0.05  # base probability (realistic base rate)

    # Tenure effect
    if row["tenure"] < 6:
        p += 0.25
    elif row["tenure"] < 12:
        p += 0.12
    elif row["tenure"] < 24:
        p += 0.05

    # Contract type
    if row["contract"] == "Month-to-month":
        p += 0.18
    elif row["contract"] == "One year":
        p += 0.03

    # Monthly charges
    if row["monthly_charges"] > 80:
        p += 0.08
    elif row["monthly_charges"] > 60:
        p += 0.04

    # No tech support
    if row["tech_support"] == "No":
        p += 0.05

    # Senior citizen
    if row["senior_citizen"] == 1:
        p += 0.03

    # No online security
    if row["online_security"] == "No":
        p += 0.04

    # Payment method (electronic check → higher churn)
    if row["payment_method"] == "Electronic check":
        p += 0.06

    return min(p, 0.90)


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate_dataset(n: int = 5000, save_path: str = "data/customers.csv") -> pd.DataFrame:
    """Generate a synthetic customer churn dataset of *n* rows."""

    # --- Demographics ---
    age = np.random.randint(18, 75, n)
    gender = np.random.choice(["Male", "Female"], n)
    senior_citizen = (age >= 65).astype(int)

    # --- Account ---
    tenure = _sample_tenure(n)
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        n,
        p=[0.55, 0.25, 0.20],
    )
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n,
        p=[0.34, 0.23, 0.22, 0.21],
    )
    paperless_billing = np.random.choice(["Yes", "No"], n, p=[0.60, 0.40])

    # --- Services ---
    phone_service = np.random.choice(["Yes", "No"], n, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "Yes",
        np.random.choice(["Yes", "No"], n, p=[0.42, 0.58]),
        "No phone service",
    )
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"],
        n,
        p=[0.35, 0.45, 0.20],
    )

    def _internet_addon(has_internet, yes_p=0.50):
        return np.where(
            has_internet,
            np.random.choice(["Yes", "No"], n, p=[yes_p, 1 - yes_p]),
            "No internet service",
        )

    has_internet = internet_service != "No"
    online_security = _internet_addon(has_internet, 0.29)
    online_backup = _internet_addon(has_internet, 0.35)
    device_protection = _internet_addon(has_internet, 0.34)
    tech_support = _internet_addon(has_internet, 0.29)
    streaming_tv = _internet_addon(has_internet, 0.39)
    streaming_movies = _internet_addon(has_internet, 0.39)

    # --- Billing ---
    base_charge = np.where(internet_service == "Fiber optic", 70, 40)
    base_charge = np.where(internet_service == "No", 20, base_charge)
    addon_charge = (
        (multiple_lines == "Yes").astype(int) * 10
        + (online_security == "Yes").astype(int) * 5
        + (online_backup == "Yes").astype(int) * 5
        + (device_protection == "Yes").astype(int) * 5
        + (tech_support == "Yes").astype(int) * 5
        + (streaming_tv == "Yes").astype(int) * 7
        + (streaming_movies == "Yes").astype(int) * 7
    )
    monthly_charges = (base_charge + addon_charge + np.random.normal(0, 3, n)).round(2)
    total_charges = (monthly_charges * tenure + np.random.normal(0, 20, n)).clip(0).round(2)

    # --- Assemble DataFrame ---
    df = pd.DataFrame(
        {
            "customer_id": [f"C{str(i).zfill(5)}" for i in range(1, n + 1)],
            "age": age,
            "gender": gender,
            "senior_citizen": senior_citizen,
            "tenure": tenure,
            "contract": contract,
            "payment_method": payment_method,
            "paperless_billing": paperless_billing,
            "phone_service": phone_service,
            "multiple_lines": multiple_lines,
            "internet_service": internet_service,
            "online_security": online_security,
            "online_backup": online_backup,
            "device_protection": device_protection,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
        }
    )

    # --- Generate churn labels ---
    probs = df.apply(_churn_probability, axis=1)
    df["churn"] = (np.random.rand(n) < probs).astype(int)

    # --- Save ---
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    churn_rate = df["churn"].mean() * 100
    print(f"✅ Dataset saved → {save_path}  |  Rows: {n}  |  Churn rate: {churn_rate:.1f}%")
    return df


if __name__ == "__main__":
    generate_dataset()

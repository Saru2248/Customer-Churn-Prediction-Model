"""
src/eda.py
==========
Exploratory Data Analysis – generates publication-quality plots
saved to images/ folder.

Plots:
  01. Churn Distribution (pie + bar)
  02. Numeric feature distributions by churn
  03. Tenure vs Monthly Charges scatter coloured by churn
  04. Correlation heatmap
  05. Contract type vs churn rate
  06. Internet service vs churn rate
  07. Payment method vs churn rate
  08. Tenure distribution by churn
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

os.makedirs("images", exist_ok=True)

DARK_BG = "#0f1117"
CARD_BG = "#1a1d2e"
ACCENT  = "#7c3aed"
GREEN   = "#10b981"
RED     = "#ef4444"
YELLOW  = "#f59e0b"
CYAN    = "#06b6d4"
WHITE   = "#e5e7eb"

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor":   CARD_BG,
    "axes.edgecolor":   "#2d2f3e",
    "axes.labelcolor":  WHITE,
    "xtick.color":      WHITE,
    "ytick.color":      WHITE,
    "text.color":       WHITE,
    "grid.color":       "#2d2f3e",
    "font.family":      "DejaVu Sans",
})


# ---------------------------------------------------------------------------
# 01  Churn distribution
# ---------------------------------------------------------------------------

def plot_churn_distribution(df: pd.DataFrame):
    counts = df["churn"].value_counts()
    labels = ["No Churn", "Churn"]
    values = [counts.get(0, 0), counts.get(1, 0)]
    colors = [GREEN, RED]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    fig.patch.set_facecolor(DARK_BG)

    # Pie
    wedges, texts, autotexts = ax1.pie(
        values, labels=labels, colors=colors, autopct="%1.1f%%",
        startangle=140, wedgeprops={"edgecolor": DARK_BG, "linewidth": 2},
    )
    for t in texts + autotexts:
        t.set_color(WHITE)
    ax1.set_title("Churn Rate", color=WHITE, fontsize=14, pad=15)

    # Bar
    bars = ax2.bar(labels, values, color=colors, edgecolor="none", width=0.5)
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                 f"{val:,}", ha="center", va="bottom", color=WHITE, fontsize=12)
    ax2.set_title("Customer Count", color=WHITE, fontsize=14, pad=15)
    ax2.set_facecolor(CARD_BG)

    plt.suptitle("Customer Churn Distribution", color=WHITE, fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig("images/01_churn_distribution.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✅ images/01_churn_distribution.png")


# ---------------------------------------------------------------------------
# 02  Numeric feature KDE by churn
# ---------------------------------------------------------------------------

def plot_numeric_distributions(df: pd.DataFrame):
    numeric_cols = ["age", "tenure", "monthly_charges", "total_charges"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor(DARK_BG)
    axes = axes.flatten()

    for ax, col in zip(axes, numeric_cols):
        for label, color, name in [(0, GREEN, "No Churn"), (1, RED, "Churn")]:
            sns.kdeplot(
                df[df["churn"] == label][col],
                ax=ax, color=color, fill=True, alpha=0.3, label=name, linewidth=2,
            )
        ax.set_title(col.replace("_", " ").title(), color=WHITE, fontsize=13)
        ax.set_facecolor(CARD_BG)
        ax.legend(facecolor=CARD_BG, labelcolor=WHITE)

    plt.suptitle("Feature Distributions by Churn Status", color=WHITE, fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig("images/02_numeric_distributions.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✅ images/02_numeric_distributions.png")


# ---------------------------------------------------------------------------
# 03  Scatter: Tenure vs Monthly Charges
# ---------------------------------------------------------------------------

def plot_tenure_vs_charges(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)

    for label, color, name in [(0, GREEN, "No Churn"), (1, RED, "Churn")]:
        sub = df[df["churn"] == label]
        ax.scatter(sub["tenure"], sub["monthly_charges"],
                   c=color, alpha=0.4, s=15, label=name, edgecolors="none")

    ax.set_xlabel("Tenure (months)", color=WHITE)
    ax.set_ylabel("Monthly Charges ($)", color=WHITE)
    ax.set_title("Tenure vs Monthly Charges – Coloured by Churn", color=WHITE, fontsize=14, pad=12)
    ax.legend(facecolor=CARD_BG, labelcolor=WHITE)
    plt.tight_layout()
    plt.savefig("images/03_tenure_vs_charges.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✅ images/03_tenure_vs_charges.png")


# ---------------------------------------------------------------------------
# 04  Correlation heatmap
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(df: pd.DataFrame):
    numeric = df.select_dtypes(include=np.number)
    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)

    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, ax=ax,
        cmap="PRGn", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 7},
        linewidths=0.3, linecolor="#1a1d2e",
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Correlation Heatmap (Numeric Features)", color=WHITE, fontsize=14, pad=12)
    ax.tick_params(colors=WHITE, labelsize=8)
    plt.tight_layout()
    plt.savefig("images/04_correlation_heatmap.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✅ images/04_correlation_heatmap.png")


# ---------------------------------------------------------------------------
# 05-07  Categorical churn rates
# ---------------------------------------------------------------------------

def _cat_churn_rate(df: pd.DataFrame, col: str, ax, title: str, color=ACCENT):
    rates = df.groupby(col)["churn"].mean().sort_values(ascending=False) * 100
    bars = ax.barh(rates.index.astype(str), rates.values, color=color, alpha=0.85, edgecolor="none")
    for bar, val in zip(bars, rates.values):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", color=WHITE, fontsize=10)
    ax.set_xlabel("Churn Rate (%)", color=WHITE)
    ax.set_title(title, color=WHITE, fontsize=13)
    ax.set_facecolor(CARD_BG)
    ax.set_xlim(0, rates.max() * 1.2)


def plot_categorical_churn_rates(df: pd.DataFrame):
    cats = [
        ("contract",        "Contract Type vs Churn Rate",       ACCENT),
        ("internet_service","Internet Service vs Churn Rate",     CYAN),
        ("payment_method",  "Payment Method vs Churn Rate",       YELLOW),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.patch.set_facecolor(DARK_BG)
    for ax, (col, title, color) in zip(axes, cats):
        _cat_churn_rate(df, col, ax, title, color)

    plt.suptitle("Churn Rate by Key Categories", color=WHITE, fontsize=16, y=1.03)
    plt.tight_layout()
    plt.savefig("images/05_categorical_churn_rates.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✅ images/05_categorical_churn_rates.png")


# ---------------------------------------------------------------------------
# 06  Tenure distribution by churn (violin)
# ---------------------------------------------------------------------------

def plot_tenure_violin(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)

    palette = {0: GREEN, 1: RED}
    temp = df.copy()
    temp["Churn Status"] = temp["churn"].map({0: "No Churn", 1: "Churn"})

    sns.violinplot(
        data=temp, x="Churn Status", y="tenure",
        hue="Churn Status",
        palette={"No Churn": GREEN, "Churn": RED},
        inner="quartile", ax=ax, linewidth=1.5, legend=False,
    )
    ax.set_title("Tenure Distribution by Churn Status", color=WHITE, fontsize=14, pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Tenure (months)", color=WHITE)
    plt.tight_layout()
    plt.savefig("images/06_tenure_violin.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("✅ images/06_tenure_violin.png")


# ---------------------------------------------------------------------------
# Master runner
# ---------------------------------------------------------------------------

def run_eda(df: pd.DataFrame):
    print("\n📊 Running EDA …")
    plot_churn_distribution(df)
    plot_numeric_distributions(df)
    plot_tenure_vs_charges(df)
    plot_correlation_heatmap(df)
    plot_categorical_churn_rates(df)
    plot_tenure_violin(df)
    print("✅ All EDA plots saved to images/")


if __name__ == "__main__":
    df = pd.read_csv("data/customers.csv")
    run_eda(df)

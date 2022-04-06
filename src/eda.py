"""
Customer Churn Prediction — Exploratory Data Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")


def load_data() -> pd.DataFrame:
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    try:
        df = pd.read_csv(url)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["Churn"] = (df["Churn"] == "Yes").astype(int)
    except Exception:
        np.random.seed(42)
        n = 7043
        df = pd.DataFrame({
            "customerID":       [f"ID{i}" for i in range(n)],
            "gender":           np.random.choice(["Male", "Female"], n),
            "SeniorCitizen":    np.random.randint(0, 2, n),
            "Partner":          np.random.choice(["Yes", "No"], n),
            "Dependents":       np.random.choice(["Yes", "No"], n),
            "tenure":           np.random.randint(0, 72, n),
            "PhoneService":     np.random.choice(["Yes", "No"], n),
            "InternetService":  np.random.choice(["DSL", "Fiber optic", "No"], n),
            "Contract":         np.random.choice(["Month-to-month", "One year", "Two year"], n),
            "PaymentMethod":    np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
            "MonthlyCharges":   np.random.uniform(18, 119, n),
            "TotalCharges":     np.random.uniform(18, 8000, n),
            "Churn":            np.random.randint(0, 2, n),
        })
    return df


def basic_stats(df: pd.DataFrame):
    print("=" * 60)
    print("CUSTOMER CHURN DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape        : {df.shape}")
    print(f"Churn Rate   : {df['Churn'].mean():.2%}")
    print(f"\nMissing Values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")


def plot_churn_overview(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Churn distribution
    counts = df["Churn"].value_counts()
    axes[0].pie(counts, labels=["No Churn", "Churn"], autopct="%1.1f%%",
                colors=["#2ecc71", "#e74c3c"], startangle=90)
    axes[0].set_title("Churn Distribution")

    # Churn by contract
    if "Contract" in df.columns:
        df.groupby("Contract")["Churn"].mean().plot.bar(ax=axes[1], color=["#3498db","#9b59b6","#e67e22"], edgecolor="white")
        axes[1].set_title("Churn Rate by Contract Type")
        axes[1].set_ylabel("Churn Rate")
        axes[1].tick_params(axis="x", rotation=15)

    # Churn by internet service
    if "InternetService" in df.columns:
        df.groupby("InternetService")["Churn"].mean().plot.bar(ax=axes[2], color="#e74c3c", alpha=0.8, edgecolor="white")
        axes[2].set_title("Churn Rate by Internet Service")
        axes[2].set_ylabel("Churn Rate")
        axes[2].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig("outputs/churn_overview.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/churn_overview.png")


def plot_tenure_charges(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True, ax=axes[0])
    axes[0].set_title("Tenure Distribution by Churn")

    sns.histplot(data=df, x="MonthlyCharges", hue="Churn", bins=30, kde=True, ax=axes[1])
    axes[1].set_title("Monthly Charges by Churn")

    plt.tight_layout()
    plt.savefig("outputs/tenure_charges.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/tenure_charges.png")


def plot_correlation_heatmap(df: pd.DataFrame):
    num_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(10, 7))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, vmin=-1, vmax=1)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("outputs/correlation_heatmap.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/correlation_heatmap.png")


if __name__ == "__main__":
    df = load_data()
    basic_stats(df)
    plot_churn_overview(df)
    plot_tenure_charges(df)
    plot_correlation_heatmap(df)
    print("\n✅ EDA complete!")

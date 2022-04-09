"""
Customer Churn Prediction — Preprocessing & Feature Engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import os

os.makedirs("models", exist_ok=True)
RANDOM_SEED = 42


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


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop customer ID
    df = df.drop(columns=["customerID"], errors="ignore")

    # Fill missing
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Derived features
    df["ChargesPerMonth"]   = df["TotalCharges"] / (df["tenure"] + 1)
    df["TenureGroup"]       = pd.cut(df["tenure"], bins=[0,12,24,48,72],
                                     labels=["0-1yr","1-2yr","2-4yr","4+yr"])
    df["IsNewCustomer"]     = (df["tenure"] <= 3).astype(int)
    df["IsLongTermCustomer"]= (df["tenure"] >= 48).astype(int)

    # Binary encode yes/no columns
    binary_cols = ["Partner","Dependents","PhoneService","PaperlessBilling"] if "PaperlessBilling" in df.columns else ["Partner","Dependents","PhoneService"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = (df[col] == "Yes").astype(int)

    # Label encode categoricals
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    return df


def preprocess(test_size: float = 0.2):
    df = load_data()
    df = engineer_features(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("models/feature_names.pkl", "wb") as f:
        pickle.dump(list(X.columns), f)

    print(f"✅ Train size  : {X_train_scaled.shape}")
    print(f"✅ Test size   : {X_test_scaled.shape}")
    print(f"✅ Churn rate  : {y.mean():.2%}")

    return X_train_scaled, X_test_scaled, y_train.values, y_test.values, list(X.columns)


if __name__ == "__main__":
    preprocess()

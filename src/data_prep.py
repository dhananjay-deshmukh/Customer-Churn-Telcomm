"""Shared data loading, cleaning and splitting for the Telco churn project.

This is the same logic as Sections 4 and 10 of notebooks/01_eda.ipynb.
The notebooks and the Streamlit app import from here so everyone uses identical data.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = DATA_PATH = REPO_ROOT / "Telco-Customer-Churn.csv"
RANDOM_STATE = 42
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
TARGET = "Churn"


def clean_telco(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw 21-column Telco data."""
    df = raw.copy()
    df = df.drop(columns=["customerID"])                    
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)  # 11 blanks = tenure 0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = (df[TARGET] == "Yes").astype(int)              # Yes = 1, No = 0
    return df


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and clean the dataset; refuses the 33-column extended IBM release."""
    raw = pd.read_csv(path)
    expected = {"customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"}
    if raw.shape[1] != 21 or not expected.issubset(raw.columns):
        raise ValueError(f"Wrong dataset version ({raw.shape[1]} columns); use WA_Fn-UseC_-Telco-Customer-Churn.csv")
    return clean_telco(raw)


def split_data(df: pd.DataFrame):
    """80/20 stratified split with random_state=42 -> X_train, X_test, y_train, y_test."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_preprocessor() -> ColumnTransformer:
    """Unfitted preprocessor for the supervised models: fit it only inside a Pipeline."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
    ])

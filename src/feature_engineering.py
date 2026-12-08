
import pandas as pd


def add_features(X):
    X = X.copy()

    # 1. Group customers by tenure
    X["tenure_group"] = pd.cut(
        X["tenure"],
        bins=[-1, 12, 24, 48, 60, 72],
        labels=["0-12", "13-24", "25-48", "49-60", "61-72"]
    ).astype(str)

    # 2. Count additional services
    addon_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    X["num_addon_services"] = (
        X[addon_cols] == "Yes"
    ).sum(axis=1)

    # 3. Internet service indicator
    X["has_internet"] = (
        X["InternetService"] != "No"
    ).astype(int)

    # 4. Total services
    X["has_phone"] = (
        X["PhoneService"] == "Yes"
    ).astype(int)

    X["total_services"] = (
        X["num_addon_services"]
        + X["has_internet"]
        + X["has_phone"]
    )

    # 5. Monthly charge per subscribed service
    X["charge_per_service"] = (
        X["MonthlyCharges"]
        / X["total_services"].clip(lower=1)
    )

    return X


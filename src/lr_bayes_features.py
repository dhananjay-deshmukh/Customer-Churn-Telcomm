"""Feature engineering used by the Logistic Regression / Bayes / Regression models (Part 3 of FinalProject.ipynb).

The saved FE pipelines (models/lr_elasticnet_fe.joblib, models/lda_fe.joblib, models/ridge_fe.joblib) call
`engineer` through a FunctionTransformer, so this module must be importable when they are loaded:
run from the repository root, or add the repository root to sys.path.

Every column is computed from the same customer's own fields (row by row), so nothing is learned from other rows.
"""
import numpy as np
import pandas as pd

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def engineer(d):
    d = d.copy()
    d[ADDONS] = d[ADDONS].replace("No internet service", "No")
    d["LogTenure"] = np.log1p(d.tenure)
    d["TenureGroup"] = pd.cut(d.tenure, [-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"]).astype(str)
    d["NumAddOns"] = (d[ADDONS] == "Yes").sum(axis=1)
    d["NumProtective"] = (d[ADDONS[:4]] == "Yes").sum(axis=1)
    d["AutoPay"] = d.PaymentMethod.str.contains("automatic").astype(int)
    d["Family"] = ((d.Partner == "Yes") | (d.Dependents == "Yes")).astype(int)
    d["HighRisk"] = ((d.Contract == "Month-to-month") & (d.InternetService == "Fiber optic") & (d.PaymentMethod == "Electronic check")).astype(int)
    d["AvgMonthlyCharge"] = np.where(d.tenure > 0, d.TotalCharges / d.tenure.clip(lower=1), d.MonthlyCharges)
    d["ChargeChange"] = d.MonthlyCharges - d.AvgMonthlyCharge
    d["LogTenure_x_M2M"] = d.LogTenure * (d.Contract == "Month-to-month")
    d["Monthly_x_Fiber"] = d.MonthlyCharges * (d.InternetService == "Fiber optic")
    return d

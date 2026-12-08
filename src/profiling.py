"""Customer profiling (clustering) helpers for the Retention Profiler.

Used by notebooks/05_profiler.ipynb (to fit) and the Streamlit app (to assign a new customer).
The saved models/profiler.joblib pipeline calls build_profile_features, so this module must be
importable when the app loads it: run Streamlit from the repo root.
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

RANDOM_STATE = 42
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]

# 7 behaviour/account features. Demographics (gender, partner, ...) are left out on purpose:
# retention teams act on contracts, services and billing, not on who the customer is.
PROFILE_FEATURES = ["tenure", "MonthlyCharges", "n_addons", "month_to_month",
                    "fiber", "no_internet", "electronic_check"]


def build_profile_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn cleaned Telco rows (any number, incl. one row from the app) into the 7 profile features."""
    return pd.DataFrame({
        "tenure": df["tenure"].astype(float),
        "MonthlyCharges": df["MonthlyCharges"].astype(float),
        "n_addons": (df[ADDON_COLS] == "Yes").sum(axis=1).astype(float),         # 0-6 extra services
        "month_to_month": (df["Contract"] == "Month-to-month").astype(float),
        "fiber": (df["InternetService"] == "Fiber optic").astype(float),
        "no_internet": (df["InternetService"] == "No").astype(float),
        "electronic_check": (df["PaymentMethod"] == "Electronic check").astype(float),
    }, index=df.index)


def make_profiler(algorithm: str, k: int, seed: int = RANDOM_STATE) -> Pipeline:
    """Pipeline: raw cleaned rows -> 7 features -> scaling -> K-Means or GMM."""
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    elif algorithm == "gmm":
        model = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=seed)
    else:
        raise ValueError("algorithm must be 'kmeans' or 'gmm'")
    return Pipeline([
        ("features", FunctionTransformer(build_profile_features)),
        ("scale", StandardScaler()),
        ("cluster", model),
    ])


def name_profile(stats: pd.Series) -> str:
    """Name a cluster from its average traits (shares are 0-1). Rules written for the k=4 solution."""
    if stats["no_internet"] > 0.5:
        return "Phone-only customers"
    if stats["month_to_month"] > 0.5 and stats["fiber"] > 0.5:
        return "New fibre customers on monthly plans"
    if stats["month_to_month"] > 0.5:
        return "New DSL customers on monthly plans"
    return "Loyal long-term customers"


def risk_tier(churn_rate: float) -> str:
    if churn_rate >= 0.40:
        return "High"
    if churn_rate >= 0.20:
        return "Medium"
    return "Low"


# Suggested retention actions. These are hypotheses drawn from the EDA, not proven causal effects.
RETENTION_ACTIONS = {
    "New fibre customers on monthly plans":
        "Highest priority. Offer a discounted 1-year contract, an auto-pay incentive to move them off "
        "electronic check, and a proactive fibre service-quality check in the first months.",
    "New DSL customers on monthly plans":
        "Medium priority. Offer a contract upgrade and a bundle with online security / tech support, "
        "which go with much lower churn in the EDA.",
    "Loyal long-term customers":
        "Low priority. Keep them happy with loyalty rewards and timely contract renewals; avoid "
        "spending retention budget here.",
    "Phone-only customers":
        "Low priority. Stable and low-paying; a light-touch internet bundle offer is optional.",
}

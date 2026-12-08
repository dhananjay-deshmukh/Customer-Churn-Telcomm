"""Shared helpers for every page of the Streamlit app.

Run the app from the repo root:   streamlit run app/Home.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Make the repo root importable: models/profiler.joblib needs src.profiling to load.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# The churn classifier chosen on Wednesday is saved under this name; pages pick it up automatically.
CHURN_MODEL_PATH = MODELS_DIR / "final_model.joblib"
CHURN_MODEL_META = MODELS_DIR / "final_model.json"

# Same colour for a profile on every page, ordered by risk.
PROFILE_COLORS = {
    "New fibre customers on monthly plans": "#D1495B",
    "New DSL customers on monthly plans": "#EDAE49",
    "Loyal long-term customers": "#00798C",
    "Phone-only customers": "#7A8B99",
}
RISK_COLORS = {"High": "#D1495B", "Medium": "#EDAE49", "Low": "#00798C"}

# Allowed values for each input, exactly as in the training data (EDA data dictionary).
CHOICES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["No", "Yes"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes"],
    "InternetService": ["Fiber optic", "DSL", "No"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
}
# Monthly-charge range seen in the data for each internet type (used to warn about unrealistic inputs).
MONTHLY_RANGE = {"Fiber optic": (67.75, 118.75), "DSL": (23.45, 94.80), "No": (18.25, 26.90)}

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]
ADDON_LABELS = {"OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
                "DeviceProtection": "Device protection", "TechSupport": "Tech support",
                "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies"}


# ------------------------------------------------------------------ loaders (cached)
@st.cache_resource
def load_profiler():
    return joblib.load(MODELS_DIR / "profiler.joblib")


@st.cache_resource
def load_pca():
    return joblib.load(MODELS_DIR / "pca_2d.joblib")


@st.cache_data
def load_profiles() -> dict:
    with open(MODELS_DIR / "profiles.json") as f:
        return json.load(f)


@st.cache_data
def load_assignments() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "profiler_assignments.csv")


@st.cache_data
def load_profiler_scores() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "profiler_scores.csv")


@st.cache_resource
def load_churn_model():
    """The final churn classifier, or None until it has been added to models/."""
    if not CHURN_MODEL_PATH.exists():
        return None, None
    meta = json.loads(CHURN_MODEL_META.read_text()) if CHURN_MODEL_META.exists() else {}
    return joblib.load(CHURN_MODEL_PATH), meta


def missing_files() -> list:
    needed = [MODELS_DIR / "profiler.joblib", MODELS_DIR / "pca_2d.joblib",
              MODELS_DIR / "profiles.json", RESULTS_DIR / "profiler_assignments.csv",
              RESULTS_DIR / "profiler_scores.csv"]
    return [str(p.relative_to(ROOT)) for p in needed if not p.exists()]


def require_profiler_files():
    """Stop the page with a clear message if the profiler notebook has not been run."""
    missing = missing_files()
    if missing:
        st.error("Missing files: " + ", ".join(missing) +
                 ". Run `clustering/notebooks/05_profiler.ipynb` first, then reload.")
        st.stop()


# ------------------------------------------------------------------ customer form
def customer_form(key: str = "customer") -> pd.DataFrame:
    """Render the 19 inputs and return them as a one-row DataFrame in training format."""
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Account**")
        tenure = st.slider("Tenure (months)", 0, 72, 3, key=f"{key}_tenure")
        contract = st.selectbox("Contract", CHOICES["Contract"], key=f"{key}_contract")
        payment = st.selectbox("Payment method", CHOICES["PaymentMethod"], key=f"{key}_payment")
        paperless = st.radio("Paperless billing", CHOICES["PaperlessBilling"], horizontal=True, key=f"{key}_paperless")
        monthly = st.number_input("Monthly charges", 18.0, 120.0, 89.5, step=0.5, key=f"{key}_monthly")
        total = round(tenure * monthly, 2)
        st.caption(f"Total charges ≈ tenure × monthly = **{total:,.2f}** "
                   "(the EDA found this relationship holds with r = 0.9996)")
    with c2:
        st.markdown("**Services**")
        phone = st.radio("Phone service", CHOICES["PhoneService"], horizontal=True, key=f"{key}_phone")
        if phone == "Yes":
            lines = st.radio("Multiple lines", CHOICES["MultipleLines"], horizontal=True, key=f"{key}_lines")
        else:
            lines = "No phone service"
        internet = st.selectbox("Internet service", CHOICES["InternetService"], key=f"{key}_internet")
        if internet == "No":
            st.caption("No internet, so no add-on services.")
            addons = {col: "No internet service" for col in ADDON_COLS}
        else:
            picked = st.multiselect("Add-on services", list(ADDON_LABELS.values()),
                                    default=["Streaming TV"], key=f"{key}_addons")
            addons = {col: ("Yes" if ADDON_LABELS[col] in picked else "No") for col in ADDON_COLS}
        lo, hi = MONTHLY_RANGE[internet]
        if not lo <= monthly <= hi:
            st.warning(f"In the data, customers with internet = {internet} pay {lo:.2f}–{hi:.2f} per month. "
                       f"{monthly:.2f} is outside that range, so results may be unreliable.")
    with c3:
        st.markdown("**Demographics**")
        gender = st.radio("Gender", CHOICES["gender"], horizontal=True, key=f"{key}_gender")
        senior = st.radio("Senior citizen", CHOICES["SeniorCitizen"], horizontal=True, key=f"{key}_senior")
        partner = st.radio("Partner", CHOICES["Partner"], horizontal=True, key=f"{key}_partner")
        dependents = st.radio("Dependents", CHOICES["Dependents"], horizontal=True, key=f"{key}_dependents")

    row = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
        **addons,
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": float(monthly), "TotalCharges": float(total),
    }
    order = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
             "MultipleLines", "InternetService", *ADDON_COLS, "Contract", "PaperlessBilling",
             "PaymentMethod", "MonthlyCharges", "TotalCharges"]
    return pd.DataFrame([row])[order]

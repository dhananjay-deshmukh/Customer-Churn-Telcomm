"""Home page. Run from the repo root:  streamlit run app/Home.py"""
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📉", layout="centered")

st.title("Customer Churn Predictor")
st.caption("Team : abc123")

st.markdown("Predict whether a telecom customer is likely to churn based on their account details.")

st.page_link("pages/3_Churn_Classifier.py", label="Get Started", icon="🎯")

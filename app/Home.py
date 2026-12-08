"""Home / About page. Run from the repo root:  streamlit run app/Home.py"""
import streamlit as st

from common import CHURN_MODEL_PATH, load_profiles, missing_files

st.set_page_config(page_title="Telco Churn & Retention Profiler", page_icon="📉", layout="wide")

st.title("Customer Churn Prediction & Retention Profiler")
st.caption("AIT511 Machine Learning · Project II · Problem 3.1 · "
           "Team: Dhananjay, Muskan, Lalitha, Jeevana")

st.markdown("""
A telecom company loses revenue every time a customer cancels. This app helps a retention team
answer two questions:

1. **Who is likely to leave?** A classifier estimates each customer's churn probability.
2. **What kind of customer are they, and what should we do?** A clustering model places each customer
   in one of four behaviour profiles, each with a suggested retention action.
""")

# ------------------------------------------------------------------ status
st.subheader("What's in the app")
c1, c2, c3 = st.columns(3)
profiler_ready = not missing_files()
churn_ready = CHURN_MODEL_PATH.exists()
with c1:
    st.markdown("**Profile Explorer**")
    st.write("Interactive view of the customer profiles: compare K-Means and GMM, change k, "
             "and see churn per profile.")
    if profiler_ready:
        st.success("Ready")
    else:
        st.error("Profiler files missing")
with c2:
    st.markdown("**Customer Lookup**")
    st.write("Enter one customer's details to see their profile and the suggested action"
             + (" plus their churn probability." if churn_ready else "."))
    if profiler_ready:
        st.success("Ready")
    else:
        st.error("Profiler files missing")
with c3:
    st.markdown("**Churn prediction model**")
    st.write("The best of the classifiers the team compared, chosen by cross-validated PR-AUC.")
    if churn_ready:
        st.success("Ready")
    else:
        st.info("Coming soon: being selected from the team's models")

if profiler_ready:
    profiles = load_profiles()
    st.subheader("The four customer profiles at a glance")
    cols = st.columns(len(profiles["profiles"]))
    ordered = sorted(profiles["profiles"].values(), key=lambda p: -p["churn_rate"])
    for col, p in zip(cols, ordered):
        col.metric(p["name"], f"{p['churn_rate']:.0%} churn")
        col.caption(f"{p['share']:.0%} of customers · {p['risk']} risk")

# ------------------------------------------------------------------ about
st.subheader("About the data")
st.markdown("""
- **Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn),
  7,043 customers of a fictional telecom company, 19 features, target `Churn` (26.5% churned).
- **Features:** demographics, account details (tenure, contract, billing), services (phone, internet, add-ons)
  and charges.
- **Split:** 80% training (5,634 customers) / 20% test (1,409), stratified. All models and profiles are fitted
  on the training set only.
""")

st.subheader("Intended use and limitations")
st.markdown("""
- **Intended use:** an educational demo of how churn prediction and customer segmentation could support a
  retention team's prioritisation.
- **Not a production system.** The data is a fictional IBM sample; results describe this dataset, not
  real customers in general.
- **Association, not causation.** The profiles and drivers show what goes *with* churn. The suggested actions
  are hypotheses that would need testing (e.g. an A/B test) before use.
- **Snapshot data.** One row per customer at one point in time, so the model cannot see trends in behaviour.
- **Fairness.** Demographic attributes (gender, senior citizen) are inputs to the classifier; any real use would
  need a fairness review. The profiles use only behaviour and billing features.
""")

st.caption("Use the sidebar to open the Profile Explorer or the Customer Lookup.")

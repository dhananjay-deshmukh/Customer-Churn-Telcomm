"""Churn Classifier: predict churn probability for a single customer."""
import streamlit as st

from common import customer_form, load_churn_model

st.set_page_config(page_title="Churn Classifier", page_icon="🎯", layout="wide")

st.title("Churn Classifier")
st.markdown("Fill in the customer's details below, then click **Predict** to run the model.")

churn_model, churn_meta = load_churn_model()

if churn_model is None:
    st.error(
        "Model file `models/final_model.joblib` not found. "
        "Make sure the model is present in the repo root's `models/` directory."
    )
    st.stop()

customer = customer_form()

st.divider()

if st.button("Predict", type="primary"):
    proba = float(churn_model.predict_proba(customer)[0, 1])
    st.session_state["churn_result"] = {
        "proba": proba,
        "threshold": float(churn_meta.get("threshold", 0.5)),
        "model_name": churn_meta.get("model", "Gradient Boosting"),
        "customer": customer,
    }

result = st.session_state.get("churn_result")
if result:
    proba = result["proba"]
    threshold = result["threshold"]
    model_name = result["model_name"]

    col1, col2 = st.columns([1, 2])
    col1.metric("Churn probability", f"{proba:.0%}")

    if proba >= threshold:
        col2.error(
            f"**Likely to churn** — above the {threshold:.0%} decision threshold.  \n"
            f"Model: {model_name}"
        )
    else:
        col2.success(
            f"**Likely to stay** — below the {threshold:.0%} decision threshold.  \n"
            f"Model: {model_name}"
        )

    with st.expander("Raw input sent to the model"):
        st.dataframe(result["customer"], use_container_width=True, hide_index=True)

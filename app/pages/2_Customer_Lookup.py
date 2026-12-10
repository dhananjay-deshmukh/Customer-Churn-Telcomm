"""Customer Lookup: enter one customer, see their profile, action and (once added) churn probability."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (PROFILE_COLORS, RISK_COLORS, customer_form, load_assignments, load_churn_model,
                    load_pca, load_profiler, load_profiles, require_profiler_files)
from src.profiling import build_profile_features

st.set_page_config(page_title="Customer Lookup", page_icon="🔎", layout="wide")
require_profiler_files()

st.title("Customer Lookup")
st.markdown("Enter a customer's details. The results update as you change them.")

customer = customer_form()

profiler, pca = load_profiler(), load_pca()
profiles = load_profiles()
churn_model, churn_meta = load_churn_model()

cluster_id = str(profiler.predict(customer)[0])
p = profiles["profiles"][cluster_id]
features = build_profile_features(customer).iloc[0]

st.divider()

# ------------------------------------------------------------------ churn probability (when available)
if churn_model is not None:
    proba = float(churn_model.predict_proba(customer)[0, 1])
    threshold = float(churn_meta.get("threshold", 0.5))
    model_name = churn_meta.get("model_name", "final model")
    st.subheader("Churn risk")
    c1, c2 = st.columns([1, 2])
    c1.metric("Churn probability", f"{proba:.0%}")
    if proba >= threshold:
        c2.error(f"**Likely to churn** (above the {threshold:.0%} decision threshold). Model: {model_name}.")
    else:
        c2.success(f"**Likely to stay** (below the {threshold:.0%} decision threshold). Model: {model_name}.")
else:
    st.info("Churn probability will appear here once the team's final classifier is saved as "
            "`models/final_model.joblib`.")

# ------------------------------------------------------------------ profile
st.subheader("Customer profile")
left, right = st.columns([2, 3])
with left:
    with st.container(border=True):
        st.markdown(f"### {p['name']}")
        st.markdown(f"<span style='color:{RISK_COLORS[p['risk']]};font-weight:600;font-size:1.1rem'>"
                    f"{p['risk']} risk profile</span>", unsafe_allow_html=True)
        st.write(f"In the training data, **{p['churn_rate']:.0%}** of customers in this profile churned "
                 f"(overall: 26.5%). It covers {p['share']:.0%} of customers.")
        st.markdown(f"**Suggested action:** {p['action']}")
        st.caption("A hypothesis from the data, not a proven effect.")

    st.markdown("**This customer vs the typical member of the profile**")
    comparison = [
        ("Tenure (months)", f"{features['tenure']:.0f}", f"{p['median_tenure']:.0f} (median)"),
        ("Monthly charges", f"{features['MonthlyCharges']:.2f}", f"{p['median_monthly']:.2f} (median)"),
        ("Add-on services", f"{features['n_addons']:.0f}", f"{p['mean_addons']:.1f} (average)"),
        ("Month-to-month contract", "Yes" if features["month_to_month"] else "No", f"{p['pct_month_to_month']:.0%} are"),
        ("Fibre internet", "Yes" if features["fiber"] else "No", f"{p['pct_fiber']:.0%} have it"),
        ("Pays by electronic check", "Yes" if features["electronic_check"] else "No", f"{p['pct_electronic_check']:.0%} do"),
    ]
    st.table({"": [r[0] for r in comparison], "This customer": [r[1] for r in comparison],
              "Profile typical": [r[2] for r in comparison]})

with right:
    data = load_assignments()
    names = {cid: q["name"] for cid, q in profiles["profiles"].items()}
    plot = data.assign(profile=data[f"{profiles['algorithm']}_k{profiles['k']}"].astype(str).map(names))
    point = pca.transform(customer)[0]
    fig = px.scatter(plot, x="PC1", y="PC2", color="profile", color_discrete_map=PROFILE_COLORS,
                     opacity=0.25, height=480, hover_data={"PC1": False, "PC2": False},
                     category_orders={"profile": [q["name"] for q in sorted(profiles["profiles"].values(),
                                                                            key=lambda q: -q["churn_rate"])]})
    fig.update_traces(marker=dict(size=4))
    fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers+text", name="This customer",
                             text=["This customer"], textposition="middle left",
                             marker=dict(symbol="star", size=20, color="black",
                                         line=dict(width=1.5, color="white"))))
    v = profiles["pca_variance_explained"]
    fig.update_layout(title="Where this customer sits among the training customers",
                      xaxis_title=f"PC1: spend and services ({v[0]:.0%})",
                      yaxis_title=f"PC2: new vs established ({v[1]:.0%})",
                      legend_title_text="", margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")

with st.expander("Input sent to the models"):
    st.dataframe(customer, width="stretch", hide_index=True)

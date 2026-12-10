"""Profile Explorer: interactive view of the K-Means / GMM customer profiles."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (PROFILE_COLORS, RISK_COLORS, load_assignments, load_profiler_scores,
                    load_profiles, require_profiler_files)

st.set_page_config(page_title="Profile Explorer", page_icon="🧭", layout="wide")
require_profiler_files()

st.title("Profile Explorer")
st.markdown("Customers grouped by behaviour, **without using the churn label**. "
            "Churn is only used afterwards to see how risky each group is.")

data = load_assignments().copy()
profiles = load_profiles()
scores = load_profiler_scores()
overall_churn = data["Churn"].mean()

# ------------------------------------------------------------------ controls
with st.sidebar:
    st.header("Controls")
    algo_label = st.radio("Algorithm", ["K-Means", "GMM"], help="K-Means was chosen; GMM is shown for comparison.")
    algo = "kmeans" if algo_label == "K-Means" else "gmm"
    k = st.slider("Number of profiles (k)", 2, 8, profiles["k"])
    view = st.radio("Plot axes", ["PCA (all 7 features)", "Tenure vs monthly charges"])
    color_by = st.radio("Colour points by", ["Profile", "Churned?"])

is_final = (algo == profiles["algorithm"] and k == profiles["k"])
labels = data[f"{algo}_k{k}"].astype(str)
if is_final:
    names = {cid: p["name"] for cid, p in profiles["profiles"].items()}
    data["profile"] = labels.map(names)
    color_map = PROFILE_COLORS
else:
    data["profile"] = "Cluster " + labels
    color_map = None
data["churned"] = data["Churn"].map({1: "Churned", 0: "Stayed"})

if is_final:
    st.success(f"Showing the final model: **{algo_label}, k = {k}**, with named profiles.")
else:
    st.info(f"Exploring **{algo_label}, k = {k}**. The final model is K-Means with k = {profiles['k']}; "
            "named profiles and actions exist only for that setting.")

# ------------------------------------------------------------------ scatter
x, y = ("PC1", "PC2") if view.startswith("PCA") else ("tenure", "MonthlyCharges")
hue = "profile" if color_by == "Profile" else "churned"
cmap = color_map if hue == "profile" else {"Churned": "#D1495B", "Stayed": "#9DB4C0"}
order = sorted(data["profile"].unique(), key=lambda n: -data.loc[data["profile"] == n, "Churn"].mean())

fig = px.scatter(
    data, x=x, y=y, color=hue, color_discrete_map=cmap, opacity=0.55,
    category_orders={"profile": order, "churned": ["Churned", "Stayed"]},
    hover_data={"profile": True, "tenure": True, "MonthlyCharges": ":.2f", "Contract": True,
                "InternetService": True, "PaymentMethod": True, "churned": True, x: False, y: False},
    labels={"MonthlyCharges": "Monthly charges", "tenure": "Tenure (months)"},
    height=520,
)
fig.update_traces(marker=dict(size=5))
fig.update_layout(legend_title_text="", margin=dict(t=30, b=10))
if view.startswith("PCA"):
    v = profiles["pca_variance_explained"]
    fig.update_xaxes(title=f"PC1: spend and services ({v[0]:.0%} of variance)")
    fig.update_yaxes(title=f"PC2: new vs established ({v[1]:.0%} of variance)")
st.plotly_chart(fig, width="stretch")
st.caption(f"{len(data):,} training customers. Hover over a point to see the customer. "
           "Click legend entries to hide or show a group.")

# ------------------------------------------------------------------ churn per profile
st.subheader("How risky is each group?")
summary = (data.groupby("profile")
           .agg(customers=("Churn", "size"), churn_rate=("Churn", "mean"),
                median_tenure=("tenure", "median"), median_monthly=("MonthlyCharges", "median"),
                avg_addons=("n_addons", "mean"), month_to_month=("month_to_month", "mean"),
                fiber=("fiber", "mean"), no_internet=("no_internet", "mean"),
                electronic_check=("electronic_check", "mean"))
           .sort_values("churn_rate", ascending=False))
summary["share"] = summary["customers"] / summary["customers"].sum()
summary["share_of_churners"] = (summary["churn_rate"] * summary["customers"]) / data["Churn"].sum()

left, right = st.columns([3, 2])
with left:
    bar = px.bar(summary.reset_index(), x="churn_rate", y="profile", orientation="h",
                 color="profile", color_discrete_map=color_map, text="churn_rate",
                 labels={"churn_rate": "Churn rate", "profile": ""}, height=60 + 55 * len(summary))
    bar.update_traces(texttemplate="%{text:.0%}", textposition="outside", cliponaxis=False)
    bar.add_vline(x=overall_churn, line_dash="dash", line_color="grey",
                  annotation_text=f"overall {overall_churn:.1%}", annotation_position="top")
    bar.update_layout(showlegend=False, xaxis_tickformat=".0%", margin=dict(t=30, b=10),
                      xaxis_range=[0, summary["churn_rate"].max() * 1.18],
                      yaxis=dict(categoryorder="array", categoryarray=list(summary.index[::-1])))
    st.plotly_chart(bar, width="stretch")
with right:
    top = summary.iloc[0]
    st.caption("Riskiest group")
    st.markdown(f"**{summary.index[0]}**")
    st.metric("Its churn rate", f"{top['churn_rate']:.0%}", f"{top['churn_rate'] - overall_churn:+.0%} vs overall",
              delta_color="inverse")
    st.metric("Share of all churners in it", f"{top['share_of_churners']:.0%}",
              f"while {top['share']:.0%} of customers", delta_color="off")

table = summary.copy()
table = table[["customers", "share", "churn_rate", "share_of_churners", "median_tenure", "median_monthly",
               "avg_addons", "month_to_month", "fiber", "no_internet", "electronic_check"]]
st.dataframe(
    table,
    width="stretch",
    column_config={
        "customers": "Customers",
        "share": st.column_config.NumberColumn("Share", format="percent"),
        "churn_rate": st.column_config.ProgressColumn("Churn rate", format="percent", min_value=0, max_value=1),
        "share_of_churners": st.column_config.NumberColumn("Share of churners", format="percent"),
        "median_tenure": st.column_config.NumberColumn("Median tenure (mo)", format="%d"),
        "median_monthly": st.column_config.NumberColumn("Median bill", format="%.1f"),
        "avg_addons": st.column_config.NumberColumn("Avg add-ons", format="%.1f"),
        "month_to_month": st.column_config.NumberColumn("Month-to-month", format="percent"),
        "fiber": st.column_config.NumberColumn("Fibre", format="percent"),
        "no_internet": st.column_config.NumberColumn("No internet", format="percent"),
        "electronic_check": st.column_config.NumberColumn("E-check", format="percent"),
    },
)

# ------------------------------------------------------------------ profile cards
if is_final:
    st.subheader("Profiles and suggested retention actions")
    st.caption("Actions are hypotheses drawn from the data (association, not causation) and would need testing.")
    ordered = sorted(profiles["profiles"].values(), key=lambda p: -p["churn_rate"])
    cols = st.columns(2)
    for i, p in enumerate(ordered):
        with cols[i % 2].container(border=True):
            st.markdown(f"#### {p['name']}")
            st.markdown(f"<span style='color:{RISK_COLORS[p['risk']]};font-weight:600'>{p['risk']} risk</span> · "
                        f"{p['churn_rate']:.0%} churn · {p['share']:.0%} of customers",
                        unsafe_allow_html=True)
            st.write(f"Typical customer: {p['median_tenure']:.0f} months tenure, "
                     f"bill {p['median_monthly']:.0f}/month, {p['mean_addons']:.1f} add-ons, "
                     f"{p['pct_month_to_month']:.0%} on month-to-month.")
            st.markdown(f"**Action:** {p['action']}")

# ------------------------------------------------------------------ how k was chosen
with st.expander("How we chose K-Means with k = 4"):
    km, gm = scores[scores.algorithm == "kmeans"], scores[scores.algorithm == "gmm"]
    c1, c2, c3 = st.columns(3)

    def line(title, y_title, series):
        f = go.Figure()
        for name, d, col, dash in series:
            f.add_trace(go.Scatter(x=d["k"], y=d[col], mode="lines+markers", name=name, line=dict(dash=dash)))
        f.add_vline(x=4, line_dash="dot", line_color="grey")
        f.update_layout(title=title, xaxis_title="k", yaxis_title=y_title, height=300,
                        margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.3))
        return f

    c1.plotly_chart(line("Elbow (K-Means)", "Inertia", [("K-Means", km, "inertia", "solid")]),
                    width="stretch")
    c2.plotly_chart(line("Silhouette", "Silhouette", [("K-Means", km, "silhouette", "solid"),
                                                       ("GMM", gm, "silhouette", "dash")]),
                    width="stretch")
    c3.plotly_chart(line("Stability across seeds", "ARI", [("K-Means", km, "stability_ari", "solid"),
                                                            ("GMM", gm, "stability_ari", "dash")]),
                    width="stretch")
    st.markdown("""
- **k = 4:** the elbow bends at 4, every cluster still holds at least 20% of customers, and churn already
  ranges from 7% to 55%. Silhouette keeps rising with k because 4 of the 7 features are yes/no flags,
  so it cannot pick k on its own.
- **K-Means over GMM:** K-Means finds the same clusters for every random seed (ARI 1.00); GMM at k = 4 only
  agrees 70% of the time. GMM also assumes Gaussian clusters, which 0/1 features are not.
- **Features:** 7 behaviour features (tenure, monthly charges, number of add-ons, month-to-month contract,
  fibre, no internet, electronic check), standardised. Demographics are deliberately left out.
""")

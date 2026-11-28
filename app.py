import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Bank Churn Risk Scoring", layout="wide")


@st.cache_resource
def load_data_and_model():
    clf_pipe = joblib.load("churn_model_pipeline.joblib")
    data = pd.read_csv("Scored_Bank_Customers.csv")
    return clf_pipe, data


def make_single_row(
    credit_score, geography, gender, age, tenure, balance, num_products, has_cr_card, is_active, salary
):
    df_row = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": int(has_cr_card),
        "IsActiveMember": int(is_active),
        "EstimatedSalary": salary,
    }])
    df_row["Balance_to_Salary"] = df_row["Balance"] / (df_row["EstimatedSalary"] + 1.0)
    df_row["Product_Density"] = df_row["NumOfProducts"] / (df_row["Tenure"] + 1.0)
    df_row["Engagement_Product"] = df_row["IsActiveMember"] * df_row["NumOfProducts"]
    df_row["Age_Tenure_Ratio"] = df_row["Tenure"] / (df_row["Age"] + 1.0)
    df_row["Age_x_Tenure"] = df_row["Age"] * df_row["Tenure"]
    df_row["Zero_Balance_Flag"] = (df_row["Balance"] == 0).astype(int)
    return df_row


pipe, scored = load_data_and_model()

st.title("Bank Customer Churn & Risk Scoring")
st.caption("Scoring, distribution views, driver rankings, and retention what-if checks")

t1, t2, t3, t4 = st.tabs([
    "Risk Calculator",
    "Probability Distribution",
    "Feature Importance",
    "What-If Simulator",
])

with t1:
    st.subheader("Score a Single Customer")
    col1, col2, col3 = st.columns(3)
    with col1:
        geo = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gen = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Age", 18, 92, 42)
        cs = st.slider("Credit Score", 350, 850, 650)
    with col2:
        ten = st.slider("Tenure (Years)", 0, 10, 4)
        bal = st.number_input("Balance", min_value=0.0, max_value=300000.0, value=90000.0, step=1000.0)
        sal = st.number_input("Estimated Salary", min_value=0.0, max_value=250000.0, value=100000.0, step=1000.0)
    with col3:
        n_prod = st.selectbox("Number of Products", [1, 2, 3, 4], index=0)
        card = st.checkbox("Has Credit Card", value=True)
        active = st.checkbox("Active Member", value=False)
        cutoff = st.slider("Decision Cutoff", 0.20, 0.70, 0.45, 0.05)

    sample_X = make_single_row(cs, geo, gen, age, ten, bal, n_prod, card, active, sal)
    p_churn = float(pipe.predict_proba(sample_X)[0, 1])

    if p_churn > 0.60:
        tier_label = "High Risk"
    elif p_churn >= 0.30:
        tier_label = "Medium Risk"
    else:
        tier_label = "Low Risk"

    m1, m2, m3 = st.columns(3)
    m1.metric("Churn Probability", f"{p_churn * 100:.2f}%")
    m2.metric("Risk Tier", tier_label)
    m3.metric("Flag at Cutoff", "Churn Alert" if p_churn >= cutoff else "No Alert")

with t2:
    st.subheader("Portfolio Churn Probabilities")
    selected_geos = st.multiselect(
        "Geography",
        options=sorted(scored["Geography"].unique()),
        default=sorted(scored["Geography"].unique()),
    )
    sub = scored[scored["Geography"].isin(selected_geos)]

    left, right = st.columns([2, 1])
    with left:
        hist_fig = px.histogram(
            sub,
            x="Churn_Probability",
            color="Risk_Tier",
            nbins=35,
            color_discrete_map={"Low Risk": "#2e8b57", "Medium Risk": "#e0a800", "High Risk": "#c0392b"},
        )
        st.plotly_chart(hist_fig, use_container_width=True)
    with right:
        tier_df = sub["Risk_Tier"].value_counts().reset_index()
        tier_df.columns = ["Risk_Tier", "Count"]
        pie_fig = px.pie(
            tier_df,
            names="Risk_Tier",
            values="Count",
            color="Risk_Tier",
            color_discrete_map={"Low Risk": "#2e8b57", "Medium Risk": "#e0a800", "High Risk": "#c0392b"},
        )
        st.plotly_chart(pie_fig, use_container_width=True)

with t3:
    st.subheader("Model Feature Importance")
    p_step = pipe.named_steps["prep"]
    m_step = pipe.named_steps["model"]
    cat_out = p_step.named_transformers_["cat"].get_feature_names_out(["Geography", "Gender"]).tolist()
    num_in = [c for c in sample_X.columns if c not in ["Geography", "Gender"]]
    all_names = num_in + cat_out

    if hasattr(m_step, "feature_importances_"):
        imp = pd.DataFrame({"Feature": all_names, "Importance": m_step.feature_importances_}).sort_values("Importance")
        bar_fig = px.bar(imp, x="Importance", y="Feature", orientation="h")
        st.plotly_chart(bar_fig, use_container_width=True)
    else:
        st.info("Selected estimator does not expose feature_importances_ directly.")

with t4:
    st.subheader("What-If Retention Check")
    c_base, c_new = st.columns(2)
    with c_base:
        st.markdown("**Current State**")
        w_geo = st.selectbox("Country", ["France", "Germany", "Spain"], index=1, key="w_geo")
        w_age = st.slider("Age", 18, 90, 48, key="w_age")
        w_bal = st.number_input("Current Balance", 0.0, 250000.0, 120000.0, step=5000.0, key="w_bal")
        w_prod = st.selectbox("Current Products", [1, 2, 3, 4], index=0, key="w_prod")
        w_act = st.checkbox("Currently Active", value=False, key="w_act")
        w_ten = st.slider("Tenure", 0, 10, 3, key="w_ten")

    with c_new:
        st.markdown("**After Retention Action**")
        n_prod = st.selectbox("Updated Products", [1, 2, 3, 4], index=1, key="n_prod")
        n_act = st.checkbox("Active After Outreach", value=True, key="n_act")
        n_bal = st.number_input("Updated Balance", 0.0, 250000.0, w_bal, step=5000.0, key="n_bal")
        n_ten = st.slider("Tenure Next Year", 0, 10, min(w_ten + 1, 10), key="n_ten")

    row_before = make_single_row(650, w_geo, "Female", w_age, w_ten, w_bal, w_prod, True, w_act, 95000.0)
    row_after = make_single_row(650, w_geo, "Female", w_age, n_ten, n_bal, n_prod, True, n_act, 95000.0)

    p_before = float(pipe.predict_proba(row_before)[0, 1])
    p_after = float(pipe.predict_proba(row_after)[0, 1])
    diff_pp = (p_after - p_before) * 100

    k1, k2, k3 = st.columns(3)
    k1.metric("Before", f"{p_before * 100:.2f}%")
    k2.metric("After", f"{p_after * 100:.2f}%", delta=f"{diff_pp:.2f} pp", delta_color="inverse")
    rel_drop = max(0.0, (1.0 - p_after / max(p_before, 1e-6)) * 100.0)
    k3.metric("Relative Drop", f"{rel_drop:.1f}%")

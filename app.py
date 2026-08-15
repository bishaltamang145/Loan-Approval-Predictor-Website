"""
Streamlit app that deploys the Decision Tree loan approval model
trained in Loan_approval_model.ipynb.

Run locally with:
    streamlit run app.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Page config (must be the first Streamlit command)
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="💰",
    layout="centered",
)

# ---------------------------------------------------------------------
# Load the trained model + encoders
# Robust path handling so this works no matter where Streamlit is launched from
# ---------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "loan_model.pkl")


@st.cache_resource
def load_artifact():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


artifact = load_artifact()
model = artifact["model"]
encoders = artifact["encoders"]
target_encoder = artifact["target_encoder"]
feature_columns = artifact["feature_columns"]

# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.title("💰 Loan Approval Predictor")
st.write(
    "This app uses a **Decision Tree Classifier** trained on historical loan "
    "application data to predict whether a loan will be **Approved** or **Rejected**. "
    "Fill in the applicant details in the sidebar and click **Predict**."
)

# ---------------------------------------------------------------------
# Sidebar: input form
# ---------------------------------------------------------------------
st.sidebar.header("Applicant Details")

no_of_dependents = st.sidebar.slider("Number of Dependents", 0, 5, 2)

education = st.sidebar.selectbox(
    "Education", options=list(encoders["education"].classes_)
)

self_employed = st.sidebar.selectbox(
    "Self Employed", options=list(encoders["self_employed"].classes_)
)

income_annum = st.sidebar.number_input(
    "Annual Income (₹)", min_value=0, value=5_000_000, step=100_000
)

loan_amount = st.sidebar.number_input(
    "Loan Amount (₹)", min_value=0, value=10_000_000, step=100_000
)

loan_term = st.sidebar.slider("Loan Term (years)", 2, 20, 10, step=2)

cibil_score = st.sidebar.slider("CIBIL Score", 300, 900, 650)

residential_assets_value = st.sidebar.number_input(
    "Residential Assets Value (₹)", min_value=0, value=3_000_000, step=100_000
)

commercial_assets_value = st.sidebar.number_input(
    "Commercial Assets Value (₹)", min_value=0, value=2_000_000, step=100_000
)

luxury_assets_value = st.sidebar.number_input(
    "Luxury Assets Value (₹)", min_value=0, value=5_000_000, step=100_000
)

bank_asset_value = st.sidebar.number_input(
    "Bank Asset Value (₹)", min_value=0, value=2_000_000, step=100_000
)

predict_button = st.sidebar.button("Predict", type="primary", use_container_width=True)

# ---------------------------------------------------------------------
# Build a single-row DataFrame matching the model's expected input,
# encoding categorical fields with the SAME encoders used in training
# ---------------------------------------------------------------------
def build_input_row():
    row = {
        "no_of_dependents": no_of_dependents,
        "education": encoders["education"].transform([education])[0],
        "self_employed": encoders["self_employed"].transform([self_employed])[0],
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value,
    }
    # Ensure columns are in the exact order the model was trained on
    return pd.DataFrame([row])[feature_columns]


# ---------------------------------------------------------------------
# Main panel: prediction result
# ---------------------------------------------------------------------
if predict_button:
    input_df = build_input_row()

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    predicted_label = target_encoder.inverse_transform([prediction])[0]
    prob_dict = dict(zip(target_encoder.classes_, probabilities))

    st.subheader("Prediction Result")

    if predicted_label == "Approved":
        st.success(f"✅ Loan Status: **{predicted_label}**")
    else:
        st.error(f"❌ Loan Status: **{predicted_label}**")

    st.write("**Prediction Confidence:**")
    prob_df = pd.DataFrame(
        {"Loan Status": list(prob_dict.keys()), "Probability": list(prob_dict.values())}
    ).set_index("Loan Status")
    st.bar_chart(prob_df)

    with st.expander("See the exact input sent to the model"):
        st.dataframe(input_df)

else:
    st.info("👈 Enter applicant details in the sidebar and click **Predict** to get a result.")

# ---------------------------------------------------------------------
# Extra: model insight tabs
# ---------------------------------------------------------------------
st.divider()
st.subheader("Model Insights")

tab1, tab2 = st.tabs(["Feature Importance", "Decision Tree"])

with tab1:
    st.write(
        "Shows how much each feature contributed to the tree's decisions overall "
        "(not specific to your input above)."
    )
    importances = pd.Series(model.feature_importances_, index=feature_columns).sort_values(
        ascending=False
    )
    st.bar_chart(importances)

with tab2:
    st.write("The full trained decision tree. Each node shows the split rule, sample counts, and predicted class.")
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        model,
        feature_names=feature_columns,
        class_names=target_encoder.classes_,
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    st.pyplot(fig)

st.divider()
st.caption(
    "Model: Decision Tree Classifier (max_depth=4, criterion='gini') trained on the "
    "loan_approval_dataset. This app is for educational/demo purposes only and should "
    "not be used for real lending decisions."
)

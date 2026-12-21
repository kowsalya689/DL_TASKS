import os

import joblib
import pandas as pd
import streamlit as st

from train import FEATURES, load, main as train_model

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️")


@st.cache_resource
def load_model():
    if not os.path.exists("model.joblib"):
        train_model()  # first run: train and save the model
    return joblib.load("model.joblib")


@st.cache_data
def customers():
    bundle = load_model()
    df = load()
    df["segment"] = [bundle["names"][c] for c in bundle["model"].predict(df[FEATURES])]
    return df


st.title("🛍️ Customer Segmentation")
st.write("K-means clustering groups 200 mall customers by income and spending. "
         "Enter a new customer to see which group they belong to.")

col1, col2 = st.columns(2)
income = col1.slider("Annual income (thousand $)", 10, 140, 60)
spending = col2.slider("Spending score (1-100)", 1, 100, 50)

bundle = load_model()
segment = bundle["names"][int(bundle["model"].predict(pd.DataFrame([[income, spending]], columns=FEATURES))[0])]
st.success(f"This customer belongs to: **{segment}**")

data = customers()
plot = pd.concat([data[FEATURES + ["segment"]],
                  pd.DataFrame([{"income": income, "spending": spending, "segment": "New customer"}])])
st.scatter_chart(plot, x="income", y="spending", color="segment", size=40)

st.subheader("The five groups")
st.dataframe(data.groupby("segment").agg(
    customers=("income", "size"), avg_income=("income", "mean"),
    avg_spending=("spending", "mean"), avg_age=("Age", "mean")).round(1))
st.caption("Unsupervised learning: the groups were found by the algorithm, not given as labels. A learning project.")

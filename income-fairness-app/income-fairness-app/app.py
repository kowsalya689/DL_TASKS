import os

import joblib
import pandas as pd
import streamlit as st

from train import CATEGORIES, FEATURES, main as train_model

st.set_page_config(page_title="Income Predictor and Fairness Audit", page_icon="⚖️")


@st.cache_resource
def load_bundle():
    if not os.path.exists("model.joblib"):
        with st.spinner("First run: downloading the data and training (under a minute)..."):
            train_model()
    return joblib.load("model.joblib")


bundle = load_bundle()
st.title("⚖️ Income Predictor and Fairness Audit")
st.warning("A learning project using 1994 US census data. **Never use a model like this to make real decisions "
           "about people** (hiring, lending and so on).")

tab1, tab2 = st.tabs(["Predict", "Fairness audit"])

with tab1:
    st.write("Describe a person and the model estimates the chance that they earned more than $50,000 a year in 1994. "
             "The model does **not** see sex, race, relationship or country.")
    r, d = bundle["ranges"], bundle["defaults"]
    col1, col2 = st.columns(2)
    age = col1.slider("Age", r["age"][0], r["age"][1], int(d["age"]))
    education = col1.slider("Years of education", r["education_num"][0], r["education_num"][1], int(d["education_num"]))
    hours = col1.slider("Hours worked per week", r["hours_per_week"][0], r["hours_per_week"][1], int(d["hours_per_week"]))
    gain = col2.number_input("Capital gains ($)", 0, 100000, 0, step=500)
    loss = col2.number_input("Capital losses ($)", 0, 5000, 0, step=100)
    workclass = col2.selectbox("Employment type", bundle["options"]["workclass"], index=bundle["options"]["workclass"].index("Private"))
    marital = st.selectbox("Marital status", bundle["options"]["marital_status"],
                           index=bundle["options"]["marital_status"].index("Never-married"))
    occupation = st.selectbox("Occupation", bundle["options"]["occupation"],
                              index=bundle["options"]["occupation"].index("Adm-clerical"))
    row = pd.DataFrame([{"age": age, "education_num": education, "hours_per_week": hours, "capital_gain": gain,
                         "capital_loss": loss, "workclass": workclass, "marital_status": marital, "occupation": occupation}])[FEATURES]
    chance = bundle["model"].predict_proba(row)[0][1]
    st.metric("Chance of earning more than $50K", f"{chance:.0%}")
    st.progress(float(chance))
    st.caption("About 24% of people in the data earned more than $50K, so that is the typical starting point.")

with tab2:
    st.write("The model never sees sex or race, so is it fair? We can check by comparing its predictions for different "
             "groups of people it was **not** trained on (a held-back test set).")
    for group, label in [("sex", "Sex"), ("race", "Race")]:
        table = bundle["audits"][group]
        st.subheader(f"By {label.lower()}")
        st.bar_chart(table[["really earn >50K", "model says >50K"]], horizontal=False)
        shown = table.copy()
        shown["people"] = shown["people"].astype(int)
        for c in shown.columns[1:]:
            shown[c] = (shown[c] * 100).round(0).astype(int).astype(str) + "%"
        st.dataframe(shown)
    st.markdown("""
**How to read this**
- *really earn >50K* is the real share in each group. *model says >50K* is how often the model predicts it.
- *recall* is the share of real high earners the model finds. A lower recall means the model **misses more** of that group's high earners.
- Without being told sex, the model still says ">50K" far less often for women. It learns this from other columns
  (such as marital status, occupation and hours worked) that differ between men and women in this data. These are called **proxies**.
- The gap in predictions mostly follows a real gap in the 1994 data. But the lower recall means high-earning women are missed more often than high-earning men.
- Small groups (under 100 people in the test data) are not shown, because their numbers would not be reliable.
""")
